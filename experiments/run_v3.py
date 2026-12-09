"""第三轮实验：高并发指令调度(A) × KV 缓存管理(B)（路线见 docs/roadmap_v3.md）。

用法:
  python -m experiments.run_v3 --calib results --hw a800 --model <模型目录或预设> --jobs 30
  python -m experiments.run_v3 --only B1 A2           # 只跑部分；A2s/A4 的 ρ 用第二轮的 results/sim_v2/capacity.json
  python -m experiments.run_v3 --smoke --jobs 8        # 本地冒烟
输出: results/sim_v3/<实验>.csv、<实验>.md、summary_v3.md

实验：
  A1  前端开销：eager / 重叠 / CUDA Graph 分桶 / 多步调度（capacity）
  A2  组批预算：固定 / roofline 拐点 / SLO 约束（capacity）；A2s 同一组配置的 TPOT 细节（sweep）
  A3  依赖图（tree-of-thought）：关键路径优先 × 组调度 × CPU 层（capacity + sweep）
  A4  过载控制：SRPT + 老化 / 降级（capacity + sweep）
  B1  排他式 + 后台回写 vs 写回/写穿/释放时刷写/自动（capacity）
  B2  瓶颈资源计价淘汰 + 动态 搬回/重算（capacity）
  B4  紧显存抢占：牺牲者 × 换出/重算 × 动态重载（capacity）
  C2  组批预算 × 写策略 × CPU 容量（capacity）
  C4  全栈消融（capacity）
"""
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.run_v2 import (K, ROOT, CAP_SHOW, SWEEP_SHOW, NAMED as NAMED_V2,  # noqa: E402
                                grid, plus, run_main, _rows_by, fmt)

# ---------------------------------------------------------------- 命名配置
REF = {"kv.tier": "writethrough", "kv.evict": "lru", "sched.gang": True}

WPOL = {   # B1 写策略
    "writeback": {"kv.tier": "writeback"},
    "writeback+bg": {"kv.tier": "writeback", "kv.bg_writeback": True},
    "exclusive": {"kv.tier": "exclusive"},
    "exclusive+bg": {"kv.tier": "exclusive", "kv.bg_writeback": True},
    "writethrough": {"kv.tier": "writethrough"},
    "flush_on_release": {"kv.tier": "flush_on_release"},
    "auto+bg": {"kv.tier": "auto", "kv.bg_writeback": True},
}
EAGER = {"hw.step_overhead": 0.018}
ENG = {    # A1 前端
    "graph(ref)": {},                                          # 第二轮的校准值 1.26ms，相当于理想 CUDA Graph 引擎
    "eager": dict(EAGER),
    "eager+overlap": {**EAGER, "sched.overlap": True},
    "eager+graph8": {**EAGER, "sched.graph_bucket": 8},
    "eager+graph32": {**EAGER, "sched.graph_bucket": 32},
    "eager+ms4": {**EAGER, "sched.multi_step": 4},
    "eager+ms16": {**EAGER, "sched.multi_step": 16},
    "eager+graph8+ms4": {**EAGER, "sched.graph_bucket": 8, "sched.multi_step": 4},
    "eager+graph8+ms4+overlap": {**EAGER, "sched.graph_bucket": 8, "sched.multi_step": 4, "sched.overlap": True},
}
CPU = {    # A1 CPU 调度开销（固定 + 每请求）；真实值依赖引擎实现，取两档
    "cpu-low": {"hw.sched_overhead": 0.5e-3, "hw.per_req_overhead": 10e-6},
    "cpu-high": {"hw.sched_overhead": 3e-3, "hw.per_req_overhead": 50e-6},
}
BUD = {    # A2 组批预算
    "fixed512": {"sched.budget": "fixed", "sched.max_batch_tokens": 512},
    "fixed2048": {"sched.budget": "fixed", "sched.max_batch_tokens": 2048},
    "fixed8192": {"sched.budget": "fixed", "sched.max_batch_tokens": 8192},
    "knee1": {"sched.budget": "knee", "sched.knee_mult": 1.0, "sched.max_batch_tokens": 8192},
    "knee2": {"sched.budget": "knee", "sched.knee_mult": 2.0, "sched.max_batch_tokens": 8192},
    "knee4": {"sched.budget": "knee", "sched.knee_mult": 4.0, "sched.max_batch_tokens": 8192},
    "slo": {"sched.budget": "slo", "sched.slo_frac": 0.8, "sched.max_batch_tokens": 8192},
}
Q = {      # A4 过载控制
    "fcfs": {"sched.queue": "fcfs"},
    "srpt": {"sched.queue": "srpt"},
    "srpt+age1k": {"sched.queue": "srpt", "sched.aging": 1000.0},
    "srpt+age5k": {"sched.queue": "srpt", "sched.aging": 5000.0},
    "fcfs+demote": {"sched.queue": "fcfs", "sched.demote_after": 2.0},
    "srpt+age1k+demote": {"sched.queue": "srpt", "sched.aging": 1000.0, "sched.demote_after": 2.0},
}
# C4 全栈消融：基线是 eager 引擎（CPU 开销 low）+ 无 CPU 层 + FCFS
FEATURES3 = {
    "overlap": ({"sched.overlap": False}, {"sched.overlap": True}),
    "graph8": ({"sched.graph_bucket": 0}, {"sched.graph_bucket": 8}),
    "ms4": ({"sched.multi_step": 1}, {"sched.multi_step": 4}),
    "slo_budget": ({"sched.budget": "fixed", "sched.max_batch_tokens": 2048},
                   {"sched.budget": "slo", "sched.max_batch_tokens": 8192}),
    "cpu_tier": ({"kv.tier": "none", "kv.bg_writeback": False}, {"kv.tier": "auto", "kv.bg_writeback": True}),
    "gang": ({"sched.gang": False}, {"sched.gang": True}),
    "bottleneck": ({"kv.evict": "lru"}, {"kv.evict": "bottleneck"}),
    "srpt_aging": ({"sched.queue": "fcfs", "sched.aging": 0.0}, {"sched.queue": "srpt", "sched.aging": 1000.0}),
}


def _ablation3():
    base = {**EAGER, **CPU["cpu-low"]}

    def mk(on):
        d = dict(base)
        for f, (off_d, on_d) in FEATURES3.items():
            d.update(on_d if f in on else off_d)
        return d
    allf = set(FEATURES3)
    out = {"full": mk(allf), "none": mk(set())}
    for f in FEATURES3:
        out[f"full-{f}"] = mk(allf - {f})
        out[f"none+{f}"] = mk({f})
    return out


NAMED = {**NAMED_V2, "ref": {"ref": REF}, "wpol": WPOL, "eng": ENG, "cpu": CPU, "bud": BUD, "q": Q,
         "abl3": _ablation3()}

# ---------------------------------------------------------------- 实验定义
GPU_L = 140 * K
CPUS = [35 * K, 70 * K, 140 * K, 280 * K, 460 * K]
ENG_SHOW = CAP_SHOW + ["overhead_frac", "gpu_busy_frac", "graph_step_frac", "pad_frac", "tpot_mean"]

EXPERIMENTS = {
    "A1": dict(
        kind="capacity",
        question="前端开销：HF eager(18ms) 下，重叠 / CUDA Graph 分桶 / 多步调度各收回多少容量？CPU 调度开销高低是否改变结论？",
        grid=list(grid(**{"x.workload": ["mixed", "gang"], "x.ref": ["ref"], "x.cpu": list(CPU), "x.eng": list(ENG)})),
        show=ENG_SHOW,
    ),
    "A2": dict(
        kind="capacity",
        question="组批预算：固定 token 预算 vs roofline 拐点 vs SLO 约束，λ* 如何变化？",
        grid=list(grid(**{"x.workload": ["mixed", "multiturn", "gang"], "x.ref": ["ref"], "x.bud": list(BUD)})),
        show=CAP_SHOW + ["avg_batch_tokens", "tpot_p99", "tbt_p99"],
    ),
    "A2s": dict(
        kind="sweep",
        question="组批预算在固定负载下的 TTFT / TPOT 取舍（ρ 按第二轮 ref 容量归一化）",
        grid=list(grid(**{"x.workload": ["mixed"], "x.ref": ["ref"], "x.bud": list(BUD), "x.rho": [0.8, 1.0]})),
        show=SWEEP_SHOW + ["tpot_p99", "tbt_p99", "avg_batch_tokens"],
    ),
    "A3": dict(
        kind="capacity",
        question="依赖图负载：关键路径优先(join 继承组的到达时间) × 组调度 × CPU 层",
        grid=list(grid(**{"x.workload": ["tot"], "sched.queue": ["fcfs", "critical"], "sched.gang": [False, True],
                          "kv.tier": ["none", "writethrough"]})),
        show=CAP_SHOW + ["dag_lat_mean", "dag_lat_p99"],
    ),
    "A3s": dict(
        kind="sweep",
        question="依赖图负载在固定到达速率下的整组完成时间（关键路径）",
        grid=list(grid(**{"x.workload": ["tot"], "x.rate": [0.25, 0.5, 1.0, 2.0], "sched.queue": ["fcfs", "critical"],
                          "sched.gang": [False, True], "kv.tier": ["writethrough"]})),
        show=["dag_lat_mean", "dag_lat_p99", "ttft_mean", "ttft_p99", "queue_mean", "slo_attain", "throughput_tok_s"],
    ),
    "A4": dict(
        kind="capacity",
        question="过载控制：SRPT + 老化 / 降级（不丢弃） 对 λ* 的影响",
        grid=list(grid(**{"x.workload": ["mixed"], "x.ref": ["ref"], "x.q": list(Q)})),
        show=CAP_SHOW + ["ttft_p99", "queue_max", "demoted_frac"],
    ),
    "A4s": dict(
        kind="sweep",
        question="过载区（ρ ≥ 1）下 goodput 与尾延迟：老化能否保住 SRPT 的均值收益、同时控制尾延迟？",
        grid=list(grid(**{"x.workload": ["mixed"], "x.ref": ["ref"], "x.q": list(Q), "x.rho": [1.0, 1.15, 1.3, 1.5]})),
        show=SWEEP_SHOW + ["queue_p99", "queue_max", "demoted_frac"],
    ),
    "B1": dict(
        kind="capacity",
        question="排他式 + 后台回写：在每种 CPU 容量下能否不差于写回/写穿中较好者，且无同步停顿？",
        grid=plus(grid(**{"x.workload": ["multiturn", "mixed"], "kv.cpu_kv_tokens": CPUS, "x.wpol": list(WPOL)}),
                  **{"sched.gang": True, "kv.evict": "lru"}),
        show=CAP_SHOW + ["stall_time", "hit_rate", "d2h_GB", "bg_write_blocks", "auto_inclusive"],
    ),
    "B2": dict(
        kind="capacity",
        question="以瓶颈资源计价的淘汰 + 动态 搬回/重算 能否在各种存储布局下都不差于 LRU？",
        grid=plus(grid(**{"x.workload": ["multiturn", "shared", "mixed"], "kv.tier": ["none"],
                          "kv.evict": ["lru", "gdsf", "bottleneck"]}), **{"sched.gang": True})
        + plus(grid(**{"x.workload": ["multiturn", "shared", "mixed"], "kv.tier": ["writethrough"],
                       "kv.kv_layout": ["gathered", "layered"], "kv.evict": ["lru", "gdsf", "bottleneck"],
                       "kv.reload": ["always", "dynamic"]}), **{"sched.gang": True}),
        show=CAP_SHOW + ["hit_rate", "redundant_tokens", "reload_skipped_blocks", "load_wait_mean"],
    ),
    "B4": dict(
        kind="capacity",
        question="紧显存下的抢占：牺牲谁（最晚到达/恢复最便宜/剩余最多）× 怎么恢复（重算/换出）× 动态重载",
        grid=plus(grid(**{"x.workload": ["mixed"], "kv.gpu_kv_tokens": [35 * K, 70 * K], "kv.tier": ["none"],
                          "sched.victim": ["latest", "cheapest", "most_remaining"]}), **{"sched.gang": True})
        + plus(grid(**{"x.workload": ["mixed"], "kv.gpu_kv_tokens": [35 * K, 70 * K], "kv.tier": ["exclusive"],
                       "sched.victim": ["latest", "cheapest", "most_remaining"],
                       "sched.preempt_mode": ["recompute", "swap"], "kv.reload": ["always", "dynamic"]}),
               **{"sched.gang": True, "kv.bg_writeback": True}),
        show=CAP_SHOW + ["preempted_reqs", "redundant_tokens", "swap_out_blocks", "reload_skipped_blocks", "stall_time"],
    ),
    "C2": dict(
        kind="capacity",
        question="组批预算 × 写策略 × CPU 容量：调度和 KV 谁先成为瓶颈？",
        grid=plus(grid(**{"x.workload": ["mixed"], "x.bud": ["fixed2048", "knee2", "slo"],
                          "x.wpol": ["exclusive+bg", "writethrough"], "kv.cpu_kv_tokens": [70 * K, 460 * K]}),
                  **{"sched.gang": True}),
        show=CAP_SHOW + ["avg_batch_tokens", "hit_rate", "stall_time"],
    ),
    "C4": dict(
        kind="capacity",
        question="全栈消融（eager 引擎基线）：从全开每次去掉一项 / 从全关每次加一项",
        grid=[{"x.workload": "mixed", "x.abl3": n} for n in _ablation3()],
        show=CAP_SHOW + ["overhead_frac", "hit_rate", "preempted_reqs"],
    ),
}
for _e in EXPERIMENTS.values():   # 未指定时默认 GPU KV 140k（与第二轮一致）
    _e["grid"] = [dict({"kv.gpu_kv_tokens": GPU_L}, **g) if "kv.gpu_kv_tokens" not in g else g for g in _e["grid"]]


# ---------------------------------------------------------------- 汇总附表
def _lam(agg, pkeys):
    return [(p, ms["lambda_mult"][0], ms) for p, ms in _rows_by(agg, pkeys)]


def extra_b1(agg, pkeys):
    md = ["\n**每个 CPU 容量下各写策略的 λ\\***（相对写回/写穿中较好者；判定：排他+后台回写、auto+bg 不低于 −5%，且同步停顿≈0）\n",
          "| workload | cpu_kv_tokens | 写回 | 写穿 | 释放时刷写 | 写回+bg | 排他 | 排他+bg | auto+bg | 排他+bg 停顿(s) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    pts = defaultdict(dict)
    for p, lam, ms in _lam(agg, pkeys):
        pts[(p.get("x.workload"), p.get("kv.cpu_kv_tokens"))][p.get("x.wpol")] = (lam, ms)
    for k in sorted(pts, key=lambda t: (t[0], t[1])):
        d = pts[k]
        best = max(d.get("writeback", (0,))[0], d.get("writethrough", (0,))[0])
        rel = lambda n: (f"{fmt(d[n][0])} ({fmt(100 * (d[n][0] / best - 1))}%)" if n in d and best else "-")  # noqa: E731
        stall = fmt(d["exclusive+bg"][1]["stall_time"][0]) if "exclusive+bg" in d else "-"
        md.append(f"| {k[0]} | {fmt(k[1])} | " + " | ".join(rel(n) for n in
                  ["writeback", "writethrough", "flush_on_release", "writeback+bg", "exclusive", "exclusive+bg",
                   "auto+bg"]) + f" | {stall} |")
    return md


def _relative(agg, pkeys, key, base, group):
    """按 group 分组，列出 key 各取值的 λ* 及相对 base 的变化。"""
    pts = defaultdict(dict)
    for p, lam, _ in _lam(agg, pkeys):
        pts[tuple(p.get(g) for g in group)][p.get(key)] = lam
    vals = list(dict.fromkeys(p.get(key) for p, _, _ in _lam(agg, pkeys)))
    md = [f"\n**λ\\* 相对 `{base}` 的变化**\n", "| " + " | ".join(g.split(".")[-1] for g in group) + " | "
          + " | ".join(str(v) for v in vals) + " |", "|" + "---|" * (len(group) + len(vals))]
    for gk in sorted(pts, key=lambda t: tuple(str(x) for x in t)):
        d = pts[gk]
        b = d.get(base)
        cells = [(f"{fmt(d[v])} ({fmt(100 * (d[v] / b - 1))}%)" if b and v in d else fmt(d.get(v, float("nan"))))
                 for v in vals]
        md.append("| " + " | ".join(str(x) for x in gk) + " | " + " | ".join(cells) + " |")
    return md


def extra_c4(agg, pkeys):
    md = ["\n**消融**（λ* 相对全开/全关的变化）\n", "| 特性 | 全开 − 该项 | 全关 + 该项 |", "|---|---|---|"]
    lam = {p.get("x.abl3"): l for p, l, _ in _lam(agg, pkeys)}
    full, none_ = lam.get("full"), lam.get("none")
    if not full or none_ is None:
        return md
    for f in FEATURES3:
        a, b = lam.get(f"full-{f}"), lam.get(f"none+{f}")
        da = fmt(100 * (full - a) / full) + "%" if a is not None else "-"
        db = fmt(100 * (b - none_) / none_) + "%" if b is not None and none_ else "-"
        md.append(f"| {f} | {da} | {db} |")
    md.append(f"\n全开 λ* = {fmt(full)}，全关 λ* = {fmt(none_)}")
    return md


EXTRA = {
    "B1": extra_b1,
    "A1": lambda a, p: _relative(a, p, "x.eng", "eager", ["x.workload", "x.cpu"]),
    "A2": lambda a, p: _relative(a, p, "x.bud", "fixed2048", ["x.workload"]),
    "A4": lambda a, p: _relative(a, p, "x.q", "fcfs", ["x.workload"]),
    "B2": lambda a, p: _relative(a, p, "kv.evict", "lru", ["x.workload", "kv.tier", "kv.kv_layout", "kv.reload"]),
    "B4": lambda a, p: _relative(a, p, "sched.victim", "latest",
                                 ["kv.gpu_kv_tokens", "kv.tier", "sched.preempt_mode", "kv.reload"]),
    "C4": extra_c4,
}


def main():
    run_main(EXPERIMENTS, EXTRA, NAMED, os.path.join(ROOT, "results", "sim_v3"),
             "# 第三轮实验汇总（A 指令调度 × B KV 管理）\n\n模型 {model}；硬件 {hw} `{spec}`；seeds={seeds}"
             "（均值 ±95% CI）；SLO：TTFT ≤ 2s 且 TPOT ≤ 100ms；λ* = 达标比例 ≥ 90% 时的最大到达速率倍数；"
             "未注明时 GPU KV 140k token、CPU 层 460k token\n",
             cap_files=[os.path.join(ROOT, "results", "sim_v2", "capacity.json"),
                        os.path.join(ROOT, "measurements/sim_round2", "results", "sim_v2", "capacity.json")],
             summary_name="summary_v3.md")


if __name__ == "__main__":
    main()
