"""第二轮实验 F0–F7（设计见 docs/experiment_plan_v2.md）。

用法:
  python -m experiments.run_v2 --calib results --hw a800 --model <模型目录或预设> --jobs 30
  python -m experiments.run_v2 --only F0 F5            # 只跑部分；用到 ρ 的实验需要先有 F0 的 capacity.json
  python -m experiments.run_v2 --smoke --jobs 8        # 本地冒烟：负载缩小、每个实验只跑前几个点
输出: results/sim_v2/<实验>.csv、<实验>.md、capacity.json、summary_v2.md

两类实验：
  capacity：二分查找 λ*（满足 SLO 的请求比例 ≥ 90% 时的最大到达速率倍数）
  sweep   ：在 ρ × λ*(ref) 的负载下跑一次（ρ = 负载率，按同一 hw/模型/负载下 ref 配置的容量归一化）
"""
import argparse
import csv
import itertools
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import replace
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kvsim.config import SimConfig, KVConfig, SchedConfig, HW_PRESETS, get_model  # noqa: E402
from kvsim.costmodel import load_calibration  # noqa: E402
from kvsim.sim import Simulator  # noqa: E402
from kvsim.workload import WORKLOADS, Mixed  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = 1000
GPU_L, CPU_BIG = 140 * K, 460 * K
SLO_TARGET = 0.9          # 达标请求比例 ≥ 90% 视为"可承受"
MULT_MIN, MULT_MAX = 1 / 64, 16

# 各负载 rate_mult=1 时的基准到达速率与请求数量
BASE_RATE = {"multiturn": 1.0, "shared": 4.0, "gang": 0.5, "longctx": 0.2, "tot": 0.5, "agent": 0.2}
COUNT = {"multiturn": ("n_sessions", 300), "shared": ("n_reqs", 2000), "gang": ("n_groups", 150),
         "longctx": ("n_sessions", 150), "tot": ("n_groups", 150),
         "agent": ("n_sessions", 200)}

# ---------------------------------------------------------------- 命名配置
NONE_ = {"kv.tier": "none", "kv.evict": "lru", "sched.gang": False}
CFGS = {
    "base": dict(NONE_),
    "wt": {**NONE_, "kv.tier": "writethrough"},
    "gang": {**NONE_, "sched.gang": True},
    "ref": {**NONE_, "kv.tier": "writethrough", "sched.gang": True},   # 第一轮最佳组合，也是 ρ 的归一化基准
}
_PF = {"kv.prefetch": True, "kv.prefetch_evict_clean": True}
PFS = {
    "off": {},
    "hint_only": {"kv.future_hint": True},
    "pf": dict(_PF),
    "pf+throttle": {**_PF, "kv.prefetch_throttle": True},
    "pf+hint": {**_PF, "kv.future_hint": True},
    "pf+hint+throttle": {**_PF, "kv.future_hint": True, "kv.prefetch_throttle": True},
    "pf+hint+lead0.5": {**_PF, "kv.future_hint": True, "kv.prefetch_lead": 0.5},
    "pf+hint+lead2": {**_PF, "kv.future_hint": True, "kv.prefetch_lead": 2.0},
}
# F7 消融：每个特性的 (关, 开)
FEATURES = {
    "overlap": ({"sched.overlap": False}, {"sched.overlap": True}),
    "cpu_tier": ({"kv.tier": "none"}, {"kv.tier": "writethrough"}),
    "gang": ({"sched.gang": False}, {"sched.gang": True}),
    "gdsf": ({"kv.evict": "lru"}, {"kv.evict": "gdsf"}),
    "prefetch": ({"kv.prefetch": False, "kv.future_hint": False},
                 {"kv.prefetch": True, "kv.future_hint": True, "kv.prefetch_evict_clean": True}),
    "affinity": ({"sched.queue": "fcfs"}, {"sched.queue": "affinity"}),
    "cheapest": ({"sched.victim": "latest"}, {"sched.victim": "cheapest"}),
}


def _ablation():
    def mk(on):
        d = {}
        for f, (off_d, on_d) in FEATURES.items():
            d.update(on_d if f in on else off_d)
        return d
    allf = set(FEATURES)
    out = {"full": mk(allf), "none": mk(set())}
    for f in FEATURES:
        out[f"full-{f}"] = mk(allf - {f})
        out[f"none+{f}"] = mk({f})
    return out


ABL = _ablation()
NAMED = {"cfg": CFGS, "pf": PFS, "abl": ABL}


def grid(**axes):
    keys = list(axes)
    for vals in itertools.product(*axes.values()):
        yield dict(zip(keys, vals))


def plus(gen, **fixed):
    return [dict(g, **fixed) for g in gen]


# ---------------------------------------------------------------- 实验定义
SWEEP_SHOW = ["slo_attain", "goodput_rps", "ttft_mean", "ttft_p99", "queue_mean", "load_wait_mean",
              "compute_mean", "tpot_mean", "throughput_tok_s", "timeout"]
CAP_SHOW = ["lambda_mult", "lambda_rps", "ttft_mean", "queue_mean", "tpot_mean", "throughput_tok_s"]

EXPERIMENTS = {
    "F0": dict(
        kind="capacity",
        question="容量标定：每种 负载 × 硬件 × 模型 下，基线与第一轮最佳配置(ref=写穿+组调度)的 λ*",
        grid=list(grid(**{"x.workload": ["multiturn", "shared", "gang", "mixed"], "x.cfg": ["base", "ref"],
                          "hw.preset": ["4090", "a800"], "m.model": ["7b", "qwen3-14b"]})),
        show=CAP_SHOW,
    ),
    "F1": dict(
        kind="capacity",
        question="CPU 发起开销(1.26ms CUDA Graph / 18ms HF eager) × 调度与计算是否重叠：λ* 与各策略收益如何变化",
        grid=list(grid(**{"x.workload": ["gang", "mixed"], "hw.step_overhead": ["calib", 0.018],
                          "sched.overlap": [False, True], "x.cfg": ["base", "wt", "gang", "ref"]})),
        show=CAP_SHOW + ["avg_batch_tokens"],
    ),
    "F2": dict(
        kind="sweep",
        question="自适应/选择性写穿：在每种 CPU 层容量下是否都接近当点最优的固定策略",
        grid=plus(grid(**{"x.workload": ["multiturn", "mixed"],
                          "kv.cpu_kv_tokens": [35 * K, 70 * K, 140 * K, 280 * K, 460 * K],
                          "kv.tier": ["writeback", "writethrough", "flush_on_release", "selective_wt", "adaptive"],
                          "x.rho": [0.5, 0.85]}), **{"sched.gang": True}),
        show=SWEEP_SHOW + ["hit_rate", "stall_time", "d2h_GB", "adaptive_sel_frac"],
    ),
    "F3": dict(
        kind="sweep",
        question="KV 按层存储 vs 聚合搬运 × 共享总线读写优先级：搬运变贵后 CPU 层与 GDSF 的价值如何变化",
        grid=plus(grid(**{"x.workload": ["multiturn", "shared"], "x.rho": [0.5, 0.85],
                          "kv.tier": ["none"], "kv.evict": ["lru", "gdsf"]}), **{"sched.gang": True})
        + plus(grid(**{"x.workload": ["multiturn", "shared"], "x.rho": [0.5, 0.85],
                       "kv.tier": ["writethrough"], "kv.evict": ["lru", "gdsf"],
                       "kv.kv_layout": ["gathered", "layered"], "kv.copy_prio": ["demand", "fair"]}),
               **{"sched.gang": True}),
        show=SWEEP_SHOW + ["hit_rate", "redundant_tokens", "h2d_demand_GB", "d2h_GB", "recompute_load_ratio"],
    ),
    "F4": dict(
        kind="sweep",
        question="预取在加载主导的场景(低负载 + 长上下文 + 按层存储)下能否改善 TTFT；节流与提前通知的作用",
        grid=plus(grid(**{"x.workload": ["longctx"], "x.rate": [0.25, 0.5], "kv.gpu_kv_tokens": [35 * K, 70 * K],
                          "kv.kv_layout": ["gathered", "layered"], "x.pf": list(PFS)}),
                  **{"kv.tier": "writethrough", "sched.gang": False}),
        show=["ttft_mean", "ttft_p50", "ttft_p99", "queue_mean", "load_wait_mean", "prefetch_issued",
              "prefetch_used", "prefetch_late", "prefetch_wasted", "h2d_demand_GB", "h2d_prefetch_GB"],
    ),
    "F5": dict(
        kind="sweep",
        question="调度策略(排队顺序 / 抢占牺牲者 / chunk 预算)对排队这一关键路径的影响",
        grid=plus(grid(**{"x.workload": ["mixed"], "x.rho": [0.7, 0.85, 1.0, 1.15],
                          "sched.queue": ["fcfs", "skip", "srpt", "affinity"],
                          "sched.victim": ["latest", "cheapest"],
                          "sched.max_batch_tokens": [1024, 2048, 4096]}), **{"x.cfg": "ref"})
        + plus(grid(**{"x.workload": ["mixed"], "x.rho": [0.7, 0.85, 1.0, 1.15],
                       "sched.queue": ["fcfs", "affinity"], "sched.victim": ["latest"],
                       "sched.max_batch_tokens": [512, 8192]}), **{"x.cfg": "ref"}),
        show=SWEEP_SHOW + ["queue_p99", "queue_max", "preempted_reqs", "redundant_tokens", "tbt_p99"],
    ),
    "F6": dict(
        kind="sweep",
        question="按同一负载率 ρ 跨硬件比较：CPU 层收益是否由'重算/搬回代价比'决定，而非 GPU 型号",
        grid=plus(grid(**{"x.workload": ["multiturn", "shared"], "hw.preset": ["4090", "a800"],
                          "m.model": ["7b", "qwen3-14b"], "x.rho": [0.5, 0.85],
                          "kv.tier": ["none"], "kv.evict": ["lru", "gdsf"]}), **{"sched.gang": False})
        + plus(grid(**{"x.workload": ["multiturn", "shared"], "hw.preset": ["4090", "a800"],
                       "m.model": ["7b", "qwen3-14b"], "x.rho": [0.5, 0.85],
                       "kv.tier": ["writeback", "writethrough"], "kv.evict": ["lru", "gdsf"],
                       "kv.kv_layout": ["gathered", "layered"]}), **{"sched.gang": False}),
        show=SWEEP_SHOW + ["hit_rate", "stall_time", "recompute_load_ratio"],
    ),
    "F7": dict(
        kind="capacity",
        question="耦合消融：从全开配置每次去掉一项 / 从全关配置每次加一项，λ* 的变化",
        grid=[{"x.workload": "mixed", "x.abl": n} for n in ABL],
        show=CAP_SHOW + ["hit_rate", "preempted_reqs"],
    ),
}


# ---------------------------------------------------------------- 构建与运行
def resolve(params, named=None):
    """把 x.<组>=<名字> 展开成具体参数（在主进程里做，子进程不依赖各脚本自己的命名表）。"""
    named = NAMED if named is None else named
    out = {}
    for k, v in params.items():
        if k.startswith("x.") and k[2:] in named:
            out.update(named[k[2:]][v])
    for k, v in params.items():
        if not (k.startswith("x.") and k[2:] in named):
            out[k] = v
    return out


def build(p, ctx):
    """p：已展开的参数。"""
    kv = {"gpu_kv_tokens": GPU_L, "cpu_kv_tokens": CPU_BIG}
    sched, wl, hw, mm, x = {}, {}, {}, {}, {}
    for k, v in p.items():
        scope, name = k.split(".", 1)
        {"kv": kv, "sched": sched, "wl": wl, "hw": hw, "m": mm, "x": x}[scope][name] = v
    preset = hw.pop("preset", ctx["hw"])
    h = replace(ctx["hws"][preset])
    for k, v in hw.items():
        if v != "calib":
            setattr(h, k, v)
    if kv.get("prefetch") or kv.get("future_hint"):
        kv.setdefault("prefetch_depth", 8)
    model = get_model(mm.get("model", ctx["model"]))
    # max_wall：严重过载的探测点会非常慢，超时直接记为"不达标"（未完成的请求计入分母）
    cfg = SimConfig(model=model, hw=h, kv=KVConfig(**kv), sched=SchedConfig(**sched), max_time=2e5,
                    max_wall=ctx.get("max_wall", 300.0))
    return cfg, wl, x, preset


def cap_key(workload, preset, model_name):
    return f"{workload}|{preset}|{model_name}"


def make_workload(name, bs, seed, mult, size, extra):
    """到达速率 × mult，请求数 × mult × size：到达窗口长度固定（size 只缩短窗口），
    并发量随 mult 真实增长。否则（请求数固定）多轮对话的并发上限 = 会话数，加速率也压不垮系统。"""
    if name == "mixed":
        return Mixed(bs, seed, scale=0.5, rate_mult=mult, count_mult=mult * size)
    kw = dict(extra)
    kw["rate"] = BASE_RATE[name] * mult
    ck, n = COUNT[name]
    kw.setdefault(ck, max(1, round(n * mult * size)))
    return WORKLOADS[name](bs, seed, **kw)


def simulate(params, seed, ctx, mult=None):
    cfg, wl_kw, x, preset = build(params, ctx)
    if mult is None:
        if "rho" in x:
            key = cap_key(x["workload"], preset, cfg.model.name)
            cap = ctx["capacity"].get(key, {}).get("ref")
            if cap is None:
                if not ctx["smoke"]:
                    raise RuntimeError(f"缺少容量 {key}：请先运行 F0（--only F0）")
                cap = 1.0
            mult = x["rho"] * cap
        else:
            mult = x.get("rate", 1.0)
    wl = make_workload(x["workload"], cfg.kv.block_size, seed, mult, ctx["size"], wl_kw)
    m = Simulator(cfg, wl).run()
    m["rate_mult"] = mult
    return m


def capacity_search(params, seed, ctx):
    """几何二分：找满足 slo_attain ≥ SLO_TARGET 的最大到达速率倍数。"""
    n_eval = [0]

    def ev(mult):
        n_eval[0] += 1
        m = simulate(params, seed, ctx, mult)
        return m["slo_attain"] >= SLO_TARGET and not m["timeout"], m

    ok, m = ev(1.0)
    if ok:
        lo, mlo, hi = 1.0, m, 2.0
        while hi <= MULT_MAX:
            ok, m = ev(hi)
            if not ok:
                break
            lo, mlo, hi = hi, m, hi * 2
        else:
            hi = None                          # 到上限都满足
    else:
        hi, lo, mlo = 1.0, 0.5, None
        while lo >= MULT_MIN:
            ok, m = ev(lo)
            if ok:
                mlo = m
                break
            hi, lo = lo, lo / 2
        if mlo is None:
            out = dict(m)
            out.update(lambda_mult=0.0, lambda_rps=0.0, n_eval=n_eval[0])
            return out
    if hi is not None:
        for _ in range(ctx["bisect"]):
            mid = math.sqrt(lo * hi)
            ok, m = ev(mid)
            if ok:
                lo, mlo = mid, m
            else:
                hi = mid
    out = dict(mlo)
    out.update(lambda_mult=lo, lambda_rps=mlo["offered_rps"], n_eval=n_eval[0])
    return out


def run_job(job):
    """job = (实验名, kind, 原始参数(用于展示), 展开后的参数, seed, ctx)"""
    exp_name, kind, params, resolved, seed, ctx = job
    t0 = time.time()
    if kind == "capacity":
        m = capacity_search(resolved, seed, ctx)
    else:
        m = simulate(resolved, seed, ctx)
    m["wall_s"] = time.time() - t0
    return exp_name, params, seed, m


# ---------------------------------------------------------------- 汇总
T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}


def mean_ci(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and x == x and not math.isinf(x)]
    if not xs:
        return float("nan"), float("nan")
    mu = sum(xs) / len(xs)
    if len(xs) < 2:
        return mu, float("nan")
    return mu, T95.get(len(xs), 1.96) * statistics.stdev(xs) / math.sqrt(len(xs))


def fmt(v):
    if isinstance(v, float):
        if v != v:
            return "-"
        if math.isinf(v):
            return "inf"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.3g}"
    return str(v)


def fmt_ci(mu, ci):
    return fmt(mu) if ci != ci else f"{fmt(mu)} ±{fmt(ci)}"


def aggregate(rows):
    """rows: [(params, seed, metrics)] → {params_tuple: {metric: (mean, ci)}}, 参数列表"""
    pkeys = list(dict.fromkeys(k for p, _, _ in rows for k in p))
    agg = defaultdict(list)
    for p, s, m in rows:
        agg[tuple(p.get(k) for k in pkeys)].append(m)
    out = {}
    for key, ms in agg.items():
        mk = dict.fromkeys(k for m in ms for k in m)
        out[key] = {k: mean_ci([m.get(k, float("nan")) for m in ms]) for k in mk}
    return out, pkeys


def write_outputs(name, rows, outdir, exp=None, extra=None):
    exp = EXPERIMENTS[name] if exp is None else exp
    extra = EXTRA if extra is None else extra
    pkeys = list(dict.fromkeys(k for p, _, _ in rows for k in p))
    mkeys = list(dict.fromkeys(k for _, _, m in rows for k in m))
    with open(os.path.join(outdir, f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(pkeys + ["seed"] + mkeys)
        for p, s, m in rows:
            w.writerow([p.get(k, "") for k in pkeys] + [s] + [m.get(k, "") for k in mkeys])

    agg, pkeys = aggregate(rows)
    varying = [i for i, k in enumerate(pkeys) if len({key[i] for key in agg}) > 1]
    const = {pkeys[i]: next(iter(agg))[i] for i in range(len(pkeys)) if i not in varying}
    show = exp["show"]
    md = [f"\n## {name}（{exp['kind']}）\n\n**问题**：{exp['question']}\n"]
    if const:
        md.append("固定参数：" + "，".join(f"`{k}={fmt(v)}`" for k, v in const.items()) + "\n")
    md.append("| " + " | ".join([pkeys[i].split(".")[-1] for i in varying] + show) + " |")
    md.append("|" + "---|" * (len(varying) + len(show)))
    for key in sorted(agg, key=lambda t: tuple(str(x) for x in t)):
        vals = [fmt_ci(*agg[key].get(k, (float("nan"), float("nan")))) for k in show]
        md.append("| " + " | ".join([fmt(key[i]) for i in varying] + vals) + " |")
    md += extra.get(name, lambda a, p: [])(agg, pkeys)
    with open(os.path.join(outdir, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def _rows_by(agg, pkeys, **match):
    idx = {k: i for i, k in enumerate(pkeys)}
    for key, ms in agg.items():
        if all(key[idx[k]] == v for k, v in match.items() if k in idx):
            yield {k: key[i] for k, i in idx.items()}, ms


def extra_f2(agg, pkeys):
    """每个 (负载, CPU 容量, ρ)：自适应/选择性写穿相对"当点最优固定策略"的差距。"""
    md = ["\n**与当点最优固定策略的差距**（TTFT_p99，正数 = 更差；判定标准：都 ≤ +5%）\n",
          "| workload | cpu_kv_tokens | rho | 最优固定策略 | 最优 p99 | selective_wt | adaptive |", "|---|---|---|---|---|---|---|"]
    pts = defaultdict(dict)
    for p, ms in _rows_by(agg, pkeys):
        pts[(p.get("x.workload"), p.get("kv.cpu_kv_tokens"), p.get("x.rho"))][p.get("kv.tier")] = ms["ttft_p99"][0]
    for k in sorted(pts, key=lambda t: tuple(str(x) for x in t)):
        d = pts[k]
        fixed = {t: v for t, v in d.items() if t in ("writeback", "writethrough", "flush_on_release")}
        if not fixed:
            continue
        bt = min(fixed, key=fixed.get)
        best = fixed[bt]
        gap = lambda t: fmt(100 * (d[t] - best) / best) + "%" if t in d and best else "-"  # noqa: E731
        md.append(f"| {k[0]} | {fmt(k[1])} | {k[2]} | {bt} | {fmt(best)} | {gap('selective_wt')} | {gap('adaptive')} |")
    return md


def extra_f6(agg, pkeys):
    """CPU 层收益 vs 重算/搬回代价比：所有点是否落在同一条曲线上。"""
    md = ["\n**CPU 层收益 vs 重算/搬回代价比**（收益 = 无 CPU 层最优 TTFT / 写穿最优 TTFT；按代价比排序）\n",
          "| 代价比 | workload | preset | model | layout | rho | TTFT 无CPU层 | TTFT 写穿 | 收益(倍) | goodput 收益(倍) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    none_, wt = defaultdict(list), defaultdict(list)
    for p, ms in _rows_by(agg, pkeys):
        base = (p.get("x.workload"), p.get("hw.preset"), p.get("m.model"), p.get("x.rho"))
        if p.get("kv.tier") == "none":
            none_[base].append(ms)
        elif p.get("kv.tier") == "writethrough":
            wt[base + (p.get("kv.kv_layout"),)].append(ms)
    lines = []
    for k, lst in wt.items():
        nl = none_.get(k[:4])
        if not nl:
            continue
        tn = min(m["ttft_mean"][0] for m in nl)
        tw = min(m["ttft_mean"][0] for m in lst)
        gn = max(m["goodput_rps"][0] for m in nl)
        gw = max(m["goodput_rps"][0] for m in lst)
        ratio = lst[0]["recompute_load_ratio"][0]
        lines.append((ratio, f"| {fmt(ratio)} | {k[0]} | {k[1]} | {k[2]} | {k[4]} | {k[3]} | {fmt(tn)} | {fmt(tw)} | "
                             f"{fmt(tn / tw if tw else float('nan'))} | {fmt(gw / gn if gn else float('nan'))} |"))
    md += [line for _, line in sorted(lines)]
    return md


def extra_f7(agg, pkeys):
    md = ["\n**消融**（λ* 相对全开配置的变化；正数 = 去掉该项后容量下降多少）\n",
          "| 特性 | 全开 − 该项 | 全关 + 该项 |", "|---|---|---|"]
    lam = {p.get("x.abl"): ms["lambda_mult"][0] for p, ms in _rows_by(agg, pkeys)}
    full, none_ = lam.get("full"), lam.get("none")
    if not full or none_ is None:
        return md
    for f in FEATURES:
        a = lam.get(f"full-{f}")
        b = lam.get(f"none+{f}")
        da = fmt(100 * (full - a) / full) + "%" if a is not None else "-"
        db = fmt(100 * (b - none_) / none_) + "%" if b is not None and none_ else "-"
        md.append(f"| {f} | {da} | {db} |")
    md.append(f"\n全开 λ* = {fmt(full)}，全关 λ* = {fmt(none_)}（倍数，相对负载基准速率）")
    return md


EXTRA = {"F2": extra_f2, "F6": extra_f6, "F7": extra_f7}


def update_capacity(rows, path):
    cap = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    acc = defaultdict(list)
    for p, s, m in rows:
        model = get_model(p["m.model"]).name
        acc[(cap_key(p["x.workload"], p["hw.preset"], model), p["x.cfg"])].append(m["lambda_mult"])
    for (key, c), xs in acc.items():
        cap.setdefault(key, {})[c] = sum(xs) / len(xs)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cap, f, ensure_ascii=False, indent=1)
    return cap


# ---------------------------------------------------------------- 主程序
def run_main(experiments, extra, named, default_out, title, cap_files=(), after_batch=None,
             summary_name="summary.md"):
    """通用入口：experiments = {名字: dict(kind, question, grid, show)}。
    cap_files：额外读取的容量文件（ρ 归一化用，如第二轮的 capacity.json）；after_batch(名字, rows, ctx, outdir)。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="实验名")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--calib", default=None, help="含 pcie.json / compute.json 的目录")
    ap.add_argument("--model", default="qwen3-14b", help="预设名或模型目录(读 config.json)")
    ap.add_argument("--hw", default="a800", choices=list(HW_PRESETS), help="本机硬件预设（实测校准只作用于它）")
    ap.add_argument("--out", default=default_out)
    ap.add_argument("--size", type=float, default=1.0, help="负载规模（请求数）缩放")
    ap.add_argument("--bisect", type=int, default=5, help="容量二分迭代次数（5 次 ≈ 2%% 精度）")
    ap.add_argument("--max-wall", type=float, default=300.0, help="单次模拟墙钟上限(秒)，超出视为过载")
    ap.add_argument("--smoke", action="store_true", help="本地冒烟：size=0.1、每个实验前 3 个点、二分 1 次")
    args = ap.parse_args()
    if args.smoke:
        args.size, args.bisect, args.seeds = min(args.size, 0.1), 1, args.seeds[:1]
        args.out = args.out.rstrip("/\\") + "_smoke"

    hws = {k: replace(v) for k, v in HW_PRESETS.items()}
    if args.calib:
        load_calibration(hws[args.hw], args.calib)
    os.makedirs(args.out, exist_ok=True)
    capacity = {}
    for f in list(cap_files) + [os.path.join(args.out, "capacity.json")]:
        if os.path.exists(f):
            for k, v in json.load(open(f, encoding="utf-8")).items():
                capacity.setdefault(k, {}).update(v)
    ctx = dict(hws=hws, hw=args.hw, model=args.model, capacity=capacity, size=args.size,
               bisect=args.bisect, smoke=args.smoke, max_wall=args.max_wall)

    names = args.only or list(experiments)
    for n in names:
        if n not in experiments:
            sys.exit(f"未知实验 {n}，可选 {list(experiments)}")
    print(f"模型 {get_model(args.model).name}，硬件 {args.hw}: {hws[args.hw]}")
    print(f"seeds={args.seeds}  jobs={args.jobs}  size={args.size}  输出 {args.out}")

    needs_cap = lambda n: any("x.rho" in p for p in experiments[n]["grid"])  # noqa: E731
    batches = [[n for n in names if not needs_cap(n)], [n for n in names if needs_cap(n)]]
    t0 = time.time()
    with Pool(args.jobs) as pool:
        for batch in batches:
            if not batch:
                continue
            if any(needs_cap(n) for n in batch) and not ctx["capacity"] and not args.smoke:
                sys.exit(f"{batch} 需要容量文件（ρ 归一化）：{list(cap_files) or 'capacity.json'}")
            jobs = []
            for n in batch:
                exp = experiments[n]
                g = exp["grid"][:3] if args.smoke else exp["grid"]
                jobs += [(n, exp["kind"], p, resolve(p, named), s, ctx) for p in g for s in args.seeds]
            # 容量搜索任务耗时长，先发出去，减少尾部空等
            jobs.sort(key=lambda j: j[1] != "capacity")
            print(f"\n== {batch}：{len(jobs)} 个任务 ==", flush=True)
            results = defaultdict(list)
            for i, (n, p, s, m) in enumerate(pool.imap_unordered(run_job, jobs), 1):
                results[n].append((p, s, m))
                if i % 10 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
            for n in batch:
                write_outputs(n, results[n], args.out, experiments[n], extra)
                if after_batch:
                    after_batch(n, results[n], ctx, args.out)

    parts = [title.format(model=get_model(args.model).name, hw=args.hw, spec=hws[args.hw], seeds=args.seeds)]
    for n in experiments:
        f = os.path.join(args.out, f"{n}.md")
        if os.path.exists(f):
            parts.append(open(f, encoding="utf-8").read())
    summary = os.path.join(args.out, summary_name)
    with open(summary, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"\n完成，用时 {time.time() - t0:.0f}s → {summary}")


def _v2_after(n, rows, ctx, outdir):
    if n == "F0":
        ctx["capacity"] = update_capacity(rows, os.path.join(outdir, "capacity.json"))
        print(f"  容量已写入 {os.path.join(outdir, 'capacity.json')}")


def main():
    run_main(EXPERIMENTS, EXTRA, NAMED, os.path.join(ROOT, "results", "sim_v2"),
             "# 第二轮实验汇总\n\n模型 {model}；硬件 {hw} `{spec}`；seeds={seeds}（表中为均值 ±95% 置信区间半宽）；"
             "SLO：TTFT ≤ 2s 且 TPOT ≤ 100ms，λ* = 达标比例 ≥ 90% 时的最大到达速率倍数；"
             "ρ 按同一负载/硬件/模型下 ref(写穿+组调度) 的 λ* 归一化\n",
             after_batch=_v2_after, summary_name="summary_v2.md")


if __name__ == "__main__":
    main()
