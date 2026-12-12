"""第四轮实验：D 线 —— KV 缓存管理（先诊断，再优化）。

用法:
  python -m experiments.run_v4 --calib results --hw a800 --model <模型目录或预设> --jobs 30
  python -m experiments.run_v4 --only D0 --jobs 8
  python -m experiments.run_v4 --smoke --jobs 8        # 本地冒烟
输出: results/sim_v4/<实验>.csv、<实验>.md、summary_v4.md

所有实验都以第三轮 C4 的"全开"配置（当前架构）为基线，只改 KV 相关参数，并打开缺失分类（kv.miss_trace）。

实验：
  D0   缺失分类：负载 × CPU 层组织（无 / 排他+后台回写 / 写穿），在各自的 λ* 处
       把未命中拆成 首次 / 并发重复 / 容量 / 策略（对照 Belady OPT）
  D0c  CPU 层容量扫描：容量未命中随 CPU 容量怎么变（排他+后台回写）
  D0g  GPU KV 容量扫描：λ* 是否随显存增长 —— 判断 KV 是否是瓶颈
"""
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.run_v2 import K, ROOT, CAP_SHOW, grid, run_main, _rows_by, fmt  # noqa: E402
from experiments.run_v3 import NAMED as NAMED_V3, _ablation3  # noqa: E402

# ---------------------------------------------------------------- 命名配置
BASE = {**_ablation3()["full"], "kv.miss_trace": True}      # 当前架构（C4 全开）+ 缺失分类
TIER = {
    "none": {"kv.tier": "none", "kv.bg_writeback": False},
    "exclusive+bg": {"kv.tier": "exclusive", "kv.bg_writeback": True},
    "writethrough": {"kv.tier": "writethrough", "kv.bg_writeback": False},
}
NAMED = {**NAMED_V3, "base4": {"full": BASE}, "tier4": TIER}

MISS_SHOW = ["hit_rate", "opt_hit_frac", "opt_hit_frac_lo", "inf_hit_frac", "miss_compulsory", "miss_concurrent",
             "miss_capacity", "miss_policy", "miss_policy_lo"]
KV_SHOW = ["preempted_reqs", "avg_kv_util", "load_wait_mean", "stall_time"]
WLS = ["mixed", "multiturn", "shared", "agent"]


def _g(**kw):
    return [dict({"x.base4": "full"}, **g) for g in grid(**kw)]


EXPERIMENTS = {
    "D0": dict(
        kind="capacity",
        question="在 λ* 处，未命中主要是哪一类？首次（缓存再大也没用）/ 并发重复 / 容量（只能扩容或压缩）/ 策略（OPT 能命中）",
        grid=_g(**{"x.workload": WLS, "x.tier4": list(TIER)}),
        show=CAP_SHOW + MISS_SHOW + KV_SHOW,
    ),
    "D0c": dict(
        kind="capacity",
        question="CPU 层容量 × 负载：容量未命中能否靠加大 CPU 层消除？到多大时边际收益消失？",
        grid=_g(**{"x.workload": ["agent", "multiturn"], "x.tier4": ["exclusive+bg"],
                   "kv.cpu_kv_tokens": [70 * K, 140 * K, 460 * K, 1400 * K, 4000 * K]}),
        show=CAP_SHOW + MISS_SHOW + KV_SHOW,
    ),
    "D0g": dict(
        kind="capacity",
        question="GPU KV 容量 × 负载：λ* 随显存增长多少？（增长明显 = KV 是瓶颈，压缩/量化值得做）",
        grid=_g(**{"x.workload": ["agent", "mixed"], "x.tier4": ["exclusive+bg"],
                   "kv.gpu_kv_tokens": [70 * K, 140 * K, 280 * K, 560 * K]}),
        show=CAP_SHOW + MISS_SHOW + KV_SHOW + ["tpot_mean"],
    ),
}
for _e in EXPERIMENTS.values():   # 未指定时 GPU KV 140k、CPU 层 460k（与前几轮一致）
    _e["grid"] = [dict({"kv.gpu_kv_tokens": 140 * K}, **g) if "kv.gpu_kv_tokens" not in g else g for g in _e["grid"]]


# ---------------------------------------------------------------- 汇总附表
def extra_breakdown(agg, pkeys):
    """把未命中按类别换算成"占全部可匹配 block 的百分比"，并给出各类别对应的优化方向。"""
    md = ["\n**未命中构成**（占全部可匹配 block；OPT 两列 = 乐观 / 保守容量下最优替换的命中率）\n",
          "| " + " | ".join(k.split(".")[-1] for k in pkeys if k.startswith(("x.workload", "x.tier4", "kv.")))
          + " | 实际命中 | OPT 命中 | 无限缓存命中 | 首次 | 并发重复 | 容量 | 策略(上界/下界) | 主导类别 |",
          "|" + "---|" * (len([k for k in pkeys if k.startswith(("x.workload", "x.tier4", "kv."))]) + 8)]
    keys = [k for k in pkeys if k.startswith(("x.workload", "x.tier4", "kv."))]
    pct = lambda v: fmt(100 * v) + "%"  # noqa: E731
    rows = []
    for p, ms in _rows_by(agg, pkeys):
        g = lambda k: ms.get(k, (float("nan"),))[0]  # noqa: E731
        cls = {"首次": g("miss_compulsory"), "并发重复": g("miss_concurrent"), "容量": g("miss_capacity"),
               "策略": g("miss_policy")}
        dom = max(cls, key=lambda k: cls[k] if cls[k] == cls[k] else -1)
        rows.append((tuple(str(p.get(k)) for k in keys),
                     "| " + " | ".join(fmt(p.get(k)) for k in keys)
                     + f" | {pct(g('blk_hit_frac'))} | {pct(g('opt_hit_frac'))} / {pct(g('opt_hit_frac_lo'))}"
                     f" | {pct(g('inf_hit_frac'))} | {pct(cls['首次'])} | {pct(cls['并发重复'])} | {pct(cls['容量'])}"
                     f" | {pct(cls['策略'])} / {pct(g('miss_policy_lo'))} | {dom} |"))
    md += [r for _, r in sorted(rows)]
    md.append("\n对应方向：首次 → 只能减少 KV 字节/计算（量化、稀疏）；并发重复 → 准入时等待在途前缀（类比 MSHR 合并）；"
              "容量 → 扩容 / 压缩 / 第三层存储；策略 → 改淘汰、分层组织、写策略。")
    return md


def extra_scan(key):
    def f(agg, pkeys):
        md = [f"\n**λ\\* 随 `{key}` 的变化**（相对最小容量）\n", "| workload | " + key.split(".")[-1]
              + " | λ* | 相对 | 命中 | 容量未命中 |", "|---|---|---|---|---|---|"]
        pts = defaultdict(dict)
        for p, ms in _rows_by(agg, pkeys):
            pts[p.get("x.workload")][p.get(key)] = ms
        for w in sorted(pts):
            d = pts[w]
            xs = sorted(d)
            b = d[xs[0]]["lambda_mult"][0]
            for x in xs:
                lam = d[x]["lambda_mult"][0]
                md.append(f"| {w} | {fmt(x)} | {fmt(lam)} | {fmt(100 * (lam / b - 1)) + '%' if b else '-'}"
                          f" | {fmt(100 * d[x]['hit_rate'][0])}% | {fmt(100 * d[x]['miss_capacity'][0])}% |")
        return md
    return f


EXTRA = {
    "D0": extra_breakdown,
    "D0c": lambda a, p: extra_breakdown(a, p) + extra_scan("kv.cpu_kv_tokens")(a, p),
    "D0g": lambda a, p: extra_breakdown(a, p) + extra_scan("kv.gpu_kv_tokens")(a, p),
}


def main():
    run_main(EXPERIMENTS, EXTRA, NAMED, os.path.join(ROOT, "results", "sim_v4"),
             "# 第四轮实验汇总（D 线：KV 缓存管理）\n\n模型 {model}；硬件 {hw} `{spec}`；seeds={seeds}"
             "（均值 ±95% CI）；SLO：TTFT ≤ 2s 且 TPOT ≤ 100ms；λ* = 达标比例 ≥ 90% 时的最大到达速率倍数；"
             "基线 = 第三轮 C4 全开配置；未注明时 GPU KV 140k token、CPU 层 460k token\n",
             summary_name="summary_v4.md")


if __name__ == "__main__":
    main()
