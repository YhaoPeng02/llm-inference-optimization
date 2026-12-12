"""实验矩阵 E1–E5（模拟器）。

用法:
  python -m experiments.run_experiments                      # 全部实验，默认硬件参数
  python -m experiments.run_experiments --calib results      # 用 4090 实测参数
  python -m experiments.run_experiments --only E1 E4 --seeds 0 1 2 --jobs 12
输出: results/sim/<实验>.csv 与 results/sim/summary.md
"""
import argparse
import csv
import itertools
import os
import sys
import time
from collections import defaultdict
from dataclasses import replace
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kvsim.config import SimConfig, KVConfig, SchedConfig, HW_PRESETS, MODELS, get_model  # noqa: E402
from kvsim.costmodel import load_calibration  # noqa: E402
from kvsim.sim import Simulator  # noqa: E402
from kvsim.workload import WORKLOADS  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "sim")


def grid(**axes):
    keys = list(axes)
    for vals in itertools.product(*axes.values()):
        yield dict(zip(keys, vals))


# KV 容量统一用 token 数表示，保证 7B/14B、4090/A800 之间可比：
#   70k tok ≈ 7B 的 4GB ≈ 14B 的 13.4GB；240k tok ≈ 14B 在 A800 上放完权重后的实际 KV 上限(~46GB)
#   CPU 层 460k tok ≈ 14B 的 88GB（A800 机器内存 120GB）
K = 1000
GPU_S, GPU_M, GPU_L = 35 * K, 70 * K, 140 * K
CPU_BIG = 460 * K

# 每个实验：负载、负载参数、配置网格、汇总时展示的指标
EXPERIMENTS = {
    "E1_evict": dict(
        question="代价感知淘汰(GDS/GDSF)是否优于 LRU？未来提示有多大作用？",
        workload="shared", wl_kw=dict(rate=4.0),
        grid=list(grid(**{"kv.evict": ["lru", "gds", "gdsf"], "kv.future_hint": [False, True],
                          "kv.tier": ["none", "writethrough"],
                          "kv.gpu_kv_tokens": [GPU_S, GPU_M, GPU_L]})),
        show=["hit_rate", "hit_cpu_frac", "redundant_tokens", "ttft_mean", "ttft_p99",
              "ttft_mean[shared:hot]", "throughput_tok_s"],
    ),
    "E2_write": dict(
        question="写回 / 写穿 / 释放时刷写 的取舍；CPU 层容量的影响",
        workload="multiturn", wl_kw={},
        grid=[{"kv.tier": "none", "kv.gpu_kv_tokens": g, "kv.evict": e, "kv.cpu_kv_tokens": CPU_BIG}
              for g in [GPU_M, GPU_L, 240 * K] for e in ["lru", "gds"]]
        + list(grid(**{"kv.tier": ["writeback", "writethrough", "flush_on_release"],
                       "kv.gpu_kv_tokens": [GPU_M, GPU_L, 240 * K],
                       "kv.cpu_kv_tokens": [GPU_L, CPU_BIG], "kv.evict": ["lru", "gds"]})),
        show=["hit_rate", "hit_cpu_frac", "stall_time", "wb_sync_blocks", "d2h_GB",
              "ttft_mean", "ttft_p99", "tbt_p99", "throughput_tok_s"],
    ),
    "E3_prefetch": dict(
        question="预取的覆盖率/及时性/污染；预取距离与未来提示",
        workload="multiturn", wl_kw=dict(rate=1.4),
        grid=[{"kv.tier": "writethrough", "kv.prefetch": False, "kv.gpu_kv_tokens": g} for g in [GPU_M, GPU_L]]
        + list(grid(**{"kv.tier": ["writethrough"], "kv.prefetch": [True], "kv.gpu_kv_tokens": [GPU_M, GPU_L],
                       "kv.prefetch_depth": [2, 8, 32], "kv.future_hint": [False, True],
                       "kv.prefetch_evict_clean": [False, True]})),
        show=["ttft_mean", "ttft_p99", "load_wait_mean", "prefetch_issued", "prefetch_used",
              "prefetch_late", "prefetch_wasted", "h2d_demand_GB", "h2d_prefetch_GB", "hit_rate"],
    ),
    "E4_gang": dict(
        question="组调度(成组准入+fork+成组抢占)的收益",
        workload="gang", wl_kw={},
        grid=list(grid(**{"sched.gang": [False, True], "kv.gpu_kv_tokens": [GPU_M, GPU_L, 240 * K],
                          "wl.n": [4, 8], "kv.tier": ["none", "writethrough"]})),
        show=["gang_lat_mean", "gang_lat_p99", "ttft_mean", "redundant_tokens", "preempted_reqs",
              "prefill_tokens", "throughput_tok_s"],
    ),
    "E5_coupling": dict(
        question="四项技术的耦合：单独开 vs 组合开",
        workload="mixed", wl_kw={},
        grid=list(grid(**{"kv.evict": ["lru", "gdsf"], "kv.tier": ["none", "writethrough"],
                          "kv.prefetch": [False, True], "kv.future_hint": [True],
                          "kv.prefetch_evict_clean": [True], "sched.gang": [False, True],
                          "kv.gpu_kv_tokens": [GPU_L]})),
        show=["ttft_mean", "ttft_p99", "tbt_p99", "gang_lat_mean", "hit_rate", "redundant_tokens",
              "preempted_reqs", "throughput_tok_s"],
    ),
    # 范式迁移的核心问题：同一策略在不同硬件/模型上，最优解是否改变？
    # A800 算力/带宽约为 4090 的 2 倍，但 PCIe 一样 → "重算 vs 搬回" 的天平移动
    "E6_hw_multiturn": dict(
        question="跨硬件：4090 vs A800、7B vs 14B 下，CPU 层与写策略的收益是否改变？",
        workload="multiturn", wl_kw={},
        grid=list(grid(**{"hw.preset": ["4090", "a800"], "m.model": ["7b", "qwen3-14b"],
                          "kv.tier": ["none", "writeback", "writethrough"], "kv.evict": ["lru", "gdsf"],
                          "kv.gpu_kv_tokens": [GPU_M]})),
        show=["hit_rate", "stall_time", "ttft_mean", "ttft_p99", "tbt_p99", "throughput_tok_s", "sim_time"],
    ),
    "E6_hw_shared": dict(
        question="跨硬件：代价感知淘汰的收益是否随硬件改变？",
        workload="shared", wl_kw=dict(rate=4.0),
        grid=list(grid(**{"hw.preset": ["4090", "a800"], "m.model": ["7b", "qwen3-14b"],
                          "kv.tier": ["none", "writethrough"], "kv.evict": ["lru", "gds", "gdsf"],
                          "kv.gpu_kv_tokens": [GPU_M]})),
        show=["hit_rate", "redundant_tokens", "ttft_mean", "ttft_p99", "throughput_tok_s"],
    ),
}


def build(params, hws, model_name):
    """hws: {预设名: HardwareSpec}（已应用实测校准）。"""
    kv, sched, wl, hw, mm = {"cpu_kv_tokens": CPU_BIG}, {}, {}, {}, {}
    for k, v in params.items():
        scope, name = k.split(".", 1)
        {"kv": kv, "sched": sched, "wl": wl, "hw": hw, "m": mm}[scope][name] = v
    if kv.get("prefetch") or kv.get("future_hint"):
        kv.setdefault("prefetch_depth", 8)
    cfg = SimConfig(model=get_model(mm.get("model", model_name)),
                    hw=replace(hws[hw.get("preset", "_default")]),
                    kv=KVConfig(**kv), sched=SchedConfig(**sched))
    return cfg, wl


def run_one(job):
    exp_name, params, seed, hws, model_name = job
    exp = EXPERIMENTS[exp_name]
    cfg, wl_over = build(params, hws, model_name)
    kw = dict(exp["wl_kw"], **wl_over)
    t0 = time.time()
    wl = WORKLOADS[exp["workload"]](cfg.kv.block_size, seed, **kw) if exp["workload"] != "mixed"         else WORKLOADS["mixed"](cfg.kv.block_size, seed)
    m = Simulator(cfg, wl).run()
    m["wall_s"] = time.time() - t0
    return exp_name, params, seed, m


def fmt(v):
    if isinstance(v, float):
        if v != v:
            return "-"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.3g}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--calib", default=None, help="含 pcie.json / compute.json 的目录")
    ap.add_argument("--model", default="qwen3-14b", help="预设名或模型目录(读 config.json)")
    ap.add_argument("--hw", default="a800", choices=list(HW_PRESETS), help="本机硬件预设（实测校准只作用于它）")
    args = ap.parse_args()

    hws = {k: replace(v) for k, v in HW_PRESETS.items()}
    if args.calib:
        load_calibration(hws[args.hw], args.calib)
    hws["_default"] = hws[args.hw]
    hw, model = hws[args.hw], get_model(args.model)
    names = args.only or list(EXPERIMENTS)
    jobs = [(n, p, s, hws, args.model) for n in names for p in EXPERIMENTS[n]["grid"] for s in args.seeds]
    print(f"{len(jobs)} 次模拟, {args.jobs} 进程, 模型 {model.name}, 硬件 {args.hw}: {hw}")
    os.makedirs(OUT, exist_ok=True)

    t0 = time.time()
    results = defaultdict(list)
    with Pool(args.jobs) as pool:
        for i, (n, p, s, m) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            results[n].append((p, s, m))
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)

    md = [f"# 模拟实验汇总\n\n模型 {model.name}（E6 除外）；硬件 {args.hw} `{hw}`；seeds={args.seeds}（表中为均值）\n"]
    for n in names:
        rows = results[n]
        pkeys = list(EXPERIMENTS[n]["grid"][0].keys())
        pkeys += [k for p, _, _ in rows for k in p if k not in pkeys]
        pkeys = list(dict.fromkeys(pkeys))
        mkeys = list(dict.fromkeys(k for _, _, m in rows for k in m))
        with open(os.path.join(OUT, f"{n}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(pkeys + ["seed"] + mkeys)
            for p, s, m in rows:
                w.writerow([p.get(k, "") for k in pkeys] + [s] + [m.get(k, "") for k in mkeys])
        # 按参数聚合 seed 均值
        agg = defaultdict(list)
        for p, s, m in rows:
            agg[tuple(p.get(k) for k in pkeys)].append(m)
        show = EXPERIMENTS[n]["show"]
        md.append(f"\n## {n}\n\n**问题**：{EXPERIMENTS[n]['question']}\n")
        md.append("| " + " | ".join([k.split('.')[-1] for k in pkeys] + show) + " |")
        md.append("|" + "---|" * (len(pkeys) + len(show)))
        for key in sorted(agg, key=lambda t: tuple(str(x) for x in t)):
            ms = agg[key]
            vals = []
            for k in show:
                xs = [m.get(k, float("nan")) for m in ms]
                xs = [x for x in xs if x == x]
                vals.append(fmt(sum(xs) / len(xs)) if xs else "-")
            md.append("| " + " | ".join([fmt(x) for x in key] + vals) + " |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"完成，用时 {time.time() - t0:.0f}s → {OUT}")


if __name__ == "__main__":
    main()
