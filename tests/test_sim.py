"""小规模全组合运行，每步校验 KV 不变量。用法: python -m tests.test_sim [进程数] [all|v1|v2|v3]"""
import itertools
import sys
import time
import traceback
from multiprocessing import Pool

from kvsim.config import SimConfig, KVConfig, SchedConfig
from kvsim.sim import Simulator
from kvsim.workload import MultiTurn, SharedPrefix, ParallelSampling, Mixed, TreeOfThought, Agent


def small(name, bs):
    if name == "multiturn":
        return MultiTurn(bs, 1, n_sessions=30, rate=2.0, think=2.0)
    if name == "shared":
        return SharedPrefix(bs, 1, n_reqs=150, rate=10.0, n_prefix=5)
    if name == "gang":
        return ParallelSampling(bs, 1, n_groups=15, rate=1.0)
    if name == "tot":
        return TreeOfThought(bs, 1, n_groups=12, rate=1.0)
    if name == "agent":
        return Agent(bs, 1, n_sessions=20, rate=0.5, sys_len=(1000, 2000), user_len=(200, 1000), max_ctx=6000)
    return Mixed(bs, 1, scale=0.08)


def configs():
    for c in itertools.product(["multiturn", "shared", "gang", "mixed"],
                               ["none", "writeback", "writethrough", "flush_on_release"],
                               ["lru", "gds", "gdsf"], [False, True], [False, True], [False, True]):
        if c[5] and c[0] not in ("gang", "mixed"):
            continue
        yield c


def v2_configs():
    """第二轮新增选项：写策略 × 排队策略 × 牺牲者 × (按层存储/公平总线/重叠 | 预取节流/提前通知)。"""
    variants = [{},
                dict(kv_layout="layered", copy_prio="fair", overlap=True),
                dict(prefetch_throttle=True, prefetch_lead=1.0)]
    i = 0
    for wl in ["multiturn", "shared", "gang", "mixed"]:
        for tier in ["selective_wt", "adaptive", "writethrough"]:
            for q, victim in [("fcfs", "cheapest"), ("skip", "latest"), ("srpt", "cheapest"), ("affinity", "latest")]:
                yield ("v2", wl, tier, q, victim, wl in ("gang", "mixed"), variants[i % 3])
                i += 1


def build_v2(c):
    _, wl, tier, q, victim, gang, var = c
    var = dict(var)
    overlap = var.pop("overlap", False)
    pf = "prefetch_throttle" in var
    kv = KVConfig(gpu_kv_gb=0.6, cpu_kv_gb=0.8 if tier == "adaptive" else 2.0, tier=tier, evict="gdsf",
                  prefetch=pf, future_hint=pf, prefetch_evict_clean=pf, **var)
    return SimConfig(kv=kv, sched=SchedConfig(gang=gang, max_batch_tokens=1024, queue=q, victim=victim,
                                              starve_s=3.0, overlap=overlap), check_invariants=True), wl


def v3_configs():
    """第三轮：写策略(排他/自动/后台回写) × 淘汰/重载 × 调度引擎(多步/Graph/预算) × 排队(老化/降级/关键路径) × 抢占。"""
    kvs = [dict(tier="exclusive", bg_writeback=True), dict(tier="auto", bg_writeback=True),
           dict(tier="writeback", bg_writeback=True, evict="bottleneck", reload="dynamic"),
           dict(tier="none", evict="bottleneck"), dict(tier="exclusive", reload="dynamic", evict="bottleneck")]
    scheds = [dict(multi_step=4, graph_bucket=8, overlap=True, budget="knee"),
              dict(budget="slo", queue="srpt", aging=500.0, demote_after=3.0),
              dict(queue="critical", victim="most_remaining", preempt_mode="swap"),
              dict(multi_step=8, budget="slo", victim="cheapest", preempt_mode="swap", queue="skip")]
    i = 0
    for wl in ["multiturn", "shared", "gang", "mixed", "tot"]:
        for kvd in kvs:
            yield ("v3", wl, kvd, scheds[i % len(scheds)])
            i += 1


def build_v3(c):
    _, wl, kvd, sd = c
    sd = dict(sd)
    sd.setdefault("gang", wl in ("gang", "mixed", "tot"))
    kv = KVConfig(gpu_kv_gb=0.6, cpu_kv_gb=0.8, **kvd)
    cfg = SimConfig(kv=kv, sched=SchedConfig(max_batch_tokens=1024, starve_s=5.0, **sd), check_invariants=True)
    cfg.hw.sched_overhead = 1e-3
    cfg.hw.per_req_overhead = 20e-6
    return cfg, wl


def v4_configs():
    """第四轮：缺失分类 × 各种 CPU 层组织 × 负载（含 agent）。"""
    kvs = [dict(tier="none"), dict(tier="exclusive", bg_writeback=True), dict(tier="writethrough"),
           dict(tier="auto", bg_writeback=True, evict="bottleneck")]
    for wl in ["multiturn", "shared", "gang", "mixed", "tot", "agent"]:
        for i, kvd in enumerate(kvs):
            yield ("v4", wl, kvd, i % 2 == 0)


def build_v4(c):
    _, wl, kvd, gang = c
    kv = KVConfig(gpu_kv_gb=1.0, cpu_kv_gb=1.5, miss_trace=True, **kvd)
    return SimConfig(kv=kv, sched=SchedConfig(max_batch_tokens=1024, gang=gang and wl != "agent"),
                     check_invariants=True), wl


def check_miss(m):
    parts = ["blk_hit_frac", "miss_compulsory", "miss_concurrent", "miss_capacity", "miss_policy"]
    assert abs(sum(m[k] for k in parts) - 1) < 1e-9, {k: m[k] for k in parts}
    assert all(m[k] >= -1e-12 for k in parts), {k: m[k] for k in parts}
    assert m["miss_policy_lo"] <= m["miss_policy"] + 1e-12
    assert m["opt_hit_frac_lo"] <= m["opt_hit_frac"] + 1e-12 <= m["inf_hit_frac"] + 2e-12
    assert abs(m["blk_hit_frac"] - m["hit_rate"]) < 0.05, (m["blk_hit_frac"], m["hit_rate"])


def run_one(c):
    if c[0] == "v4":
        cfg, wl = build_v4(c)
    elif c[0] == "v3":
        cfg, wl = build_v3(c)
    elif c[0] == "v2":
        cfg, wl = build_v2(c)
    else:
        wl, tier, ev, pf, hint, gang = c
        cfg = SimConfig(kv=KVConfig(gpu_kv_gb=0.6, cpu_kv_gb=2.0, tier=tier, evict=ev, prefetch=pf,
                                    future_hint=hint, prefetch_evict_clean=pf and hint),
                        sched=SchedConfig(gang=gang, max_batch_tokens=1024), check_invariants=True)
    try:
        sim = Simulator(cfg, small(wl, cfg.kv.block_size))
        m = sim.run()
        assert m["timeout"] == 0, "timeout"
        if wl in ("shared", "gang"):
            expect = len(small(wl, 16).initial())
            assert m["reqs_done"] == expect, (m["reqs_done"], expect)
        if wl == "tot":
            assert m["dags_done"] == 12, m["dags_done"]
        if cfg.kv.miss_trace:
            check_miss(m)
        return None
    except Exception:
        return c, traceback.format_exc()[-800:]


def main():
    t0 = time.time()
    only = sys.argv[2] if len(sys.argv) > 2 else "all"     # all | v1 | v2
    cs = ((list(configs()) if only in ("all", "v1") else []) + (list(v2_configs()) if only in ("all", "v2") else [])
          + (list(v3_configs()) if only in ("all", "v3") else []) + (list(v4_configs()) if only in ("all", "v4") else []))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        res = p.map(run_one, cs)
    fails = [r for r in res if r]
    for c, tb in fails[:3]:
        print("FAIL", c)
        print(tb)
    print(f"{len(cs)} 组配置, {len(fails)} 失败, 用时 {time.time() - t0:.0f}s")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
