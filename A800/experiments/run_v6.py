"""第六轮 A：SLO 余量驱动的 prefill 预算（类比 EDF / slack stealing）——在 kvsim 里先估收益。

与 vLLM 基准用同一判据：P99 TTFT ≤ 2 s 且 P99 TPOT ≤ 50 ms（不是前几轮的"90% 请求达标"）。
硬件按 A800 实测校准；为贴近 vLLM（CUDA Graph + 低调度开销），overlap=True、graph_bucket=8、
step_overhead=5 ms；KV 30 万 token（与 vLLM B1 相近，不触发抢占）。校准检查：shared 低负载
TBT p50 20.5 ms（vLLM B0FI ≈ 20 ms），1.53 req/s 时 TPOT p99 48 ms（vLLM B0FI 49 ms）。

策略：fixed512 / fixed2048 / fixed8192 / slo（第三轮：步时间 ≤ 0.8×SLO）/
      slack（只用已攒余量，可实现）/ slack_oracle（已知剩余输出长度，上界）。

  python -m experiments.run_v6 --calib measurements/sim_round1/results [--seeds 0 1 2] [--jobs 8]
输出 results/sim_v6/summary.md、lambda.csv。
"""
import argparse
import csv
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import replace
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import run_v2  # noqa: E402
from kvsim.config import HW_PRESETS  # noqa: E402
from kvsim.costmodel import load_calibration  # noqa: E402
from kvsim.sim import Simulator  # noqa: E402

SLO_TTFT, SLO_TPOT = 2.0, 0.05
BASE = {'kv.gpu_kv_tokens': 300_000, 'sched.overlap': True, 'sched.graph_bucket': 8, 'hw.step_overhead': 0.005}
POLICIES = {
    'fixed512': {'sched.max_batch_tokens': 512},
    'fixed2048': {'sched.max_batch_tokens': 2048},
    'fixed8192': {'sched.max_batch_tokens': 8192},
    'slo': {'sched.budget': 'slo', 'sched.slo_frac': 0.8, 'sched.max_batch_tokens': 8192},
    'slack': {'sched.budget': 'slack', 'sched.slo_frac': 0.8, 'sched.max_batch_tokens': 8192},
    'slack_oracle': {'sched.budget': 'slack', 'sched.slack_oracle': True, 'sched.slo_frac': 0.8,
                     'sched.max_batch_tokens': 8192},
}
WORKLOADS = ['shared', 'mixed', 'multiturn']


def simulate(params, seed, ctx, mult):
    cfg, wl_kw, x, _ = run_v2.build(params, ctx)
    cfg.slo_ttft, cfg.slo_tpot = SLO_TTFT, SLO_TPOT
    wl = run_v2.make_workload(x['workload'], cfg.kv.block_size, seed, mult, ctx['size'], wl_kw)
    m = Simulator(cfg, wl).run()
    m['rate_mult'] = mult
    return m


def passes(m):
    return (not m['timeout'] and m['ttft_p99'] is not None and m['ttft_p99'] <= SLO_TTFT
            and m['tpot_p99'] <= SLO_TPOT)


def search(job):
    wl, pol, seed, ctx = job
    p = dict(BASE, **POLICIES[pol], **{'x.workload': wl})
    cache = {}

    def ev(mult):
        if mult not in cache:
            cache[mult] = simulate(p, seed, ctx, mult)
        return passes(cache[mult]), cache[mult]

    lo = hi = None
    m = 1.0
    for _ in range(12):                      # 翻倍/减半找到边界
        ok, _ = ev(m)
        if ok:
            lo = m if lo is None or m > lo else lo
            if hi is not None:
                break
            m *= 2
        else:
            hi = m if hi is None or m < hi else hi
            if lo is not None:
                break
            m /= 2
    if lo is None:
        return wl, pol, seed, None
    if hi is not None:
        for _ in range(ctx['bisect']):
            mid = math.sqrt(lo * hi)
            if ev(mid)[0]:
                lo = mid
            else:
                hi = mid
    best = cache[lo]
    return wl, pol, seed, dict(mult=lo, rps=best['offered_rps'], ttft_p99=best['ttft_p99'],
                               tpot_p99=best['tpot_p99'], tbt_p50=best['tbt_p50'], ttft_mean=best['ttft_mean'],
                               preempted=best.get('preempted_reqs', 0), evals=len(cache))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calib', default='measurements/sim_round1/results')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--size', type=float, default=1.0)
    ap.add_argument('--bisect', type=int, default=6)
    ap.add_argument('--workloads', nargs='+', default=WORKLOADS)
    ap.add_argument('--policies', nargs='+', default=list(POLICIES))
    ap.add_argument('--out', default='results/sim_v6')
    a = ap.parse_args()
    hws = {k: replace(v) for k, v in HW_PRESETS.items()}
    load_calibration(hws['a800'], a.calib)
    ctx = dict(hws=hws, hw='a800', model='qwen3-14b', capacity={}, size=a.size, bisect=a.bisect,
               smoke=False, max_wall=300.0)
    jobs = [(w, p, s, ctx) for w in a.workloads for p in a.policies for s in a.seeds]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    res = defaultdict(list)
    with Pool(a.jobs) as pool, open(os.path.join(a.out, 'lambda.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['workload', 'policy', 'seed', 'mult', 'rps', 'ttft_p99', 'tpot_p99', 'tbt_p50', 'ttft_mean', 'evals'])
        for i, (wl, pol, seed, r) in enumerate(pool.imap_unordered(search, jobs), 1):
            res[(wl, pol)].append(r)
            if r:
                w.writerow([wl, pol, seed, f"{r['mult']:.4f}", f"{r['rps']:.3f}", f"{r['ttft_p99']:.3f}",
                            f"{r['tpot_p99'] * 1e3:.1f}", f"{r['tbt_p50'] * 1e3:.1f}", f"{r['ttft_mean']:.3f}", r['evals']])
            print(f'[{i}/{len(jobs)} {time.time() - t0:.0f}s] {wl} {pol} seed={seed}: '
                  + (f"λ*={r['rps']:.2f} req/s (TTFT p99 {r['ttft_p99']:.2f}s, TPOT p99 {r['tpot_p99'] * 1e3:.0f}ms)"
                     if r else 'no passing load'), flush=True)
    lines = ['# 第六轮 A：余量驱动的 prefill 预算（kvsim，A800 校准）', '',
             f'判据：P99 TTFT ≤ {SLO_TTFT}s 且 P99 TPOT ≤ {SLO_TPOT * 1e3:g}ms；seeds {a.seeds}；'
             f'λ\\* 为各 seed 平均（括号内为相对 fixed2048）', '',
             '| 负载 | ' + ' | '.join(a.policies) + ' |', '|---' * (len(a.policies) + 1) + '|']
    for wl in a.workloads:
        means = {}
        for pol in a.policies:
            vals = [r['rps'] for r in res[(wl, pol)] if r]
            means[pol] = statistics.mean(vals) if len(vals) == len(a.seeds) else None
        base = means.get('fixed2048')
        cells = []
        for pol in a.policies:
            v = means[pol]
            if v is None:
                cells.append('-')
            elif base and pol != 'fixed2048':
                cells.append(f'{v:.2f} ({100 * (v / base - 1):+.0f}%)')
            else:
                cells.append(f'{v:.2f}')
        lines.append(f'| {wl} | ' + ' | '.join(cells) + ' |')
    lines += ['', '在各自 λ\\* 处的 TTFT p99 / TPOT p99（seed 平均）：', '',
              '| 负载 | ' + ' | '.join(a.policies) + ' |', '|---' * (len(a.policies) + 1) + '|']
    for wl in a.workloads:
        cells = []
        for pol in a.policies:
            rs = [r for r in res[(wl, pol)] if r]
            cells.append(f"{statistics.mean(r['ttft_p99'] for r in rs):.2f}s / "
                         f"{statistics.mean(r['tpot_p99'] for r in rs) * 1e3:.0f}ms" if rs else '-')
        lines.append(f'| {wl} | ' + ' | '.join(cells) + ' |')
    open(os.path.join(a.out, 'summary.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
