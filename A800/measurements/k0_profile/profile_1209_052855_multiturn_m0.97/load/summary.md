# load: λ* (SLO: P99 TTFT ≤ 2.0s, P99 TPOT ≤ 50ms)

duration 110.0s, warmup 10.0s, seed 0

| workload | λ* req/s | mult | out tok/s | TTFT p50/p99 (s) | TPOT p50/p99 (ms) | preempt | prefix hit | spec accept len | probes |
|---|---|---|---|---|---|---|---|---|---|
| multiturn | 4.07 | 0.97 | 918 | 0.14 / 0.64 | 21.3 / 34.1 | 0 | 70% | - | 1 |
