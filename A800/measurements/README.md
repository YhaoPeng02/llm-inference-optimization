# Measurements (A800-SXM4-80GB, Nov–Dec 2026)

Curated outputs copied from the GPU server. Large files are excluded: per-request `raw_*.jsonl`, server logs, lm-eval per-question samples, and the nsys trace.

| Folder | Produced by | Key files |
|---|---|---|
| `sim_round1/results` | `scripts/start.sh` (E0 hardware calibration + simulator E1–E6) | `pcie.json`, `compute.json`, `real.json`, `sim/summary.md` |
| `sim_round2/results` | `scripts/start.sh sim2` (F0–F7) | `sim_v2/summary_v2.md`, `sim_v2/capacity.json` |
| `sim_round3/results` | `scripts/start.sh sim3` (A×B rounds) | `sim_v3/*.md` |
| `sim_local` | local simulator runs (D0 miss classification, slack budget) | `sim_v4/summary_v4.md`, `sim_v6/` |
| `vllm/<CONFIG>` | `scripts/vllm.sh run|compare|recheck|acc <CONFIG>` | `bench_*/summary.md`, `*/probes.jsonl`, `acc_*/…/results_*.json` |
| `vllm/chat` | ShareGPT chat + speculative decoding (B0FI, B1, B1_EAGLE3, B1_NGRAM) | `summary.md` per sweep |
| `vllm/v3_batch*`, `vllm/v4_batch1` | scheduler-plugin and speculation batches (`scripts/queue_v3*.sh`, `queue_v4.sh`) | per-config `summary.md`, `inspect/summary.txt` |
| `u_series/results/primitives` | `scripts/primitives.sh all` | `premise.md`, `bdi.md`, `pax.md`, `pagetax.md`, `runahead.md`, `launchfloor.md`, `kvcomp.md`, `pic.md`, `u4a.md` |
| `k0_profile/profile_*` | `scripts/vllm.sh profile B1 multiturn 0.97` | `kernel_summary_v2.md` (corrected categories), `stats_*.csv` |

`probes.jsonl`: one line per load probe (offered rate, TTFT/TPOT percentiles, SLO pass, and server-side counter deltas including the prefix-cache hit rate).
