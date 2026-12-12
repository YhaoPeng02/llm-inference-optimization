# CPU/OS → GPU: transferring systems optimizations to LLM serving

An empirical study of which classic CPU and operating-system optimization ideas carry over to online LLM inference, and which do not.
Every idea is turned into a falsifiable experiment on a real serving stack:

**Qwen3-14B · vLLM 0.34.0 · 1× NVIDIA A800-SXM4-80GB · SLO: P99 TTFT ≤ 2 s, P99 TPOT ≤ 50 ms**

The metric is λ\*, the highest request rate that still meets the SLO, measured on five synthetic workloads and on real ShareGPT chat.
Negative results are reported with their mechanism, alongside the positive ones.

➡ **[Results summary (English)](docs/RESULTS_SUMMARY.md)**

## Headline results

| Result | Numbers |
|---|---|
| Tuned baseline (FP8 weight-only + FlashInfer + 2048-token step budget) vs default vLLM | λ\* **+31% to +50%** on 4 of 5 workloads; GSM8K 87.4 → 88.2 |
| *Speculation throttling* (branch-predictor analogy): EAGLE-3 draft length 3/1/1 by batch size | Median TPOT **−35%** at low load and **−25%** at mid load; avoids the **−20%** capacity loss of fixed-depth speculation |
| *Async submission* (`io_uring` analogy): CPU scheduling overlapped with the GPU step | Disabling it costs **+10% to +21%** median TPOT |
| Dynamic prompt header (filesystem-dedup boundary-shift analogy) | Header first: prefix hits **87% → 0%**, TTFT p99 **8×** worse. Header last: hits fully restored, no code change |
| Scheduling heuristics (EDF/slack, SJF/LPT, affinity, uniform splitting) | No gain at the SLO boundary (wait queue ≈ 2 deep); splitting prefills breaks implicit prefix dedup (86% → 51%) |
| Kernel-level ideas (L2 runahead prefetch, superblock fusion, VMM ring mirroring, BDI KV compression) | KV is 28% losslessly compressible, but the integer unpack erases the gain on `sm_80`. Prefetch is 2–27% slower; fusion's ceiling is 0.7% |
| Decode-step profile (Nsight Systems) | 71.5% weight GEMMs, 17% attention, GPU 98.7% busy |

## Repository layout

```
kvsim/          Discrete-event simulator of KV management + batching (pure Python stdlib)
bench/          Serving load generator and SLO / λ* search (bench.serving), workloads (bench.load,
                bench.chatload for ShareGPT), hardware microbenchmarks (PCIe, roofline, real-model check)
vllm_patches/   vLLM scheduler plugins loaded via --scheduler-cls: slack (EDF) prefill budget,
                SJF/LPT admission order, cache-affinity window
kernels/        Triton / FlashInfer microbenchmarks and offline analyses (cascade, L2 order, BDI, PAX,
                paging tax, runahead, launch floor, KV compressibility, position-independent reuse,
                Quest-style sparse recall) and the nsys kernel-category summarizer
experiments/    Simulator experiment matrices (rounds 1–3, slack budget)
configs/vllm/   One file of vLLM CLI arguments per configuration (B0, B1, EAGLE-3 variants, ...)
scripts/        Entry points: vllm.sh (serve / λ* search / sweeps / accuracy / nsys profile),
                kernels.sh, primitives.sh (U series), start.sh (simulator rounds)
tests/          Unit tests (simulator invariants, plugins against a fake vLLM, analysis code)
docs/           Plans and results per round (Chinese), plus RESULTS_SUMMARY.md (English)
measurements/   Measured results from the A800 runs (summaries, per-probe JSONL, CSV, lm-eval, nsys stats)
```

## Reproducing

### Simulator (no GPU, Python ≥ 3.10, stdlib only)

```bash
python -m tests.test_sim 8                                          # simulator invariants, all policy combos (8 processes)
python -m unittest discover -s tests -t .                          # unit tests (torch-dependent ones skip without torch)
python -m experiments.run_experiments --seeds 0                     # round-1 matrix, uncalibrated
python -m experiments.run_v2 --smoke --calib measurements/sim_round1/results
```

### Serving experiments (1× A800/A100-class GPU, CUDA 13 driver)

Defaults are in [`rig.env`](rig.env) (venv `/root/venvs/vllm`, port 8000, vLLM 0.34.0). Set `MODEL_PATH` to a local Qwen3-14B checkpoint.

```bash
bash scripts/vllm.sh setup                 # venv + vLLM 0.34.0, records versions
bash scripts/vllm.sh data                  # ShareGPT + EAGLE-3 draft head (HF_ENDPOINT configurable)
bash scripts/vllm.sh run B0                # λ* search, default vLLM
bash scripts/vllm.sh run B1                # tuned baseline
bash scripts/vllm.sh compare B1            # fixed-rate grid, 5 workloads
WORKLOADS=sharegpt BENCH_MODE=sweep BENCH_ARGS="--mults 0.25 0.5 0.75 1 1.25" bash scripts/vllm.sh run B1_EAGLE3_DYN1
bash scripts/vllm.sh acc B1                # GSM8K accuracy via lm-eval
bash scripts/vllm.sh profile B1 multiturn 0.97   # nsys steady-state kernel breakdown
bash scripts/primitives.sh all             # U series: microbenchmarks, KV compression, header experiment
```

Each command writes to `results/` (git-ignored) and prints the path of a `.tar.gz` bundle.
Expect about ±10% run-to-run noise on λ\*; compare configurations at equal load with `compare` / `sweep`.

## Measurements

| Folder | Content | Write-up |
|---|---|---|
| `measurements/sim_round1..3`, `sim_local` | Hardware calibration (PCIe, roofline, real model) and simulator rounds | `docs/results_a800.md`, `results_v2.md`, `results_v3.md`, `results_v4_D0.md` |
| `measurements/vllm` | vLLM λ\* searches, fixed-rate sweeps, accuracy, plugin batches (`v3_batch*`, `v4_batch1`), ShareGPT chat (`chat/`) | `docs/plan_vllm.md` |
| `measurements/u_series` | U-series microbenchmarks, KV compressibility, header experiment | `docs/results_u_primitives.md` |
| `measurements/k0_profile` | nsys kernel statistics for B1 (`kernel_summary_v2.md` has the corrected categories) | `docs/results_u_primitives.md` §K0 |

Per-request raw logs (`raw_*.jsonl`, ~66 MB), server logs, lm-eval per-question samples and the nsys trace are not in the repo, to keep it small.

## Limitations

- One GPU model, one model size, one vLLM version. The A800 has 80 GB of memory, so **KV capacity was never the bottleneck**. Capacity-oriented techniques (cost-aware eviction, CPU offload, gang scheduling) are therefore evaluated in the simulator only.
- Synthetic workloads use random token IDs. Speculative decoding and attention-sparsity results use real text (ShareGPT) instead.
- Most docs are written in Chinese; the English summary covers all results.

## Acknowledgements and third-party data

Built on [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [Triton](https://github.com/triton-lang/triton) and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).
Model weights (Qwen3-14B), the EAGLE-3 draft head and the ShareGPT dataset are downloaded at run time and are not redistributed here; they are subject to their own licenses.

## License

[MIT](LICENSE)
