# Results summary: CPU/OS optimization techniques transferred to LLM serving on 1× A800

**Setup.** Qwen3-14B served by vLLM 0.34.0 on one NVIDIA A800-SXM4-80GB (Ampere `sm_80`), torch 2.14 / CUDA 13.0, FlashInfer 0.7.3.
**Objective.** Maximize the request rate λ\* (req/s) that still meets the online SLO **P99 TTFT ≤ 2 s and P99 TPOT ≤ 50 ms**.
**Workloads.** Five synthetic workloads (`multiturn`, `shared_prefix`, `parallel_sampling` n = 8, `agent` ~30k context, `mixed`), plus real ShareGPT chat with the model's own replies fed back as history.
**Method.** Open-loop arrivals with closed-loop session follow-ups, automatic λ\* search, fixed-rate grids for same-load comparisons, and an empty prefix cache before every probe.
**Noise.** λ\* varies by about ±10% and P99 by up to ±12 ms between seeds. Configurations are ranked by median TPOT at equal load, with P99 and λ\* as secondary checks.

Detailed write-ups (in Chinese) are in [`docs/`](.); raw measurements are in [`../measurements/`](../measurements).

---

## 1. Configuration baseline: B0 (default vLLM) → B1

B1 = FP8 weight-only quantization (Marlin W8A16) + FlashInfer attention + `--max-num-batched-tokens 2048`, with the KV cache in bf16.

| Workload | B0 λ\* | B1 λ\* | Change |
|---|---|---|---|
| multiturn | 3.66 | 4.81 | **+31%** |
| agent | 0.43 | 0.57 | **+33%** |
| mixed | 1.42 | 2.09 | **+47%** |
| parallel_sampling | 0.38 | 0.57 | **+50%** |
| shared_prefix | 1.57 | 1.58 | 0 (limited by prefill/decode interference) |

- **Accuracy:** GSM8K 5-shot strict-match was 87.4 for B0 and 88.2 for B1, so there was no regression.
  The flexible-extract metric did drop for some configurations. The per-question samples show this is an artefact: the model keeps generating after `#### N`, and flexible-extract picks up a number from that continuation.
- **Attribution by ablation:**
  - The gain usually credited to the FP8 KV cache came entirely from the FlashInfer backend (B0FI ≈ KV8). FP8 KV is net-neutral or negative on Ampere, so it was dropped.
  - FP8 weights cut median TPOT by about 35% at low and mid load.
  - The 2048-token step budget cut mixed TTFT p99 from 2.61 s to 1.57 s.

## 2. CPU/OS → GPU technique transfer (main contribution)

Each row is a CPU or OS mechanism mapped to a concrete mechanism in a vLLM serving engine. Each was measured end-to-end on the A800 against B1, with an on/off ablation where a plugin was involved.

### What worked

| CPU / OS archetype | GPU / serving mapping | Measured effect |
|---|---|---|
| Branch-predictor speculation throttling: lower depth under contention, but never zero | EAGLE-3 speculative decoding with a batch-size-dependent draft length of **3 / 1 / 1** | Median TPOT fell **35%** at low load (14.1 → 9.1 ms) and **25%** at mid load (22–24 → 17 ms, reproduced on 2 seeds), with median end-to-end latency 10.8 → 5.9 s. Fixed-depth EAGLE-3 lost **20%** capacity (λ\* 2.62 → 2.09); the throttled table keeps λ\* at baseline parity. Turning speculation fully off at large batch (draft 0) only matched baseline; 1 draft token did better |
| `io_uring`-style asynchronous submission and completion | Asynchronous scheduling: the CPU schedules step *t+1* while the GPU runs step *t* | Ablation: disabling it raises median TPOT **10–21%**. It is on by default in vLLM 0.34; this experiment quantified its value |
| Filesystem dedup boundary shift (motivation for content-defined chunking) | Dynamic per-request header (timestamp, request ID) vs the prefix cache | A 7–40-token header at the **start** of the prompt drops prefix-cache hits from **87% → 0%**, raises uncached prefill 2.5–4.4×, and raises agent TTFT p99 **1.45 → 11.66 s**. The same header at the **end** restores hit rates to within 1.1 pp of baseline, with no code change |
| Position-independent reuse (store keys before RoPE, re-rotate on load) | Reuse a chunk's KV computed under a different header, re-rotated by the position delta | KL divergence on the tail tokens was 1e-4 to 1e-3, the same as the noise floor of exact recomputation. Without the re-rotation, KL was 0.03–0.07 |
| Cache-line compression (Base-Delta-Immediate) | Shared-exponent encoding of real KV tensors | Real K and V are **28% losslessly compressible** (ratio 0.72–0.73, uniform across all 40 layers). The decode kernel did not get faster, though; see below |

### What did not work (and why)

| CPU / OS archetype | Mapping | Result | Mechanism |
|---|---|---|---|
| EDF / slack stealing | vLLM scheduler plugin that sizes each step's prefill budget from the running decodes' TPOT slack | No λ\* gain; multiturn TTFT p99 rose from 0.51 to 2.79 s | P99 TPOT is set by short requests that never build up slack. A simulator had predicted +116%; the real gain was about 0 |
| Shrinking the step budget (`MBT256`) | Static 256-token step budget | TPOT p99 fell (shared_prefix 38 → 28 ms), but TTFT p99 doubled on other workloads | Only moves the bottleneck from TPOT to TTFT |
| SJF / LPT with aging | Admission-order plugin | Within noise | The wait queue at the SLO boundary is about 2 deep, so there is nothing to reorder |
| Cache-affinity scheduling | vLLM's built-in cache-aware admission | Within noise | Hit rate already near its upper bound; queue nearly empty |
| Work-stealing-style uniform micro-tasks | Per-request prefill cap per step | **Harmful:** parallel_sampling TTFT p99 reached 64 s | Prefix hit rate fell 86% → 51%: splitting prefills breaks vLLM's implicit "first request finishes the shared prefix, the rest hit the cache" deduplication |
| Huge pages | KV block size 32 / 64 | No effect | — |
| Tree / multi-path speculation | Suffix-tree decoding, n-gram drafts | Worse than EAGLE-3. n-gram acceptance was about 10% on chat (λ\* 1.33 vs 2.62) | Verification cost exceeds the savings at large batch |
| Runahead execution (prefetch during a stall) | L2 prefetch of the next layer's KV during the FFN | **2–27% slower**, with a constant ~57 µs overhead | Working-set KV (256 MB–1 GB per layer) is far larger than the 40 MB L2; even KV that fits gains nothing |
| Trace scheduling / superblock fusion | Fuse small decode kernels | Upper bound **0.7%** of step time | CUDA Graphs already cut each extra in-graph kernel to about 1.1 µs |
| MMU double-mapped ring buffers | CUDA VMM aliasing for sliding-window KV | Closed | Qwen3-14B has no sliding window; the paged-attention "paging tax" is within noise |
| BDI decode path | Integer-only unpack of 12-bit BDI and FP8 inside the decode kernel | 0.97× and 0.99× of bf16 speed | Bytes read fell, but on `sm_80` decode instruction cost absorbs the saving. This explains why the FP8 KV cache never paid off |

## 3. Where the decode step actually spends time (Nsight Systems, B1, multiturn at the SLO boundary)

| Component | Share of GPU time | ms per step (22.3 ms total) |
|---|---|---|
| Weight GEMMs (Marlin W8A16) | **71.5%** | 15.9: about 9.2 for decode-sized batches (~1.4 TB/s, 70% of HBM peak) and about 6.4 for steps carrying prefill chunks |
| Decode attention | **17.0%** | 3.8 |
| Fused norm/RoPE/activation | 4.3% | 0.96 |
| bf16 lm_head (unquantized) | 4.3% | 0.95 |
| Prefill attention | 1.8% | 0.40 |

The GPU is busy 98.7% of the time, and there are no allocations or CUDA Graph re-captures in steady state. Host overhead is therefore not a bottleneck.

## 4. Hardware microbenchmarks and simulator

- **PCIe:** KV stored per layer moves at only **2.1 GB/s** per block (96 strided 32 KB segments). A GPU-side gather into a staging buffer followed by one DMA reaches **24–25 GB/s**, about 12× faster. Pinned memory is 3× faster than pageable.
- **Roofline:** weight reads reach 1.49 TB/s (73% of peak); GEMMs reach 278 TFLOPS (89%). The ridge point is at about 128–256 tokens per step.
- **`kvsim`:** a discrete-event simulator of KV management and batching (GreedyDual-Size eviction, prefetch, write-through/write-back, gang scheduling), calibrated with these measurements.
  - It reproduced vLLM's λ\* at the default step budget (shared 1.59 vs 1.57–1.68 measured; multiturn 4.31 vs 4.18).
  - It overestimated prefill/decode-interference effects twice: MBT512 predicted +52%, measured 0; slack budgeting predicted +116%, measured 0. That is why every simulated win was verified on real hardware.

## 5. Conclusions

1. On a single GPU whose KV capacity is never under pressure (a ~370k-token KV pool; zero preemptions in the measured runs), only two kinds of transfer improve serving:
   - techniques that **reduce the bytes read per step** (FP8 weights, the attention backend);
   - techniques that **throttle speculation by contention** (the 3/1/1 draft table).

   On top of these, the CPU–GPU overlap that vLLM already provides is worth 10–21%.
2. **Scheduling-order heuristics** (EDF/slack, SJF/LPT, affinity, uniform splitting) have nothing to act on at the SLO boundary, and splitting can break implicit prefix deduplication.
3. **Capacity-oriented techniques** (cost-aware eviction, CPU offload, gang scheduling) never trigger at 80 GB. Testing them requires a memory-constrained setup; that is the next stage of this project on a smaller-memory GPU.
4. The largest remaining lever is **weight bytes** (70% of the step). The next candidates are W4A16 weights and FP8 lm_head, not attention-side tricks.
