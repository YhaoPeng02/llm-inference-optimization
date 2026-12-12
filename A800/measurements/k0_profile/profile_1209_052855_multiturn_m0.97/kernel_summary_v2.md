# K0 kernel summary

capture window 20 s; GPU busy 98.7% of the window (idle / gaps between kernels ≈ 1.3%)

| category | GPU time share | ms per s of wall time |
|---|---|---|
| gemm/marlin | 71.5% | 705.7 |
| attention/decode | 17.0% | 167.7 |
| norm/rope/act | 4.3% | 42.7 |
| gemm/other | 4.3% | 42.2 |
| attention/prefill | 1.8% | 18.3 |
| kv-cache write | 0.6% | 6.3 |
| other | 0.2% | 2.4 |
| sampling/logits | 0.2% | 1.8 |

**decode attention share = 17.0%** → K2/K3 worthwhile, moderate ceiling

## Top 15 kernels

| GPU time share | instances | category | kernel |
|---|---|---|---|
| 28.7% | 13600 | gemm/marlin | `void marlin::Marlin<(long)1125899906909960, (long)2814749767172868, (long)1125899906909960, (long)112589990690` |
| 20.6% | 52301 | gemm/marlin | `void marlin::Marlin<(long)1125899906909960, (long)2814749767172868, (long)1125899906909960, (long)112589990690` |
| 16.1% | 35511 | attention/decode | `void flashinfer::BatchPrefillWithPagedKVCacheKernel<(bool)1, flashinfer::KernelTraits<(flashinfer::MaskMode)0,` |
| 12.0% | 52300 | gemm/marlin | `void marlin::Marlin<(long)1125899906909960, (long)2814749767172868, (long)1125899906909960, (long)112589990690` |
| 8.8% | 30080 | gemm/marlin | `void marlin::Marlin<(long)1125899906909960, (long)2814749767172868, (long)1125899906909960, (long)112589990690` |
| 4.3% | 887 | gemm/other | `ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stages_64x3_tn` |
| 1.8% | 3120 | attention/prefill | `void flashinfer::BatchPrefillWithPagedKVCacheKernel<(bool)1, flashinfer::KernelTraits<(flashinfer::MaskMode)1,` |
| 1.0% | 35510 | norm/rope/act | `triton_poi_fused_marlin_gemm_mul_silu_slice_1` |
| 0.9% | 34623 | norm/rope/act | `triton_red_fused_fused_add_rms_norm_marlin_gemm_2` |
| 0.9% | 27800 | attention/decode | `void flashinfer::PersistentVariableLengthMergeStatesKernel<(unsigned int)8, (unsigned int)16, (unsigned int)8,` |
| 0.8% | 35510 | norm/rope/act | `triton_red_fused_fused_add_rms_norm_marlin_gemm_0` |
| 0.8% | 34623 | norm/rope/act | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_3` |
| 0.6% | 35511 | kv-cache write | `void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, (vllm::Fp8KVCacheDataType)0>(const T1 ` |
| 0.6% | 34623 | norm/rope/act | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4` |
| 0.6% | 1360 | gemm/marlin | `void marlin::Marlin<(long)1125899906909960, (long)2814749767172868, (long)1125899906909960, (long)112589990690` |

## K5b: allocation / graph APIs inside the window

| API | calls | total ms | share of window |
|---|---|---|---|

K5b gate (≥ 1% of window): fail → close K5b (0.00%)
