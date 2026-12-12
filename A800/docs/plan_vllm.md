# 新方向：在 A800 上优化 vLLM 运行 Qwen3-14B 的在线服务性能（2026-11-26）

## 方向调整

此前的目标是自研推理引擎（第五轮，R0 未验收）。现改为：**以 vLLM 为引擎，在现有云服务器上优化 Qwen3-14B 的在线服务性能**。
自研引擎代码已归档到 `archive/engine_v5/`（单测仍可在该目录内运行，`bash scripts/start.sh engine-test` 已改为在其中执行）。
`kvsim/`、`bench/`、`bench/traces/` 和前四轮结论继续使用：模拟器用来判断哪些改动值得做，traces 用作负载。

| 项 | 取值 |
|---|---|
| 硬件 | 1× A800-SXM4-80GB，PCIe Gen4 x16，容器 30 核 |
| 模型 | Qwen3-14B（bf16，数据盘 `data/models/Qwen3-14B`） |
| 目标 | 在线服务：**满足 SLO 的前提下最大化请求率**（goodput / λ\*） |
| 路线 | 先调配置（不改源码），再把前几轮收益最大的策略以插件或补丁移植进 vLLM，并做开/关 A/B 对比 |

## 指标与 SLO

- 主指标 **λ\***：P99 TTFT 和 P99 TPOT 同时达标时的最大到达率（req/s），用请求率扫描 + 二分搜索得到。
- 辅助指标：同一请求率下的 TTFT/TPOT/E2E 的 P50/P99、输出 tokens/s、前缀缓存命中率、抢占次数。
- 暂定 SLO（**待确认**）：P99 TTFT ≤ 2 s，P99 TPOT ≤ 50 ms。
- 负载：`bench/traces/` 中的 mixed、multiturn、shared_prefix、agent、parallel_sampling；回放器 `bench/replay.py`（OpenAI `/v1/completions` 流式接口，可直接对接 `vllm serve`）。
- 每个配置至少跑 3 次；改一个变量一次。

## 阶段

## 运行方式（V0/V1 已实现，未在服务器上跑过）

| 文件 | 作用 |
|---|---|
| `scripts/vllm.sh` | `setup`（独立 venv + 版本记录）、`smoke`、`serve/bench/stop CONFIG`、`run CONFIG` |
| `configs/vllm/B0.args` | 每个配置一个 `.args`，写 `vllm serve` 参数；V2 新增配置就加文件 |
| `bench/load.py` | 由 kvsim 生成 5 种负载；`mult` 倍的默认到达率，会话后续轮次带思考时间 |
| `bench/serving.py` | 探测（开环到达 + 会话内闭环）、SLO 判定、λ\* 搜索（翻倍/减半 + 几何二分）、汇总 |
| `tests/test_serving.py` | 用假服务器验证客户端、计分与搜索（无 GPU） |

```bash
cd /root/kvlab
bash scripts/vllm.sh setup                              # 可选 VLLM_VERSION=x.y.z
bash scripts/vllm.sh smoke                              # 约 3 分钟：起服务 + 一条请求 + 30 s 短探测
nohup bash scripts/vllm.sh run B0 > vllm_B0.out 2>&1 &  # V1 基线：5 种负载各做 λ* 搜索
tail -f vllm_B0.out
```

结果：`results/vllm/B0/bench_*/summary.md`（λ\*、TTFT/TPOT 分位、抢占、前缀命中率），每次探测的逐请求原始数据在 `<负载>/raw_m*.jsonl`，并打包为 `vllm_B0.tar.gz`。
时间预算：默认每次探测 240 s 发送 + 排空，每个负载最多 8 次探测，全部 5 个负载约 3–5 小时；先试可用 `WORKLOADS="mixed" BENCH_ARGS="--duration 120 --warmup 30" bash scripts/vllm.sh run B0`。

实现要点：
- 每次探测前等服务空闲并 `POST /reset_prefix_cache`（脚本以 `VLLM_SERVER_DEV_MODE=1` 启动），探测之间不共享缓存。
- 计分窗口为 `[warmup, duration]` 内发出的请求；`duration+drain` 时仍未完成的请求记为错误（过载即不达标）。
- n>1 请求按每个 choice 分别统计 TTFT/TPOT；用返回的 `usage.completion_tokens` 校验输出长度。
- 客户端发送滞后 p99 > 100 ms 时会警告（负载生成器跟不上，结果不可信）。
- 已知局限：前几轮的"输出"是合成 token，不是模型真实输出，因此多轮对话只有 prompt 部分能命中前缀缓存（与模拟器一致）。

### V0 环境

- 为 vLLM 建独立 venv，不污染现有 torch 2.12 + CUDA 13 环境；记录 vLLM / torch / CUDA / 驱动 / flash-attn 版本。
- 冒烟：`vllm serve` 启动 Qwen3-14B，一条请求能流式返回。

### V1 基线与测试框架

- B0：vLLM 默认配置（V1 引擎：prefix caching、chunked prefill、CUDA Graph 默认开启）。
- 补齐脚本：服务启停、请求率扫描、λ\* 搜索、从回放结果计算 TTFT/TPOT（注意 SSE chunk ≠ token，需按 token 数换算或开 `stream_options.include_usage`）、汇总表。
- 产出：B0 在 5 种负载上的 λ\* 与延迟分布。

### V1 结果：B0（vLLM 0.34.0 默认配置，2026-11-27）

SLO：P99 TTFT ≤ 2 s，P99 TPOT ≤ 50 ms；每次探测 240 s（前 60 s 不计）。

| 负载 | λ\* req/s | 倍率 | TTFT p50/p99 (s) | TPOT p50/p99 (ms) | 抢占 | 前缀命中 |
|---|---|---|---|---|---|---|
| multiturn | 3.66 | 0.648 | 0.16 / 0.35 | 38.4 / 47.6 | 0 | 73% |
| shared_prefix | 0.89 | 0.115 | 0.08 / 0.85 | 20.3 / 35.5 | 0 | 59% |
| parallel_sampling | 0.38 | 0.841 | 0.38 / 0.66 | 40.1 / 48.4 | 0 | 86% |
| agent | 0.43 | 0.386 | 0.36 / 1.18 | 24.5 / 41.0 | 0 | 87% |
| mixed | 1.42 | 0.0964 | 0.13 / 0.76 | 24.8 / 39.6 | 0 | 67% |

- **五个负载都卡在 P99 TPOT 上**，不是 TTFT，也不是 KV 容量（抢占全为 0）。所有请求的输出 chunk 数都等于 max_tokens，没有测量假象。
- shared_prefix 在 0.93 req/s 时 TPOT p99 = 54 ms 不达标，而 TTFT p99 只有 1.0 s，此时 A800 的 prefill/decode 负载都很低。TPOT p50 约 20 ms（≈ 每步读一遍权重），p99 却是 2–3 倍。
- 推断：chunked prefill 下长 prompt（scan 2k–6k、agent 最长 28k token）的大块 prefill 与 decode 同步执行，每步数百 ms，正在解码的请求全被卡住；输出短（30–200 token）的请求碰上一两次就超过 50 ms。对应 E0 的 roofline 拐点（128–256 token）。→ V2 首先扫 `--max-num-batched-tokens`。
- 噪声：每次探测只有几百个请求，P99 不稳（mixed：0.088 过、0.105 不过、0.096 又过）。10% 以内的差别不算结论。
- 过载时（mixed 1×）TTFT 达 150–250 s，排空期结束仍未完成的请求计为错误，符合预期。

### V2-1：MBT512（`--max-num-batched-tokens 512`，2026-11-27）

| 负载 | B0 λ\* | MBT512 λ\* | 变化 | MBT512 TPOT p50/p99 (ms) |
|---|---|---|---|---|
| multiturn | 3.66 | 3.64 | 持平 | 38.8 / 48.7 |
| shared_prefix | 0.89 | **1.58** | **+78%** | 22.8 / 39.5 |
| parallel_sampling | 0.38 | 0.34 | 噪声内 | 35.5 / 42.4 |
| agent | 0.43 | 0.42 | 持平 | 24.7 / 41.0 |
| mixed | 1.42 | 1.48 | 噪声内 | 25.2 / 47.0 |

**修正 V1 的诊断**：长 prefill 卡住解码只解释了 shared_prefix（输出短 30–200 token、scan prompt 长）。其他负载的瓶颈不同：

- **parallel_sampling、multiturn：解码本身受显存带宽限制。** 在最好的达标探测中，平均约 49 / 25 条序列同时解码，TPOT 的**中位数**已经 36–39 ms（不是尾部）。估算每步要读 28 GB 权重 + 约 16 GB KV（49 条 × 约 2k token × 160 KB/token），按 1.4 TB/s 约 31 ms，与实测一致。prefill 只占 GPU 约 1%（parallel_sampling）和 25%（multiturn）。
- **agent：** 平均只有约 1 条在解码，但 prompt 平均 15k token。尾部来自未命中部分的 prefill 与解码共享步。
- 所有负载的 prefill 都只用了 GPU 的 15–35%（按实测 0.145 ms/token 估算）：GPU 没跑满，是单步变长。
- 结论：减小 token 预算只对"短输出 + 长 prompt"有效；**要提高其他负载的 λ\*，需要减少每个解码步读的字节数** → 权重量化、FP8 KV。

### V2-2：W8（权重 FP8，Marlin W8A16）与 KV8（KV cache FP8，FlashInfer），2026-11-28

两者都能在 A800 上启动。W8 日志：Marlin 做 weight-only FP8（GPU 无 FP8 计算）；KV8 自动换成 FLASHINFER 后端，KV 容量 312k → 589k token。默认每步 token 预算是 8192（B0、W8、KV8 相同）。

| 负载 | B0 | MBT512 | W8 | KV8 |
|---|---|---|---|---|
| multiturn | 3.66 | 3.64 | 4.18 (+14%) | **4.70 (+28%)** |
| shared_prefix | 0.89 | 1.58 | 1.58 | 1.68 |
| parallel_sampling | 0.38 | 0.34 | 0.38 | 0.40 |
| agent | 0.43 | 0.42 | **0.57 (+33%)** | 0.54 (+26%) |
| mixed | 1.42 | 1.48 | 1.49 | **1.78 (+25%)** |

同一负载倍率下比较（TPOT p50/p99 ms，TTFT p99 s），比 λ\* 更稳：

| 负载 @ 倍率 | MBT512 | W8 | KV8 |
|---|---|---|---|
| multiturn @ 0.794 | 51/86, 0.70 | 36/65, 0.58 | 38/50, 0.35 |
| multiturn @ 0.973 | 73/138, 1.91 | 61/103, 0.80 | 45/56, 0.42 |
| parallel_sampling @ 0.841 | 45/54, 1.44 | 30/46, 0.88 | 36/42, 0.58 |
| agent @ 0.578 | 36/96, 2.27 | 29/76, 2.31 | 31/68, 1.31 |
| mixed @ 0.145 | 36/71, 2.04 | 23/61, 2.09 | 30/57, 1.22 |

- **W8：TPOT 中位数降约 35%**（权重读取减半，与带宽瓶颈的判断一致），但负载升高时尾部和 TTFT 涨得快：Marlin W8A16 的 prefill 比 bf16 慢（日志也提示 compute-heavy 时会变慢），prefill 步更长。
- **KV8：中位数降得少，但尾部和 TTFT 在高负载下稳得多**，多数负载 λ\* 最高。收益来自 KV 读取减半，可能也来自 FlashInfer 后端；抢占本来就是 0，所以不是容量的作用。
- 两者作用在不同地方 → 下一步组合 W8KV8，并试 W8KV8 + 2048 token 预算（压 W8 的 prefill 尾部）。
- **修正 V2-1**：shared_prefix 在 MBT512、W8、KV8 上都约 1.6，而 W8、KV8 的 token 预算仍是 8192。所以 MBT512 的 +78% 不能归功于小分块。B0 的搜索从 1× 一路减半，在 0.125 碰到一次 TPOT p99 = 54 ms 的失败后再没往上测，**B0 的 shared_prefix λ\* 很可能被低估**。需在 0.172 / 0.19 / 0.2 补测 B0（`recheck`）。
- 方法改进：各配置在相同倍率上比较 TPOT/TTFT 分位，比只比 λ\* 稳；λ\* 仅作汇总。parallel_sampling 每次探测只有约 100 组，λ\* 分辨率很粗。

**精度**：W8、KV8 采用前必须做精度检查。`bash scripts/vllm.sh acc CONFIG` 起服务跑 lm-eval GSM8K 5-shot（默认 500 题，贪心），B0 / W8 / KV8 / W8KV8 对比，掉点超过约 1 个百分点（500 题的标准误约 1.5 个百分点，需看重叠）就不采用。

### V2-3：待补实验（2026-11-28 复查日志后新增）

复查 `vllm_B0_bench.out`、`vllm_q.out` 后的结论：

- **KV8 在 multiturn 上的优势最稳**：同倍率 0.9726 下 TPOT p99 为 MBT512 138 / W8 103 / KV8 **56** ms，TTFT p99 1.91 / 0.80 / 0.42 s，差距远大于噪声。
- shared_prefix、parallel_sampling、mixed 上的差别多数在 ±1–3 ms 的边缘（如 KV8 mixed 0.1306 TPOT p99 = 50.0 ms，B0 mixed 0.1051 = 51.5 ms），不能当结论。
- B0 的 shared_prefix 探测路径：0.25 失败 → 0.125（0.93 req/s，54.3 ms）失败 → 0.0625、0.1146 通过后停止，**从未测过 0.17 / 0.19 / 0.2**，而 MBT512 / W8 / KV8 在 0.1719 都通过（42–44 ms），B0 的 0.89 很可能被一次噪声失败卡低。
- **KV8 与后端混在一起**：KV8 日志为 `Using FLASHINFER attention backend`，B0 / W8 为 FLASH_ATTN，所以 KV8 的收益不能全算给 FP8 KV。
- MBT1024 的扫描只跑了 multiturn 的 2 次探测就停了（无汇总），MBT1024 / 2048 / 4096 均无结果。

对应新增的三项（已写入脚本和配置，**尚未在服务器上运行**）：

| 项 | 做什么 | 命令 | 怎么判 |
|---|---|---|---|
| 1 B0 补测与固定倍率对照 | B0 在 5 个负载 × 各 3 个倍率上不搜索、直接测（`compare_grid`），倍率取自各配置共同测过的点；`SEEDS="0 1 2"` 可重复估噪声 | `bash scripts/vllm.sh compare B0` | 同倍率下比 TPOT/TTFT 分位；B0 shared_prefix 在 0.19 是否通过，决定 MBT512 的 +78% 是否成立 |
| 3 精度检查 | GSM8K 5-shot，500 题，贪心，B0 / W8 / KV8 / W8KV8 逐个重启服务 | `bash scripts/vllm.sh accall` | 掉点 > 约 1 个百分点（500 题标准误约 1.5 个百分点，看区间是否重叠）就不采用 |
| 4 KV8 收益归因 | 新增 `configs/vllm/B0FI.args`：B0 + 强制 FlashInfer，KV 仍 bf16 | `bash scripts/vllm.sh compare B0FI` | B0FI vs B0 = 后端的贡献；KV8 vs B0FI = FP8 KV 的贡献 |

一次跑完同一网格的四个配置（B0 / B0FI / W8 / KV8），可直接横向比：`nohup bash scripts/vllm.sh compareall > vllm_cmp.out 2>&1 &`。
先在日志里确认 B0FI 确实 `Using FLASHINFER attention backend` 且 `kv_cache_dtype=torch.bfloat16`；若 `--attention-backend` 参数不被 0.34.0 接受，改用环境变量 `VLLM_ATTENTION_BACKEND=FLASHINFER`。

### V2-3：精度、B0 补测、W8KV8 组合（2026-11-29）

**精度（GSM8K 5-shot，500 题，贪心）**

| 配置 | strict-match | flexible-extract |
|---|---|---|
| B0 | 87.4 ± 1.5 | 84.4 ± 1.6 |
| W8 | 88.2 ± 1.4 | 80.0 ± 1.8 |
| KV8 | 88.2 ± 1.4 | 82.2 ± 1.7 |
| W8KV8 | 89.8 ± 1.4 | **74.8 ± 1.9** |

- strict-match（取 `#### 答案`）：四者都在一个标准误之内，**没有掉点**。
- flexible-extract（取回答里最后一个数字）反常：本应 ≥ strict，却更低，且 W8KV8 比 B0 低 9.6 个百分点。推测是答完 `#### N` 之后模型还继续生成了别的内容，最后一个数字被带偏；量化改变了这部分续写。strict 才是这个格式下的正确指标，但输出确实变了，**采用前需看逐题样本**（`acc` 已加 `--log_samples`）。

**B0 补测 shared_prefix**：0.172× 达标、**0.19× 达标（1.57 req/s）**、0.2× 不达标（TPOT p99 50.3 ms）。B0 原来的 0.89 是搜索低估，**shared_prefix 在所有配置上都约 1.6 req/s**，任何配置都没改善它。

**λ\*（req/s）汇总**

| 负载 | B0 | KV8 | W8KV8 | W8KV8_MBT2048 |
|---|---|---|---|---|
| multiturn | 3.66 | 4.70 | 4.82 | **4.82 (+32%)** |
| shared_prefix | 1.57（补测） | 1.68 | 1.58 | 1.58 |
| parallel_sampling | 0.38 | 0.40 | 0.40 | 0.40 |
| agent | 0.43 | 0.54 | 0.57 | **0.57 (+33%)** |
| mixed | 1.42 | 1.78 | 1.49 | **2.08 (+46%)** |

同倍率比较（TPOT p50/p99 ms，TTFT p99 s；x = 不达标）：

| 负载 @ 倍率 | KV8 | W8KV8 | W8KV8_MBT2048 |
|---|---|---|---|
| multiturn @ 0.794 | 38/50, 0.35 | 28/39, 0.49 | 28/39, 0.51 |
| parallel_sampling @ 0.931 | 35/47, 0.52 | 22/43, 0.73 | 22/43, 0.70 |
| agent @ 0.427 | 24/46, 1.07 | 16/42, 1.43 | 16/34, 1.32 |
| mixed @ 0.118 | 25/42, 1.11 | 15/43, 2.61x | 15/43, 1.57 |
| shared_prefix @ 0.2 | 24/50, 0.93 | 14/55, 1.60x | 15/54, 1.48x |

- **W8KV8 的 TPOT 最低**：中位数比 KV8 再降 25–40%，P99 在中等负载下也最低。两者收益可叠加（分别减少权重和 KV 的读取量）。
- 代价仍是 W8 的 prefill 变慢：TTFT p99 比 KV8 高约 0.2–1.5 s，高负载下尾部更早失控；shared_prefix 上 W8 系列的 TPOT p99 比 KV8 略高。
- **2048 token 预算对 TPOT 没影响，但降低了 TTFT p99**（mixed @ 0.118：2.61 → 1.57 s），mixed 因此从 1.49 升到 2.08。其他负载未命中部分的 prefill 很少超过 2048，所以几乎没变化。
- **噪声仍是最大问题**：同一配置里经常出现低倍率不达标、高倍率反而达标（W8KV8 mixed：0.107 不过、0.101 过；W8KV8_MBT2048 mixed：0.131 的 TPOT 47 ms，0.137 只有 38 ms）。15% 以内的 λ\* 差距不能用来排名。
- **暂定 B1 = W8KV8_MBT2048**（4/5 负载最好或并列，TPOT 最低），前提是逐题样本确认 flexible-extract 的下降无害。parallel_sampling 的 λ\* 分辨率太粗（每次探测约 100 组），但同负载下 TPOT p50 从约 40 ms 降到 22 ms。

**下一步**：
1. `acc B0`、`acc W8KV8_MBT2048` 带逐题样本重跑，弄清 flexible-extract 下降的原因。
2. `B0FI`（B0 + 强制 FlashInfer，KV 仍 bf16）：拆分 KV8 的收益里后端和 FP8 KV 各占多少。
3. 噪声评估：KV8 与 W8KV8_MBT2048 在 mixed、multiturn 的边界倍率上用 seed 1、2 再测，估计 P99 的波动范围，再决定是否需要更长的探测或多 seed 平均。

### V2-4：精度样本、后端归因、噪声（2026-12-01）

**flexible-extract 下降是评测假象，不是精度损失。** W8KV8_MBT2048 的逐题样本（strict 89.0，flexible 73.2）：模型写完 `#### 18` 后继续生成 "Answer: … Okay, let's see. The problem is…"，直到长度上限被截断；flexible-extract 取最后一个数字，取到的是这段续写里的数（`$2.`、`50`、`10`）。strict 对、flexible 错的 83 题全是这种情况。**以 strict-match 为准：B0 87.4、W8KV8_MBT2048 89.0，无掉点。** 各配置 flexible 的差别只反映答完之后的续写不同。

**B0FI（B0 + 强制 FlashInfer，KV 仍 bf16）：KV8 的收益全部来自 FlashInfer 后端，FP8 KV 本身没有收益。**

| 负载 | B0 | B0FI | KV8 |
|---|---|---|---|
| multiturn | 3.66 | 4.18 | 4.70 |
| shared_prefix | 1.57 | 1.68 | 1.68 |
| parallel_sampling | 0.38 | **0.57** | 0.40 |
| agent | 0.43 | 0.55 | 0.54 |
| mixed | 1.42 | 2.06 | 1.78 |

同倍率下 B0FI 与 KV8 的 TPOT/TTFT 几乎一样（如 mixed @ 0.118：24/39 ms vs 25/42 ms；shared_prefix 各点相差 ≤ 1 ms），parallel_sampling 上 B0FI 反而更好（@ 0.841：31/37 vs 36/42 ms；@ 1.261：38/48 达标 vs 46/58 不达标）。
- **修正 V2-2**："KV 读取减半" 的解释不成立。实际起作用的是 vLLM 0.34 在 A800 上从 FLASH_ATTN 换成 FLASHINFER（B0 在 multiturn @ 0.648 的 TPOT 38/48 ms，B0FI 32/37 ms）。原因未查明（可能是 decode 的 split-KV 或 CUDA Graph 路径不同）。
- FP8 KV 在 Ampere 上读取后要转回 bf16，parallel_sampling（约 49 条并发、KV 读取最多）上反而略慢；KV 容量本来就够（抢占全为 0）。**不再使用 FP8 KV**，也省掉它的精度风险。
- 由此推断 W8KV8 的收益 = W8 + FlashInfer。下一个候选：**W8FI_MBT2048**（W8 + FlashInfer + 2048 预算，KV bf16）。

**噪声（seed 2 vs seed 0，multiturn，同倍率）**：TPOT 中位数相差 ≤ 2 ms，P99 相差最多 12 ms（W8KV8_MBT2048 @ 0.879：52 vs 40 ms）；换 seed 实际到达率也差约 5%。**λ\* 约有 ±10% 噪声；排名配置以同倍率的 TPOT 中位数为主，P99 和 λ\* 为辅。** mixed 与 seed 1 的补测结果没有带回来（recheck 打包互相覆盖，已改为按负载和时间命名）。

### V2-5：W8FI_MBT2048 → 定为 B1（2026-12-01）

`--quantization fp8_per_tensor --attention-backend FLASHINFER --max-num-batched-tokens 2048`，KV bf16。GSM8K strict-match 88.2（B0 87.4），无掉点。

| 负载 | B0 | B0FI | W8KV8_MBT2048 | **B1 = W8FI_MBT2048** | B1 vs B0 |
|---|---|---|---|---|---|
| multiturn | 3.66 | 4.18 | 4.82 | 4.81 | +31% |
| shared_prefix | 1.57 | 1.68 | 1.58 | 1.58 | 0 |
| parallel_sampling | 0.38 | 0.57 | 0.40 | **0.57** | +50% |
| agent | 0.43 | 0.55 | 0.57 | 0.57 | +33% |
| mixed | 1.42 | 2.06 | 2.08 | 2.09 | +47% |

- 同倍率下与 W8KV8_MBT2048 几乎相同（multiturn、mixed、shared_prefix、agent 各点 TPOT 相差 ≤ 2 ms），parallel_sampling 更好（@ 0.841：19/24 vs 22/29 ms；@ 1.261：39/49 达标 vs 51/62 不达标）。再次确认 FP8 KV 在 A800 上是负收益。
- B1 相对 B0FI：中低负载下 TPOT 中位数低约 35%（权重读取减半），λ\* 在 multiturn 上高 15%，其他负载持平。原因是 Marlin W8A16 在大 batch 时变成计算受限：parallel_sampling 超过约 1.3× 后 B0FI 反而更好（@ 1.396：44/59 vs 50/69 ms），prefill 也更慢（TTFT p99 高约 0.3–0.5 s）。
- shared_prefix 在所有配置上都卡在约 1.6 req/s：P99 TPOT 来自输出很短（30–200 token）的请求碰上长 scan prompt 的 prefill 步，中位数只有 14 ms。单卡上 prefill 与 decode 共享 GPU，这一项调配置已无收益。

### V3 前提检查：原计划的补丁在当前负载下无可收益

| 补丁 | 前提 | 实测 | 结论 |
|---|---|---|---|
| 组调度（n>1） | vLLM V1 把 n 拆开，同时 prefill 重复计算；抢占时组被拆散 | parallel_sampling 前缀命中 86%，n=8 时完全去重的上限是 87.5%；抢占全为 0 | vLLM 0.34 已基本去重，无可收益 |
| offload 搬运聚合 | KV 放不下，需要换出到 CPU | KV 缓存 37 万 token，抢占全为 0，没用 offload | 不触发 |
| 代价感知淘汰 | 前缀缓存满，需要淘汰 | 同上，缓存没满 | 不触发 |

前几轮的策略都针对 **KV 容量紧张**。14B 模型在 80 GB 显存上、这几种负载的 SLO 边界负载下，KV 容量从不紧张，瓶颈在每步的权重/KV 读取和 prefill 与 decode 争 GPU。要让 V3 有意义，需要换成 KV 紧张的负载（更多并发 agent 会话、更长上下文或更大模型）。

另一个限制：负载里的 token 是随机数，**无法评估投机解码**（草稿模型或 n-gram 在随机 token 上的接受率没有意义），而投机解码正是中低负载下降低 TPOT 的主要剩余手段。评估它需要真实文本负载。

### V2-6：真实文本负载 + 投机解码（2026-12-01，已实现，未在服务器上跑）

方向：用户选择"真实文本 + 投机解码"，暂不做 KV 紧张负载下的 V3 补丁。

**负载 `sharegpt`（`bench/chatload.py`）**
- 来源 ShareGPT（`bash scripts/vllm.sh data` 下载到 `data/`），只取**用户**轮次；每轮的助手回复是被测模型自己的输出，由客户端作为历史回传 → 后续轮次的 prompt 与真实聊天客户端一致，前缀缓存命中也真实。
- 走 `/v1/chat/completions`，Qwen3 **思考模式默认关闭**（`--thinking` 可开），温度 0，**自然停止**（不再 ignore_eos），每轮上限 1024 token。TPOT 用 usage 里的真实 token 数；投机解码时一个 chunk 可含多个 token。
- 会话按 1× = 1 会话/秒的泊松过程到达，轮间思考时间均值 10 s，每会话最多 8 轮，单条用户消息 > 6000 字符的会话丢弃。高倍率重放低倍率的会话超集。
- 摘要新增 "spec accept len"（每次草稿平均产出的 token 数 = 1 + 接受数/草稿次数，来自 `vllm:spec_decode_num_*_total`）。

**配置**（都基于 B1）
- `B1.args`：B1 本身（= W8FI_MBT2048）。
- `B1_NGRAM.args`：n-gram 投机（prompt lookup，4 个草稿 token），无需草稿模型。
- `B1_EAGLE3.args`：EAGLE-3 草稿头（默认 `AngelSlim/Qwen3-14B_eagle3`，3 个草稿 token），下载到模型目录旁的 `Qwen3-14B_eagle3/`。仓库名未在服务器上核实，下载失败时用 `EAGLE_REPO=` 指定别的。

**要回答的问题**：投机解码在中低负载下降低 TPOT 多少，在高负载下（大 batch 时验证开销变大）是否反而降低 λ\*；W8（Marlin）与投机解码叠加后是否仍有收益。按同倍率扫描比较（`BENCH_MODE=sweep`），倍率 0.25–1.25。

## V3（重新定义）：针对实测瓶颈的 CPU 技术迁移（2026-12-01 起）

前几轮的四项技术（代价感知淘汰、预取、写穿/写回、组调度）都是**容量型**技术，在 KV 容量紧张时才有用；14B + 80 GB 下从不紧张。实测瓶颈是：① 每步读的字节数（带宽）；② prefill 与 decode 同步共享一步；③ 固定的每步开销。候选：

| # | CPU/OS 技术 | GPU 对应 | 瓶颈 | 形式 | 状态 |
|---|---|---|---|---|---|
| A | 实时调度：截止期与余量（EDF / slack stealing） | 按运行中 decode 的 TPOT 余量决定本步 prefill 量 | ② | 调度器补丁 | kvsim 已估，待真机验证 |
| B | 分支预测置信度 / 投机节流 | 按请求接受率与 batch 大小动态调投机长度 | ①（高负载） | 投机解码补丁 | 等聊天负载结果 |
| C | SRPT + 老化 | prefill 队列按未命中长度排序 | ②（TTFT） | 调度器补丁 | 第三轮：只在过载区有效，暂缓 |
| D | 多线程共享一次读取 | 级联注意力：共享前缀的 KV 只读一次 | ①（parallel_sampling） | 先查 vLLM 是否已有 | `scripts/inspect_vllm.sh` |
| E | 大页（减少页表查找） | `--block-size 32/64` | ①（attention） | 配置 | `B1_BS32/64.args` |
| F | 解耦前端（取指先行） | 异步调度：CPU 调度与 GPU 步重叠 | ③ | 配置 | `B1_ASYNC.args` |

### V3-A（kvsim）：余量驱动的 prefill 预算

kvsim 新增 `budget="slack"`：本步允许时间 = 0.8 × min_i(SLO + 余量_i)，余量_i = SLO·(已出 token − 1) − 首 token 后已过时间；已救不回的请求不参与。`slack_oracle` 额外用真实剩余输出长度。`experiments/run_v6.py` 用与 vLLM 相同的判据（P99 TTFT ≤ 2 s、P99 TPOT ≤ 50 ms），A800 校准 + overlap + CUDA Graph，3 个 seed：

| 负载 | fixed512 | fixed2048 | fixed8192 | slo（第三轮） | **slack** | slack_oracle |
|---|---|---|---|---|---|---|
| shared | 2.41 (+52%) | 1.59 | 1.54 (−3%) | 3.22 (+102%) | **3.43 (+116%)** | 1.62 (+2%) |
| mixed | 0.81 (−2%) | 0.83 | 0.61 (−26%) | 0.81 (−2%) | 0.81 (−2%) | 0.61 (−26%) |
| multiturn | 4.17 (−3%) | 4.31 | 4.12 (−5%) | 4.42 (+2%) | **4.80 (+11%)** | 4.23 (−2%) |

- 机制：把有 decode 在跑时的步时间压到 SLO 以下，prefill 被推迟，**用 TTFT 换 TPOT**（shared 的 TTFT p99 1.10 → 1.89 s）。TTFT 有余量而 TPOT 是瓶颈时，这能提高 λ\*。
- slack 比 slo 多出的部分来自"已攒余量多的请求能容忍长一点的步"（multiturn +11% vs +2%）。
- oracle 反而不好：知道请求还很长，就批准更大的 prefill 块，伤到短请求的尾部。"知道得越多"不等于"越保守"，所以它不是上界。
- mixed 没有收益：kvsim 里 mixed 卡在 TTFT（p99 1.73 s），把 n=8 的组算成 8 个请求，与 vLLM 不可直接比。
- **校准一致**：fixed2048 的 shared 1.59（vLLM 1.57–1.68）、multiturn 4.31（vLLM B0FI 4.18）。
- **校准矛盾**：kvsim 预测 fixed512 在 shared 上 +52%，真机 MBT512 与 B0 持平（1.58 vs 1.57）。slo/slack 的收益来自同一机制，所以**写补丁前先在真机上验证机制**：`B1_MBT256`（每步 ≤ 256 token，有 prefill 的步约 30 ms < SLO）是 slo 模式的粗近似。若它在 shared 上也没有收益，kvsim 对这类负载的尾部建模有误，A 不值得做。

**真机队列**：`nohup bash scripts/queue_v3.sh > queue_v3.out 2>&1 &` → `vllm_v3_batch1.tar.gz`（源码抽取 + B1_MBT256 / B1_ASYNC / B1_BS32 / B1_BS64 在 B1 边界倍率上的固定倍率测量；B1 自身用已有数据）。

### V3 第一批真机结果（2026-12-02）

**vLLM 0.34 源码检查**
- **D 级联注意力：已从 vLLM 移除**（`disable_cascade_attn` 标为 deprecated、无效）。要做就得自己在注意力后端里重写，工作量大，**暂缓**。
- **B 投机长度自适应：vLLM 已内置**——`num_speculative_tokens_per_batch_size`（按 batch 大小查表定投机长度）和 `enable_adaptive_verification`（按每个请求的接受率调验证预算）。B 从"补丁"变成**配置实验**，等聊天负载结果后测。
- **F 异步调度**：默认值为"自动"（`async_scheduling=None`，满足条件时自动开启）。
- **A 每步预算**：`Scheduler.schedule()` 开头读一次 `self.max_num_scheduled_tokens`；vLLM 支持 `--scheduler-cls` 自定义调度器类 → A 可以做成**不改 vLLM 源码的插件**。vLLM 已有的相关机制：`long_prefill_token_threshold`（单个请求每步上限，可自适应）、`prefill_schedule_interval`（每 N 步才放 prefill）——都是静态规则，不看各请求的 TPOT 余量。

**E / F / A 粗近似（同倍率，与 B1 对比）**

| 负载 @ 倍率 | B1 | B1_ASYNC | B1_BS32 | B1_BS64 | **B1_MBT256** |
|---|---|---|---|---|---|
| shared_prefix @ 0.19（TPOT p99 / TTFT p99） | 38 ms / 1.06 s | 38 / 1.06 | 38 / 1.05 | 38 / 1.05 | **28 / 1.26** |
| shared_prefix @ 0.2 | 54 / 1.44 ✗ | 54 / 1.45 ✗ | 54 / 1.44 ✗ | 54 / 1.44 ✗ | **47 / 1.77 ✓** |
| multiturn @ 0.879 | 51 / 0.51 ✗ | 52 / 0.47 ✗ | 49 / 0.46 ✓ | 52 / 0.49 ✗ | **45 / 0.70 ✓** |
| mixed @ 0.118 | 40 / 1.51 ✓ | 44 / 2.09 ✗ | 44 / 2.09 ✗ | 42 / 2.08 ✗ | 42 / **2.96 ✗** |
| mixed @ 0.145 | 52 / 1.75 ✗ | 43 / 1.43 ✓ | 43 / 1.37 ✓ | 43 / 1.43 ✓ | **41 / 1.89 ✓** |
| parallel_sampling @ 1.261 | 49 / 0.95 | 49 / 0.95 | 48 / 0.97 | 49 / 0.94 | **45 / 1.94** |

- **E（block 32/64）、F（显式开异步调度）：无效。** 三者在所有点上与 B1 几乎逐位相同（多数单元格相差 < 0.5 ms），说明异步调度已默认开启，block 大小对这些负载不重要。与 B1 的少数差异（mixed @ 0.118/0.145）三者一致，是 B1 那次运行与本批之间的差别（隔了一天），不是配置效果——再次说明单次 P99 的噪声。
- **A 的机制在真机上成立**：每步 ≤ 256 token 时 TPOT p99 处处下降（shared @ 0.19：38 → 28 ms），shared @ 0.2、multiturn @ 0.879 由不达标变达标。**代价是 TTFT**：mixed @ 0.118 的 TTFT p99 升到 2.96 s 而失败，parallel_sampling 的 TTFT p99 翻倍。固定小预算只是把瓶颈从 TPOT 挪到 TTFT——这正是自适应预算要解决的问题。

### V3-A 插件：`vllm_patches/slack_scheduler.py`

- `SlackScheduler(Scheduler)`：每次 `schedule()` 前把 `max_num_scheduled_tokens` 设为"运行中 decode 的 token 数 + 余量允许的 prefill token 数"，上限仍是 `--max-num-batched-tokens 2048`。没有 decode 接近截止期时不收紧。
- 余量与 kvsim 的 `slack` 一致：允许步时间 = 0.8 × min_i(SLO + 已攒余量_i)，救不回来的请求不参与，每步至少 64 个 prefill token（防饿死）。
- 步时间模型 T = a + b·decode token + k·prefill token，按 `update_from_output()` 之间的实测间隔在线更新（EWMA），初值来自 A800 + W8 的测量。日志每 30 s 打印 prefill 配额分位数和模型参数。
- **基类必须是 `AsyncScheduler`**（2026-12-02 修正）：vLLM 0.34 默认自动开启异步调度，不指定 `--scheduler-cls` 时用的是 `AsyncScheduler`，B1 就是这样跑的。插件第一版继承普通 `Scheduler`，vLLM 会因此关掉异步调度，对比就混入了第二个变量。现在 `SlackScheduler` 继承 `AsyncScheduler`（`SlackSyncScheduler` 为同步版），配置里显式加 `--async-scheduling`。第一版日志也没打出来：logger 名不在 `vllm.` 命名空间下，vLLM 不给它配 handler。
- 环境变量：`VLLM_SLACK_TPOT_MS`（50）、`VLLM_SLACK_FRAC`（0.8）、`VLLM_SLACK_MIN_PREFILL`（64）、`VLLM_SLACK_OFF=1`（只记账、不改预算，用于测插件开销）。
- 测试：`tests/test_slack_budget.py`（预算逻辑 8 项）、`tests/test_slack_scheduler.py`（用假的 vLLM Scheduler 检查插件接线 3 项）。依赖的 vLLM 字段已对照 0.34 源码核实。
- 真机队列：`nohup bash scripts/queue_v3b.sh > queue_v3b.out 2>&1 &` → `vllm_v3_batch2.tar.gz`。先确认插件被加载（日志里有 `SlackScheduler:`），再在 B1 的边界倍率上与 B1 / B1_MBT256 同倍率比较，然后在更高负载（shared 0.23–0.28、multiturn 0.92–0.97）上比余量预算与固定 256，最后用 `VLLM_SLACK_OFF=1` 测插件开销。
- 预期：TPOT 接近 B1_MBT256，TTFT 接近 B1（因为只有在需要时才收紧）。若 TTFT 仍明显升高，说明余量判断偏保守（可调 `VLLM_SLACK_FRAC`）。

### V3-A 真机结果：余量预算没有收益（2026-12-02）

插件正确加载在 `AsyncScheduler` 上；**对照 B1_SLACKOFF（插件只记账）与 B1 逐点一致**（shared @ 0.19/0.2/0.211：TPOT p99 38.4/54.2/47.9 vs B1_ASYNC 38.4/54.2/47.7），插件本身无开销、异步调度保留。两次 `EngineDeadError` 都发生在脚本关服务时（过载探测排空期结束仍有 60 个请求在跑），不是插件崩溃。

| 负载 @ 倍率（TPOT p99 / TTFT p99） | B1 | B1_MBT256 | **B1_SLACK** |
|---|---|---|---|
| shared_prefix @ 0.2 | 54 ms / 1.44 s ✗ | 47 / 1.77 ✓ | 51 / 1.71 ✗ |
| shared_prefix @ 0.211 | 56 / 2.36 ✗ | 41 / 2.15 ✗ | 45 / 1.91 ✓ |
| shared_prefix @ 0.25 | — | 52 / 2.60 ✗ | 62 / 2.51 ✗ |
| multiturn @ 0.835 | 44 / 0.48 ✓ | 39 / 0.62 ✓ | 46 / **1.22** ✓ |
| multiturn @ 0.879 | 51 / 0.51 ✗ | **45 / 0.70 ✓** | 47 / **2.79** ✗ |
| multiturn @ 0.92 | — | **44 / 0.78 ✓** | 47 / 2.14 ✗ |
| mixed @ 0.118 | 40 / 1.51 ✓ | 42 / 2.96 ✗ | 46 / 2.67 ✗ |
| parallel_sampling @ 1.261 | 49 / 0.95 ✓ | 45 / 1.94 ✓ | 49 / **2.05** ✗ |

- **余量预算两头都不如固定 256**：TPOT 没有降到 256 的水平，TTFT 却升得更多（multiturn @ 0.879：0.51 → 2.79 s）；multiturn 的 TPOT **中位数**还升了（33 → 35 ms）。
- 插件日志：步时间模型学到的参数合理（a ≈ 12 ms，k ≈ 0.16 ms/prefill token，即一个 2048 块约 330 ms）。shared_prefix 上 prefill 配额中位数 2044（几乎不收紧，所以与 B1 一样）；multiturn 上配额中位数降到 200–600（经常收紧，prefill 被拖慢 → 排队 → TTFT 上升，并发增多 → TPOT 中位数上升）。
- **kvsim 的预测（shared +116%）在真机上不成立**，这是 kvsim 第二次在 prefill/decode 干扰上高估（第一次是 MBT512）。余量策略的收益依赖"违约的请求在收紧时恰好还有余量可救"，真机上 P99 TPOT 由短输出（30–200 token）请求决定，它们来不及攒余量，一碰到 330 ms 的 prefill 步就超标——静态小预算对它们更直接。
- **目前最好的仍是静态预算**：B1_MBT256 在 shared_prefix、multiturn 上比 B1 多过 1 个倍率点，代价是 mixed、parallel_sampling 的 TTFT。A 作为 CPU 类比（EDF/余量窃取）**在这个形式下无效**。

**待查的另一个假设（队头阻塞）**：vLLM 按 `self.running` 的顺序分配 token 预算，用完即停。若有 prefill 中的请求排在 decode 前面，后面的 decode 整步被跳过。按 vLLM 的准入逻辑，同一时刻通常只有最后准入的一个请求在 prefill 且位于队尾，所以这可能很少发生。插件新增：
- `VLLM_DECODE_FIRST=1`：每步对 `running` 做稳定排序，decode 在前（类比乱序发射：就绪的指令越过被阻塞的指令）。
- 每 30 s 日志 "HOL skips"：在带 prefill 的步里被跳过的 decode 比例，原版顺序下也统计。
- `scripts/queue_v3c.sh`：先在原版顺序下测跳过率，**只有 > 0.5% 才测 decode 优先**（约 40 分钟–1.5 小时）。

### V2-6 结果：真实文本聊天负载 + 投机解码（2026-12-01）

ShareGPT 用户轮次、模型自己的回复作历史、思考模式关、上限 1024 token（约 25% 的回复触顶）；每次探测 240 s，同倍率扫描。

| 倍率（≈并发） | B0FI（bf16） | B1 | B1_NGRAM | **B1_EAGLE3** |
|---|---|---|---|---|
| 0.25（≈10） | 22.6 / 26.3 | 14.1 / 17.1 | 12.9 / 21.7 | **9.3 / 14.3** |
| 0.5（≈19） | 27.7 / 30.5 | 17.3 / 22.1 | 31.5 / 47.1 | **12.3** / 23.6 |
| 0.75（≈38） | 33.6 / 41.0 | **22.1 / 31.1** | 54.4 / 99.2 ✗ | 25.2 / 46.1 |
| 1.0（≈58） | 39.3 / 47.4 ✓ | 31.9 / 49.8 ✓ | 81.9 / 144 ✗ | 41.4 / 75.5 ✗ |
| 1.25 | 45.4 / 58.2 ✗ | 45.9 / 69.1 ✗ | ✗ | ✗ |
| **λ\*（req/s）** | 2.61 | **2.62** | 1.33 | 2.09 |

（TPOT p50 / p99，ms；并发按 Little 定律 ≈ 到达率 × 端到端时延中位数估算）

- **EAGLE-3 在低负载下大幅降时延**：平均每轮草稿接受 2.08 个 token（每个草稿 token 接受率约 36%），0.25× 时 TPOT 中位数 −34%，端到端中位数 10.8 → 6.0 s（−44%）。
- **高负载下反而有害**：约 38 条并发以上，验证草稿的额外计算超过节省（大 batch 已接近算力拐点，见 E0），λ\* 从 2.62 降到 2.09。
- **n-gram 在聊天上几乎无效**：接受率只有约 10%（聊天回复很少逐字重复 prompt），4 个草稿 token 的验证开销远大于收益，0.5× 起就比 B1 差。
- B1 vs B0FI（FP8 权重）在真实文本上同样成立：低负载 TPOT 中位数 −38%，λ\* 持平；大负载下 bf16 的尾部更好（Marlin 在大 batch 时计算受限）。
- 结论正好对应 V3-B 的前提：**投机只在资源有富余时划算**。vLLM 0.34 的 `enable_adaptive_verification`（按请求置信度）只支持 `dspark` 方法，用不了；`num_speculative_tokens_per_batch_size`（按 batch 大小查表）是通用的。

**V3-B 配置**：`B1_EAGLE3_DYN`（batch 1–16 投 3 个、17–32 投 2 个、33+ 投 1 个）、`B1_EAGLE3_DYN0`（3 / 1 / 0，大 batch 完全不投机；vLLM 若不接受 0 会启动失败）。目标：低负载保持 EAGLE-3 的时延，高负载回到 B1 的 λ\*。队列 `scripts/queue_v3d.sh`（之后自动接着跑队头阻塞诊断 `queue_v3c.sh`）。

### V3-B 结果：按 batch 大小调投机长度（2026-12-02）

vLLM 接受这两个表（含 0）。ShareGPT 聊天，seed 0，TPOT p50 / p99（ms）：

| 倍率（≈并发） | B1 | EAGLE-3（固定 3） | **DYN（3/2/1）** | DYN0（3/1/0） |
|---|---|---|---|---|
| 0.25（≈10） | 14.1 / 17.1 | 9.3 / 14.3 | **9.1 / 14.3** | 9.1 / 15.5 |
| 0.5（≈19） | 17.3 / 22.1 | 12.3 / 23.6 | **11.4 / 20.1** | 11.5 / 20.2 |
| 0.75（≈38） | 22.1 / 31.1 | 25.2 / 46.1 | 22.6 / 31.6 | **16.4** / 32.6 |
| 1.0（≈58） | 31.9 / 49.8 ✓ | 41.4 / 75.5 ✗ | **29.6 / 41.2 ✓** | 31.2 / 50.3 ✗ |
| 1.25 | 45.9 / 69.1 ✗ | 57.3 / 100 ✗ | **40.4 / 59.4** ✗ | 48.8 / 66.5 ✗ |

- **DYN 在每个负载点都不差于 B1 和固定 EAGLE-3**：低负载拿到 EAGLE-3 的时延（TPOT 中位数 −35%，端到端中位数 10.8 → 5.9 s），高负载反而比 B1 好（1.0× 的 P99 50 → 41 ms，留出余量）。λ\* 2.73（B1 2.62），聊天负载上第一次出现"投机解码同时改善时延和容量"。
- **DYN0 说明大 batch 不该完全停止投机**：0 个草稿时与 B1 相同（1.0×：31.2/50.3 vs 31.9/49.8），投 1 个更好。但中等负载（0.75×）投 1 个优于投 2 个（16.4 vs 22.6 ms）。→ 下一个候选 **DYN1（3/1/1）**。
- CPU 类比：这正是"按资源争用节流投机"——分支预测器在执行资源紧张时减少投机深度，而不是关掉。最优深度随负载单调下降但不降到 0。
- 单 seed，P99 有约 ±10% 噪声；中位数差异（如 0.75× 的 16.4 vs 22.6）远大于噪声。`scripts/queue_v3e.sh` 用 seed 1 复测 B1 / DYN / DYN1 的高负载段。

**队头阻塞诊断未生效**：batch 3 的服务器跑的是旧版插件（日志有 "constrained steps" 但没有 "HOL skips"），队列把"没有统计行"当成 0% 跳过率，结论无效。`queue_v3c.sh` 已改为没有统计行就报错退出，`queue_v3e.sh` 开头也检查插件版本。

### V3-B 收尾：3/1/1 投机长度表 + seed 1 复测（2026-12-02，batch 5）

ShareGPT，TPOT p50 / p99（ms），seed 0 | seed 1：

| 倍率 | B1 | DYN（3/2/1） | **DYN1（3/1/1）** |
|---|---|---|---|
| 0.25 | 14.1 / 17.1 | 9.1 / 14.3 | 9.1 / 15.1 |
| 0.5 | 17.3 / 22.1 | 11.4 / 20.1 | 11.5 / 18.2 |
| 0.75 | 22.1 / 31.1 \| 24.2 / 31.4 | 22.6 / 31.6 \| 23.4 / 32.5 | **16.6 / 30.5 \| 17.1 / 31.0** |
| 1.0 | 31.9 / 49.8 ✓ \| 34.4 / 53.5 ✗ | 29.6 / 41.2 ✓ \| 31.8 / 51.6 ✗ | **29.0 / 42.1 ✓ \| 30.2 / 52.0 ✗** |
| 1.25 | 45.9 / 69.1 \| 48.2 / 66.3 | 40.4 / 59.4 \| 44.3 / 79.3 | **40.5 / 61.9 \| 42.4 / 71.5** |

- **DYN1 是最好的投机设置，中位数收益在两个 seed 上都复现**：0.75× 时 TPOT 中位数 −25%（22–24 → 17 ms），端到端中位数 16–18 → 12–13 s；1.0–1.25× 时 −9% 到 −12%；低负载与固定 EAGLE-3 相同（−35%）。
- **P99 / λ\* 的收益不稳**：seed 1 的到达率更高（1.0× 时 2.86 vs 2.62 req/s），三者在 1.0× 全部不达标（51.6–53.5 ms）。seed 0 上 "DYN 在 1.0× 留出余量" 是单 seed 的偶然。**结论：DYN1 稳定降低中位/端到端时延，λ\* 与 B1 持平（噪声内）。**
- 建议 **B2 = B1 + EAGLE-3 + 投机长度表 3/1/1**（`B1_EAGLE3_DYN1.args`）。B 作为 CPU 类比（按资源争用节流投机深度，不降到 0）成立，而且 vLLM 已有机制，只需调参。

### V4（2026-12-02，batch v4_1）：文档 `cpu-to-gpu-inference-optimization.md` 的四个方向

由 `scripts/queue_v4.sh` 跑（同一天先测 B1 锚点；插件配置有开销对照 `B1_ORDEROFF`）。同倍率 TPOT p50/p99（ms）、TTFT p99（s）：

| 方向（CPU 原型） | 配置 | 结果 |
|---|---|---|
| §2.1 均匀微任务 / 防掉队 | `B1_LP512`、`B1_LP256A`（单请求每步 prefill 上限） | **有害**：几乎所有点 TPOT 都更差；parallel_sampling @ 1.261 崩溃（LP256A TTFT p99 64 s、TPOT p50 179 ms；LP512 TPOT p50 82 ms）。原因：前缀命中率 86% → 51%（LP256A）/ 70%（LP512）——n=8 的同组请求被切成小块并行 prefill，谁都没先算完共享前缀，**vLLM 靠"一个先算完、其余命中缓存"的隐式去重被破坏**，重复计算。这正是第一轮组调度要解决的问题，以反面形式重现 |
| §2.1 LPT / SJF 准入顺序 | `B1_SJF`、`B1_LPT`（插件，未命中 token 排序 + 老化） | **无可作用对象**：插件正确加载并确有重排，但每 30 s 只有 ~20–30 步出现 ≥ 2 个等待请求，平均窗口约 2——SLO 边界负载下等待队列几乎总是空的。结果与 B1 在噪声内（ORDEROFF 对照与 B1 一致：shared @ 0.2 54.5 vs 55.4 ms）。与第三轮"SRPT 只在过载区有效"一致 |
| §2.2 缓存亲和 / 分组 | `B1_CAA`（vLLM 内置缓存感知准入，阈值 0） | **中性**：各点与 B1 在噪声内（前缀命中率本来就接近上限，且队列几乎为空） |
| §2.3 io_uring 式重叠 | `B1_SYNC`（关掉异步调度的消融） | **重叠价值 10–20%**：关掉后 TPOT 中位数 multiturn @ 0.879 31.9 → 37.5 ms（+18%），ShareGPT 0.25× 14.1 → 15.5（+10%）、1.0× 31.9 → 38.5（+21%）。vLLM 默认已开启——此前 `B1_ASYNC` "无效" 是因为它本来就开着 |
| §2.4 树形多路径验证 | `B1_SUFFIX`（后缀树投机，4 个草稿 token） | **不如 EAGLE-3**：0.25× TPOT 中位数 11.0 ms（B1 14.1，EAGLE-3 9.1），每次草稿接受 1.55–1.86 个；1.0× 崩溃（52.7/105.5 ms，固定 4 个草稿在大 batch 下验证开销过大） |

**V3/V4 至此的结论**：在 KV 从不紧张、单卡的设置下，真正有效的 CPU 类比只有两类——**减少每步读的字节数**（FP8 权重、FlashInfer）和**按负载节流投机**（3/1/1 表）；以及 vLLM 默认已拿到的 CPU-GPU 重叠。所有**调度/排序类**（余量预算、SJF/LPT、缓存亲和准入、单请求 prefill 上限）在 SLO 边界负载下都无收益或有害：队列几乎为空、瓶颈在单步时长，排序无可作用；把 prefill 切碎还会破坏前缀缓存的隐式去重。

**补充（复核 v4_1 原始数据）**
- 同日 B1 锚点再次显示 P99 漂移：shared @ 0.211 今天 48.3 ms ✓（12-01 为 56 ✗），mixed @ 0.118 今天 TTFT p99 2.10 s ✗（之前 1.51 ✓）。单点通过/失败翻转不能当配置效果。
- shared_prefix 上 LP512/LP256A 的命中率和实际计算的 prompt token 与 B1 完全相同，TPOT p99 仍 55 → 67 ms：长 prompt 被切成多块后干扰总时长不减（TPOT 是每请求平均，约 4 × 95 ms ≥ 1 × 330 ms），还多了每步固定开销，TTFT 随之变长。
- SJF 在 mixed 上 TTFT p99 2.10 → 1.54 s（0.118）、1.44 → 1.35 s（0.145），方向符合预期，但幅度在上面的漂移内；mixed 的等待窗口深度 4–8（其他负载约 2），若要继续，只在 mixed 上多 seed 复测。
- suffix 的接受长度（1.55–1.86）介于 n-gram 与 EAGLE-3（约 2.1）之间；0.5× 起 P99 已比 B1 差（28.7 vs 22.1 ms）。加投机长度表也以 EAGLE-3 DYN1 为上限，B2 不变。
- 调度层的空间至此基本用尽；文档剩下的方向在算子层（§2.1 持久化线程块、§2.3 warp specialization、§2.2 L2 swizzle），对应 `docs/plan_megakernel.md`，先用 `ncu` 测 decode 步中 attention / GEMM 的带宽利用率再决定。

**仍缺**：队头阻塞诊断（`vllm_v3_batch3.tar.gz`，queue_v4 → queue_v3e → queue_v3c 生成）没有带回来。

### V2 配置调优（不改源码）



下一步（与 B0 单独对比，再与 MBT512 组合）：
- `W8.args`：`--quantization fp8`（Ampere 上为 Marlin W8A16，权重读取量减半，预期解码步从约 19 ms 下限降到约 10 ms）。需另做精度检查。
- `KV8.args`：`--kv-cache-dtype fp8`（KV 读取量减半，主要利好 parallel_sampling、multiturn）。先确认 A800 上能启动，以及选了哪个 attention 后端。


第一步：每步 token 预算扫描（`configs/vllm/MBT{512,1024,2048,4096,8192}.args`，与 B0 默认值相同的那个跳过）。
用 `--start-from` 从 B0 的结果附近开始搜索，`--step 1.5` 减少探测次数：

```bash
B0=$(ls -d results/vllm/B0/bench_* | tail -1)
for c in MBT512 MBT1024 MBT2048 MBT4096; do
  BENCH_ARGS="--start-from $B0/summary.json --step 1.5" bash scripts/vllm.sh run $c
done
```


按预期收益排序，逐项单独测，再组合：

| 旋钮 | 依据（前几轮实测） | 备注 |
|---|---|---|
| `--max-num-batched-tokens` 512–8192 | roofline 拐点在 128–256 token；prefill 块越大 TTFT 越好、TPOT 越差 | 在线 SLO 的首要旋钮 |
| `--max-num-seqs`、`--gpu-memory-utilization` | KV 容量决定抢占频率 | 看抢占计数 |
| `--kv-cache-dtype fp8` | KV 容量翻倍；decode attention 读 KV 是带宽瓶颈 | A800（Ampere）无 FP8 张量核，需确认所用 attention 后端支持并测精度 |
| 权重量化（FP8 weight-only / AWQ / GPTQ，Marlin kernel） | T=1 读权重带宽 1.49 TB/s，decode 受带宽限制 | 需做精度检查 |
| 投机解码（EAGLE-3 / n-gram） | decode 远低于拐点时算力闲置 | 高负载时收益下降，要看 λ\* 而不只是单请求延迟 |
| CPU KV offload（原生 offloading connector / LMCache） | 搬回比重算便宜 16–44 倍 | 主要利好 multiturn / agent |
| 异步调度、CUDA Graph 捕获尺寸 | E0-c：decode 头号瓶颈是 CPU 发起开销 | 看当前版本可用选项 |

产出：最佳组合 B1 及每项的边际收益。

### V3 源码补丁（策略移植）

每项在同一 vLLM 版本内做开/关对比，隔离策略收益：

1. **组调度**（n>1 成组准入 + 共享前缀只 prefill 一次 + 成组抢占）：v3 中去掉它 λ\* −51%，是最大单项；vLLM V1 把 n 拆成独立请求，同时 prefill 会重复计算。负载：parallel_sampling、agent。
2. **offload 搬运聚合**：按层存储的 KV 逐段拷贝只有 2.1 GB/s，GPU gather 后一次 DMA 可达 24–25 GB/s。先检查 vLLM offload 路径是否已聚合，没有再补。
3. **代价感知淘汰**（GreedyDual-Size 替代前缀缓存的 LRU）：按重建代价（长度、深度）淘汰。

先用 `kvsim` 在对应负载上估收益，估不出明显收益的不实现。

### V4 报告

B0 → B1 → B1+补丁的 λ\* 与延迟对比、每项改动的归因、失效条件。

## V4：CPU→GPU 并行范式迁移（2026-12-02）

来源：`cpu-to-gpu-inference-optimization.md`（作者的设计笔记，未收录） 的四个方向。逐项映射到 vLLM 0.34 上能测的形式（源码依据：`measurements/vllm/v3_batch1/.../inspect/src`）。文档里的内核级手段（持久化线程块、warp specialization、TMA、L2 swizzle）需要自写算子，不在本批；本批只测调度/配置层的对应物，先看机制在真机上是否有信号。

| 文档方向 | CPU 原型 | 本项目的对应物 | 配置 | 预期 / 判据 |
|---|---|---|---|---|
| §2.1 均匀微任务、防掉队 | 工作窃取、把大任务切成均匀块 | 单请求每步 prefill 上限：长 prompt 不再独占一步，余下预算给后面的短 prompt | `B1_LP512`、`B1_LP256A`（256 + 自适应） | B1_MBT256 降了 TPOT 却伤了 TTFT；若每请求上限能在**不缩总预算**时降低短请求的 TTFT 和 P99 TPOT，就比 MBT256 好 |
| §2.1 LPT 排序 | LPT（最长作业先） | 等待队列按**未命中前缀的 token 数**排序，老化 1 s 防饿死；插件 `vllm_patches/order_scheduler.py` | `B1_SJF`（短先）、`B1_LPT`（长先，文档原样）、`B1_ORDEROFF`（只记账） | LPT 优化批处理完工时间，在线 P99 TTFT 上应变差；SJF 是它在尾延迟目标下的正确方向（第三轮 kvsim：只在过载区有效） |
| §2.2 缓存亲和 / wave 分组 | cache coloring、亲和调度 | vLLM 0.34 内置缓存感知准入：窗口内前缀已缓存的请求先准入 | `B1_CAA`（窗口 64，阈值 0） | 默认阈值 0.5 在本项目永不触发（KV 用量远低于一半）；看 shared_prefix / parallel_sampling |
| §2.2 冷热分层 KV | Clock-Pro | — | 不测 | KV 37 万 token、抢占 0，没有淘汰/压缩压力（见"V3 前提检查"） |
| §2.3 io_uring 式重叠 | 异步提交/完成队列 | 单卡无 TP/EP 通信；唯一的重叠是 CPU 调度与 GPU 步（异步调度，已默认开） | `B1_SYNC`（关掉的消融） | 量化默认已拿到的重叠收益；预期低负载/聊天负载 TPOT 变差 |
| §2.4 树形多路径验证 | 投机执行 | 0.34 的 EAGLE 没有草稿树；可用的树形方法是 suffix decoding（后缀树，含跨请求语料） | `B1_SUFFIX`（4 个草稿） | 与 n-gram（接受率约 10%）、EAGLE-3（约 36%）比接受长度与 TPOT |

插件：`VLLM_ORDER=sjf|lpt|fcfs`、`VLLM_ORDER_WINDOW`（64）、`VLLM_ORDER_AGE_S`（1.0）。与 vLLM 内置重排相同，只在"纯等待、未计算"的请求所占槽位之间重排，被阻塞或部分计算的请求位置不变；未命中 token 用 `kv_cache_manager.get_num_cached_tokens`（与内置缓存感知准入同一探测）。测试 `tests/test_order_scheduler.py`（8 项，假 vLLM）。

**队列**：`nohup bash scripts/queue_v4.sh > queue_v4.out 2>&1 &`（约 8–9 小时）
1. 先跑待跑的 `queue_v3e.sh`（DYN1 全扫描、B1/DYN/DYN1 seed 1 复测、队头阻塞诊断）→ `vllm_v3_batch5.tar.gz`、`vllm_v3_batch3.tar.gz`。`SKIP_V3E=1` 可跳过。
2. 用 `vllm serve --help=all` 检查新参数，vLLM 不认识的配置直接跳过。
3. 同日 B1 锚点（shared 0.2/0.211、multiturn 0.879、mixed 0.118/0.145），消除隔天漂移。
4. 在 B1 边界倍率上同倍率比较（共 45 个点）；插件配置先确认日志里有 `OrderScheduler (AsyncScheduler): policy …`，否则跳过其余点。
5. 打包 `vllm_v4_batch1.tar.gz`。

## 待确认

- SLO 数值是否合适；Qwen3 是否开启思考模式（影响输出长度分布，traces 目前用 `ignore_eos` 固定长度）。
- ~~服务器上可用的 vLLM 版本与 CUDA 13 是否兼容~~：已解决（2026-11-27 V0）：vLLM 0.34.0、torch 2.14.0+cu130、Python 3.12.13、驱动 580.126.20（CUDA 13.0）、flashinfer 0.7.3、transformers 5.22.2；venv `/root/venvs/vllm`，torch 可见 GPU。
