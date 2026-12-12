# A800 第一块：非显存受限型 KV 管理（K 系列实验计划，2026-12-05）

> 来源：`kv-cache-management-architecture.md`（作者的设计笔记，未收录） Part I（中文版「第一块：非显存受限型 KV 管理（类 PagedAttention 结构与带宽优化）」）。
> 这一类方法**不需要显存压力**就生效，所以放在 A800 上做；显存受限的第二块在独立的 `../RTX4090` 目录里做，两者**不互相对比**。
> 基线：`B1 = W8FI_MBT2048`（`configs/vllm/B1.args`），vLLM 0.34.0。所有 K 实验的收益都相对 B1 衡量。

## 0. 为什么值得做：每步 decode 的访存账

`multiturn` / `parallel_sampling` 在 SLO 边界时，同时有 25–49 条序列在解码，TPOT **中位数**就有 36–39 ms（plan_vllm.md V2-1）。
每步要读 ~15 GB 权重（W8）+ ~16 GB KV，实测带宽 ~1.4–1.5 TB/s（E0：峰值 2.04 TB/s 的 ~73%），所以每步时间几乎等于「读字节数 ÷ 带宽」。
第一块里的 5 项设计都在减少**每步实际从 HBM 读的字节数**或**归约开销**：

| # | 设计（OS 原型） | 减少什么 | 主要受益负载 | 状态 |
|---|---|---|---|---|
| 1 | 块级分页 + 前缀树零拷贝共享（页表 / COW） | 重复 prefill 与重复存储 | agent、parallel_sampling、multiturn | **已生效**（B1，命中率 73–87%） |
| 2 | 免训练页表元数据稀疏块读取（访问位 / 工作集，Quest 思路） | 长上下文的 KV 读量（目标 −40–70%） | agent（~30k 上下文）、multiturn | 重点候选 |
| 3 | 共享页单次读取 / Cascade Attention（KSM / 共享库） | 共享前缀被 N 条序列重复读 N 次 | parallel_sampling（n=8）、shared_prefix、agent | vLLM 0.34 已移除，空白 |
| 4 | L2 亲和块分配 + 2D Swizzling（页着色） | L2 未命中导致的 HBM 重复读 | 共享前缀并发、固定 batch 桶 | Kernel 层候选 |
| 5 | 算子内乐观微原语：Speculative Online Softmax + CUDA VMM 零拷贝映射 | softmax 的 max 归约/重缩放；buffer 重分配与 Graph 失效 | 8k–32k 长上下文；多 batch 桶切换 | 2026-12-04 新增，需剖面门控 |

已封板、不再重复的变体：FP8 KV（A800 Ampere 无 FP8 Tensor Core，收益全来自 FlashInfer 后端）、`--block-size 32/64`、
所有主机侧调度插件（CAA / SJF / LPT / Slack）、需要训练的学习型稀疏注意力（MiniMax-M4 `MSA2`）、单请求 prefill 上限（打碎前缀去重，86% → 51%）。

## 1. 统一流程：先剖面、再离线上限、再 kernel、最后进 vLLM

每一项都按同样四级推进，任何一级不过门就停，不进入下一级：

1. **剖面（K0，所有项共用）**：B1 + 边界倍率下，nsys 按 kernel 统计 decode 步时间构成。决定每项的**收益上限**。
2. **离线上限**：不写 kernel，用真实 Q/K 或 FlashInfer 现成接口量出「如果做对了最多能省多少」。
3. **Kernel microbench**：Qwen3-14B 真实形状（40 Q 头 / 8 KV 头 / head_dim 128 / page 16 / bf16），batch 桶 `BS ∈ {4, 8, 16, 32, 64}`，对比 FlashInfer 基线，带数值正确性检查。
4. **进 vLLM**：以 `vllm_patches/` 插件或注意力后端补丁的形式接入，跑 `bash scripts/vllm.sh compare <CFG>`（固定倍率网格，比 TPOT 中位数，噪声 ±10%）和 λ* 搜索。

## 2. 各项实验

### K0 剖面门控（所有项的前提）

```bash
bash scripts/vllm.sh profile B1 multiturn 0.97        # nsys：边界倍率下抓 20 s 稳态
bash scripts/vllm.sh profile B1 parallel_sampling 0.93
bash scripts/vllm.sh profile B1 agent 0.45
```

产出 `results/vllm/B1/profile_*/kernel_summary.md`：按类别（attention decode / attention prefill / GEMM / norm·rope·act / 其他）的 GPU 时间占比和 kernel 间空隙。

| 判据 | 影响 |
|---|---|
| decode attention 占 GPU 时间 < 15% | K2/K3/K5a 的端到端上限 < 15%，降级为只在 agent / parallel_sampling 上做 |
| decode attention ≥ 30% | K2/K3 优先 |
| 稳态里出现 cudaMalloc / Graph 重新捕获 | K5b 有意义；否则 K5b 直接关闭 |

### K1 块级分页 + 前缀共享（已生效，作为回归护栏）

不做新实验。**每个 K 实验的 summary 都要核对前缀命中率不低于 B1**（agent 87%、parallel_sampling 86%、multiturn 73%），
新补丁若改了调度顺序或块分配（K4 会），命中率下降即判失败。

### K2 免训练页表元数据稀疏块读取（Quest 思路）

- **页表改造**：每个 16-token 块在写入时维护 Key 的通道级 min/max（每块每 KV 头 2×128 个 bf16，元数据 = KV 字节的 6.25%）。
- **Kernel**：decode 时先用 `ub(q, b) = Σ_d max(q_d·kmin_d, q_d·kmax_d)` 给块打分，同一 GQA 组的 5 个 Q 头取最大值（块按 KV 头取，必须组内共享），
  只读 Top-K 块 + 首块（sink）+ 最近 2 块。

| 级 | 做什么 | 过门判据 |
|---|---|---|
| K2a 离线 | `bash scripts/kernels.sh capture` 用 HF 前向在真实长文本（4k/8k/16k/32k）上抓 post-RoPE Q/K；`kernels.sh analyze` 算「块预算 vs 注意力质量召回」，同时给出 oracle（按真实质量选块）上限 | 在 **≤ 25% 块预算**下，组内最差头的召回 p5 ≥ 0.95（全层、全长度） |
| K2b kernel | Triton 两阶段 decode kernel（元数据扫描 + 选块读取）vs FlashInfer dense | 32k 上下文、BS 16–64 时 kernel 时间 ≤ dense 的 50% |
| K2c 精度 | 长上下文精度：needle-in-a-haystack + LongBench 子集（GSM8K 太短，测不出稀疏的影响） | 与 dense 差 ≤ 1 个百分点 |
| K2d vLLM | FlashInfer 后端补丁；只在上下文 > 阈值（如 4k）时启用 | agent λ* 或 TPOT p50 提升 ≥ 10% |

注意：`bench/traces` 的合成负载 token id 是随机的，注意力分布没有意义 —— **K2a/K5a 必须用真实文本**（ShareGPT 或长文档）。

### K3 共享页单次读取（Cascade Attention）

- **页表改造**：把同一前缀树节点下的并发请求标成一组（vLLM 的前缀缓存已知道哪些物理块被多个请求引用，ref_cnt > 1）。
- **Kernel**：两级 —— 组内 N 个 query 合成一个 tile 读一次共享前缀块（prefill 型 kernel，Tensor Core GEMM），再各自读私有后缀，用 `merge_state` 合并 softmax 状态。

| 级 | 做什么 | 过门判据 |
|---|---|---|
| K3a microbench | `kernels.sh cascade`：FlashInfer `MultiLevelCascadeAttentionWrapper` vs `BatchDecodeWithPagedKVCacheWrapper`，形状取自负载（parallel_sampling：8 组 × n=8、前缀 ~2–3k；agent：共享系统提示 4–8k） | 输出一致（atol 2e-2）；attention 时间 ≤ 基线的 60% |
| K3b vLLM | 在 vLLM FlashInfer 后端里按 block table 检测公共前缀块（第一版只做「整批或大组共享同一前缀」），走 cascade 路径 | parallel_sampling TPOT p50 ↓ ≥ 15%，λ* ↑ |

vLLM 0.34 的 `disable_cascade_attn` 已无效（plan_vllm.md V3 前提检查），所以 K3b 是在后端里重新接回。

### K4 L2 亲和块分配 + 2D Swizzling（页着色）

- **两个独立变量**：(a) **batch 内顺序**：共享前缀的请求在 batch 里相邻，使同时运行的 CTA 读到同一批 L2 行；(b) **物理块 ID 连续性**：同一序列的块连续分配 vs 随机分散。
- A800 L2 = 40 MB（两个分区）；一组 n=8 的 2k 前缀 KV 在一层里只有 2k×8 头×128×2×2B = 8 MB，放得下，**理论上同组 CTA 同时运行就能命中 L2**。

| 级 | 做什么 | 过门判据 |
|---|---|---|
| K4a microbench | `kernels.sh l2`：同样的页，只改 batch 顺序（分组 vs 交错）和块 ID（连续 vs 随机），测 kernel 时间；`kernels.sh ncu l2` 读 `lts__t_sector_hit_rate` 和 `dram__bytes_read` | 分组顺序比交错快 ≥ 10% 或 DRAM 读量 ↓ ≥ 20% |
| K4b vLLM | 调度输出里按前缀组重排 batch（只排序，不改准入）；`BlockAllocator` 优先分配连续空闲块 | TPOT p50 ↓ ≥ 5%，前缀命中率不降（K1 护栏） |

若 K3 已经让共享前缀只读一次，K4(a) 的收益会被吃掉 —— 所以 K4 排在 K3 之后，K4(b) 独立评估。

### K5 算子内乐观微原语

**K5a Speculative Online Softmax**：假设当前块的行最大值 `m` 对后续块仍成立，跳过逐块 max 归约与重缩放；
仅当新块分数超过 `m + τ` 时回退（`τ = 0` 为严格版；`τ = ln 256` 为惰性重缩放版，fp32 不会溢出，结果仍精确）。

| 级 | 做什么 | 过门判据 |
|---|---|---|
| K5a-1 离线 | 与 K2a 共用抓取的 Q/K；`kernels.sh analyze` 统计在 FlashInfer 典型分块（tile 64/128、split-KV chunk 512–2048）下需要回退的块比例 | 回退率 ≤ 5%（否则省下的归约被回退吃掉） |
| K5a-2 kernel | Triton decode kernel 加谓词分支 vs 不加 | 8k–32k 上下文 kernel 时间 ↓ ≥ 5%；与 FlashInfer 输出一致 |

预期：A800 上 decode attention 受带宽限制，softmax 归约不在关键路径，K5a 的收益更可能出现在 **prefill / 长 chunk** 上；K0 若显示 attention 是纯访存受限，K5a 降为低优先级。

**K5b CUDA VMM（`cuMemMap`）零拷贝缓冲切换**：在预留虚拟地址区间上捕获 CUDA Graph，跨 batch 桶 / 长短上下文按需映射物理页。

| 级 | 做什么 | 过门判据 |
|---|---|---|
| K5b-1 剖面 | K0 的 nsys 里统计稳态 `cudaMalloc`/`cudaFree`/Graph 实例化次数与耗时 | 稳态里 ≥ 1% 步时间花在这些上，否则关闭 |
| K5b-2 | 原型：`cuMemAddressReserve` + `cuMemMap` 替换对应 buffer | 消除上述开销，TPOT p99 ↓ |

vLLM 启动时一次性捕获全部 Graph、KV 池静态分配，所以 **K5b 很可能在 K5b-1 就关闭**；保留这一步是为了用数据而不是推测来关它。

## 3. 顺序与时间

| 顺序 | 实验 | 需要 GPU 时间 | 依赖 |
|---|---|---|---|
| 1 | K0 剖面（3 个负载） | ~1 h | 无 |
| 2 | K2a + K5a-1 抓取与离线分析（共用一次抓取） | ~1 h | 无（可与 K0 同一台机器先后跑） |
| 3 | K3a、K4a microbench | ~0.5 h | 无 |
| 4 | 根据 1–3 的判据，选通过的项写 kernel（K2b / K5a-2）或 vLLM 补丁（K3b / K4b） | 视结果 | 1–3 |

## 4. 文件

```
scripts/vllm.sh profile CFG WORKLOAD MULT   K0：nsys 抓服务稳态（需要 nsys）
scripts/kernels.sh                          K2a/K3a/K4a/K5a 的统一入口（capture | analyze | cascade | l2 | roofline | ncu）
kernels/capture_qk.py                       HF 前向抓 post-RoPE Q/K（真实长文本）
kernels/analyze_qk.py                       K2a 稀疏块召回 vs 预算；K5a 回退率（CPU/GPU 均可）
kernels/bench_decode_attn.py                FlashInfer：cascade vs 普通 decode；L2 顺序/块 ID；decode roofline
kernels/nsys_summary.py                     nsys kernel 统计 → 类别占比
tests/test_kernels_analysis.py              analyze_qk 的 CPU 单测（没有 torch 时跳过）
```
