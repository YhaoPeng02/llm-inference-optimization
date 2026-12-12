# AutoMegaKernel 调研与对 vLLM 服务的借鉴方案（2026-12-01）

> 当前 vLLM 调优工作（B1 = W8FI_MBT2048）暂停，本文档记录对 `E:\mega kenrel\AutoMegaKernel-main\AutoMegaKernel-main`（下称 AMK）的阅读结论，以及它能给我们的系统带来什么。
> 以下"估计"均未实测，需要先做第 0 步的 profile 才能确认。

## 1. AMK 是什么（按代码和自带结果）

- 把整个 Llama 系模型的**单 token（batch=1）解码**编译成一个常驻 kernel：每个 SM 一个 block，按任务 DAG 取指令，用单调计数器同步，无 kernel 启动间隙。
- 四层：`vm/`（冻结的、可验证的 VM）→ `instructions/`（gemv/attention/rmsnorm/rope/silu_mul 微内核）→ `schedule/`（图 IR、切分、cost model、搜索）→ `dynamism/`（**空占位包，没有实现**：连续批处理、动态形状、MoE 都还没做）。
- 自动化部分：agent 只改 schedule IR（tiling、fusion、SM 分配、流水深度），VM 在启动前静态校验 DAG（无死锁、无竞争），再用 oracle 验证数值，最后与 roofline 比。每个延迟数字必须配一个正确性结论。
- 自带结果（README / DATACENTER_RESULTS.md）：
  - int8 W8A16 在 L4/L40S/A10G/RTX5090 上比 CUDA-graph cuBLAS bf16 快 1.04–1.33×。
  - **A100（sm_80，和我们的 A800 同架构）上落后**：0.79× @1.3B，随模型变大降到 0.55× @13B。作者归因于每个 tile 的跨 SM 同步固定开销。bf16 路径只到约 63% 实测 HBM 峰值，比 cuBLAS 慢 1.24×。
  - 只覆盖 HF Llama、batch=1、低上下文。

## 2. 为什么不能直接拿来替换 vLLM 的前向

| 我们的系统 | AMK |
|---|---|
| Qwen3-14B（QK-norm、GQA，非 Llama） | 仅 Llama 系 |
| 在线服务，几十条序列并发解码，变长 prefill 混合 | batch=1，pos-0 / 低上下文 |
| A800：W8A16 Marlin 在大 batch 下转为计算受限 | A100 上 AMK 已落后于 cuBLAS，且随模型增大更差 |
| 需要 paged KV、前缀缓存、chunked prefill | 无（dynamism 层为空） |

结论：整模型 megakernel 在我们的 batch、硬件、模型上都没有已知收益，**不把它当作可直接部署的组件**。它的价值在方法和局部技术。

## 3. 可借鉴的东西

### A. 方法：带正确性门的自动 kernel 搜索循环（价值最高、风险最低）
我们已有的 B0→B1 是人工调配置。AMK 的循环（提议 → 固定评测 → 保留/回退，数值门 + roofline 距离）可以搬到 vLLM 里**真实占时间的少数几个 kernel** 上：
1. Marlin W8A16 的 tile / 线程块 / stages 配置（B1 的已知弱点：batch 大时转计算受限、prefill 慢）。
2. FlashInfer decode 的 split-KV / 分块参数（B0→B0FI 的收益来源没查明，说明这里有可调空间）。
3. 小算子融合：RMSNorm+残差、QK-norm+RoPE、SiLU·mul（AMK 的 `instructions/cuda/` 里有现成参考实现和单测方式）。

评测方式沿用我们已有的：**同倍率下比 TPOT 中位数**（噪声 ±10%，不要只看 λ\*）。

### B. 局部 megakernel：只融合层内的小算子链，不做整模型
Qwen3-14B 每步约 40 层 × 十来个 kernel。vLLM 已用 CUDA Graph，启动开销被压低，但 kernel 间的气泡和激活往返 HBM 仍在。**估计**占 decode 步时间的几个百分点（W8 后每步约 12 ms 量级），需要 nsys 确认；若 <5% 则不值得做。

### C. 对"同步固定开销"的判断
AMK 在 A100 上失败的原因（grid 级计数器同步）也适用于我们：做 persistent kernel 前先量 A800 上一次 grid 同步的代价，若每步要同步几百次，就已经吃掉收益。

### D. 暂不做（结合 MiniMax-M4 技术报告与 2026-12-04 复盘排除）
- 整模型 persistent decode（见第 2 节）。
- 迁移 AMK 的 VM（没有 paged attention、没有变长 batch）。
- 需要重训权重的学习型稀疏注意力（如 MiniMax-M4 `MSA2` Indexer，不适用于零训练 `Qwen3-14B` 在线服务；稀疏读取仅保留免训练块级包围盒路径）。
- 任何主机侧请求排序/准入/动态预算插件（`V3/V4` 已充分证伪）与 Ampere 架构下的静态 FP8 KV 量化（反量化负收益）。

### E. 新增三个算子内微原语候选（对齐 `cpu-to-gpu-inference-optimization.md` §4 与 MiniMax-M4）
1. **Speculative Online Softmax（算子内投机归约）**：借鉴 MiniMax-M4，在长上下文（`8k–32k`）Attention Kernel 中假设当前块最大值 $m$ 在后续块仍成立，跳过逐块 `max` 归约与向量重缩放，仅当 warp 谓词检测到新块越界时回退重算（免训练、数值完全无损）。
2. **针对离散 Batch 桶的 2D L2 Block Swizzling**：结合 `B2`（EAGLE-3 动态节流）活跃的静态 CUDA Graph 桶（`BS ∈ {4, 8, 16, 32, 64}`）与 `Qwen3-14B` 固定投影形状，重排 CTA 网格坐标以提升 A800 40 MB L2 Cache 命中率。
3. **CUDA VMM（`cuMemMap`）零拷贝状态/缓冲区切换**：在预留虚拟地址空间上捕获 CUDA Graph，跨 batch 桶与长短上下文切换时按需映射物理页，避免缓冲区重分配与 Graph 失效。

## 4. 建议的探索顺序

| 步 | 做什么 | 判据 | 需要 GPU |
|---|---|---|---|
| 0 | 在 B1 配置、mixed / multiturn 的边界倍率下用 nsys 抓一段稳态，按 kernel 汇总 GPU 时间占比与 kernel 间空隙 | 找出占时间 >5% 的 kernel 和总空隙占比 | 是 |
| 1 | 在 A800 上跑 AMK 的 `eval/peak_bandwidth.py` 和 `forge/gpu_profiler.py`，得到实测 HBM 峰值、同步代价（我们之前记的 1.49 TB/s 是 E0 的结果，可对照） | 与 E0 一致；同步代价量级 | 是 |
| 2 | 对第 0 步里排名靠前的 kernel，单独做 microbench（Qwen3-14B 的真实形状：hidden 5120、GQA 40/8、intermediate 17408，batch 1–64） | 与 roofline 的距离；若已 >85% 则放弃该 kernel | 是 |
| 3 | 对差距大的 kernel 用 AMK 式循环（agent 改参数/代码 → 数值门 → 计时 → 保留/回退），先从 Marlin 配置和融合算子开始 | 同倍率 TPOT 中位数改善 >5% 且 GSM8K strict 不掉 | 是 |
| 4 | 通过 vLLM 的自定义 op / 插件接入，做开关 A/B，再并入 B1 | 同 B0→B1 的方法 | 是 |

第 0、1 步成本很低，结果会直接决定后面是否值得继续；建议先做这两步再谈 kernel 开发。

## 5. 需要你确认的点

- 目标是否仍是"SLO 下最大化 λ\*"，还是也接受只改善 TPOT 中位数？
- 服务器上能否装 nsys / ncu（决定第 0 步的做法）？
- 之前记下的"投机解码因负载是随机 token 无法评估"仍然是中低负载下降 TPOT 的最大剩余手段；是否要同时准备一份真实文本负载？这与 kernel 方向互补。
