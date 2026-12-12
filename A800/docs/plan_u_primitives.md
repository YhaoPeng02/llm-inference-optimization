# A800 U 系列：六项「未探索」CPU/系统原语的正式实验设计（2026-12-09）

> 来源：`unexplored-cpu-to-gpu-primitives.md`（作者的设计笔记，未收录）（§1–§6）。本文把讨论稿转成**可证伪**的实验：每项先过「前提检查」，
> 再按「离线上限 → kernel microbench → 进 vLLM」三级推进，任何一级不过门就停。
> 与 [plan_tier1_kv.md](plan_tier1_kv.md)（K0–K5）同一流程、同一基线、同一判据风格；**K0 剖面是本文所有项的共同前提**。
>
> **结果（2026-12-09）见 [results_u_primitives.md](results_u_primitives.md)**：U4a 成立（动态头部放末尾即可修复）；U1a 成立但 U1b 解压未提速（待 U1b-2）；U3/U5/U6 关闭；U2 对照组失败、搁置；U4b 接近无损（判据需改为相对噪声底）。
>
> 基线：`B1 = W8FI_MBT2048`（FP8 权重 Marlin W8A16 + FlashInfer + MBT 2048，KV bf16，vLLM 0.34.0，`configs/vllm/B1.args`）。
> 所有收益相对 B1；所有进 vLLM 的项都要过 K1 前缀命中率护栏（agent 87% / parallel_sampling 86% / multiturn 73%）。

## 0. 前提审查：讨论稿与本项目实测/源码的冲突

讨论稿的六个方向都有真实的 CPU/系统原型，但有几处数字或前提与 B1 的实际情况不符。下表是改写后的**可检验假设**；原稿的预期收益不作为判据。

| # | 讨论稿说法 | 核对结果 | 改写成的假设 |
|---|---|---|---|
| 全局 | 16-token 块 = 3.0 MB | Qwen3-14B：40 层 × 8 KV 头 × 128 × 2(K,V) × 2 B = **160 KB/token**；16-token 块全层 **2.5 MB**，单层 **64 KB** | 后文全部按 160 KB/token、单层 4 KB/token 计算 |
| 1 BDI | 同时压缩**权重**和 KV，省 25–35% | B1 的权重已是 FP8（1 B/参数，Marlin 寄存器内反量化）；BF16→BDI 无损上限是 `(1+7+4)/16 = 75%`（4-bit 指数差），**比 FP8 权重更大**。无损最多省 ~25%（减去元数据），35% 只能来自有损 | **只针对 KV**。U1a 先量真实 K/V 的无损压缩率；有损版单独报误差。权重方向直接关闭 |
| 1 BDI | KV8 输的原因是 Ampere 上 FP8→BF16 转换占满 ALU | sm_80 没有 `cvt.e4m3` 指令，FP8 解码本来就是整数位运算模拟；plan_tier1_kv.md 的归因是「KV8 的收益全来自 FlashInfer 后端」，不是 ALU 饱和 | U1b 直接量：同一 decode 归约 kernel 读 bf16 / 读 FP8（位运算解码）/ 读 BDI 12-bit，比有效逻辑带宽 |
| 2 PAX | 每个 128 B 扇区 100% 利用，消除跨步读放大 | **密集** decode 读整块，NHD 布局下本来就是 100% 利用；放大只在「只读部分通道」时出现（SparQ 式近似打分、混合精度通道）。Quest 元数据（K2）本来就是单独数组 | PAX 只对「通道子集读取」有用。U2a 量通道子集读取在 NHD vs 通道主序下的时间与 DRAM 字节；能否进 vLLM 取决于 K2a/U1a 是否需要通道子集 |
| 3 VMM 镜像 | 环形 KV 需要 `if (ptr>=end)` 分支和 memcpy 压缩 | Qwen3-14B **不用滑动窗口**（`use_sliding_window=false`）；PagedAttention 的块表本身就是间接寻址，环形窗口 = 改块表，无分支、无拷贝。VMM 映射粒度 2 MB ≫ 单层块 64 KB | U3a 前提检查 + 「分页税」microbench：分页（16-token 随机块 ID）vs 连续大页的 decode 时间差就是任何「线性化」技巧的收益上限 |
| 4 CDC | Pre-RoPE 缓存 + 位移 RoPE 即可在任意位置复用块 | 只有第 0 层的 K 与前文无关；**第 ≥1 层的 K/V 都依赖前面所有 token**（因果注意力），换了头部内容后复用是近似（CacheBlend/EPIC 一类，需要部分重算）。另外，把动态头部挪到提示词**末尾**就能零 kernel 改动恢复命中 | U4a 量问题有多大以及「头部挪到末尾」能找回多少；U4b 离线量近似复用的精度损失（含/不含 delta-RoPE、含/不含前 r 个 token 重算） |
| 5 Runahead | FFN 期间把 l+1 层 KV 预取进 40 MB L2 | 边界负载每层 KV 读量 ≈ 32 序列 × 4k × 4 KB = **512 MB ≫ 40 MB L2**（A100/A800 可设持久化的 L2 上限 30 MB）；同一时间 FFN 正在流式读 ~260 MB（W8）权重，会把预取冲掉；decode 已带宽受限（~73% 峰值），预取只是挪字节，不减字节 | U5a microbench：FFN 大小的权重流 + 旁路预取 + decode attention，量**总时间**而非 attention 单独时间；预期只在 KV ≤ L2 的小 batch 短上下文有收益 |
| 6 Superblock | 融合 `RMSNorm→动态量化→GEMM` 等链 | B1 是 W8A16（权重量化），**没有动态激活量化**；vLLM 0.34 已用 CUDA Graph（无逐 kernel 启动开销）+ torch.compile 融合（`fused_add_rms_norm` 等） | U6a 用 K0 剖面量「norm/rope/act + kv 写入 + kernel 间空隙」占比；U6b 量 Graph 内单个小 kernel 的固定开销，算融合的上限；Monomorphic 分桶 = vLLM 已按 batch 桶捕获 Graph，直接关闭 |

## 1. 统一流程与共同前提

1. **K0 剖面**（复用，未跑过就先跑）：`bash scripts/vllm.sh profile B1 multiturn 0.97`（另两个负载见 plan_tier1_kv.md）。给出 decode attention / GEMM / 小 kernel / 空隙的占比 = 每项的**端到端收益上限**。
2. **前提检查（U0）**：模型配置、vLLM 源码事实，几分钟，不过即关。
3. **离线上限 / microbench**：真实形状（40 Q 头 / 8 KV 头 / head_dim 128 / page 16 / bf16，hidden 5120，FFN 17408），真实文本（不用 `bench/traces` 的随机 token）。
4. **进 vLLM**：只有过门项才写补丁；`bash scripts/vllm.sh compare <CFG>` 固定倍率网格比 TPOT p50（噪声 ±10%，所以判据都 ≥ 10% 或明确的机制指标）。

端到端上限换算：边界负载下每步读 ~15 GB 权重 + ~16 GB KV，步时间 ≈ 字节 ÷ 1.4–1.5 TB/s。**KV 字节省 x → 步时间最多省 ~x/2**。

## 2. 各项实验

### U0 前提检查（所有项，~5 分钟）

`bash scripts/primitives.sh premise` → `results/primitives/premise.md`：

- Qwen3-14B `config.json`：层数、KV 头、head_dim、`use_sliding_window`、`rope_theta`、`rope_scaling` → 核对 160 KB/token；`use_sliding_window=false` 时 **U3 的生产动机不存在**（只保留 U3b 分页税数据）。
- vLLM 源码 grep：`fused_add_rms_norm`、`rotary_embedding` 与 `reshape_and_cache` 的融合情况、`cudagraph_capture_sizes`、`enable_prefix_caching` 的块哈希函数（是否与绝对位置无关只取决于前缀链）→ U4/U6 的基线事实。

### U1 BDI / 共享指数 KV 压缩（讨论稿 §1）

| 级 | 做什么 | 过门判据 |
|---|---|---|
| U1a 离线 | `primitives.sh kvcomp`：HF 前向在真实文本（4k/8k）上取 cache 里的 **K（RoPE 后，即实际存储的）和 V**，按 bf16 位域统计：每个 (16-token 块, KV 头, 通道) 组的共享基指数 + b-bit 指数差（b = 2/3/4，超界的走逃逸存全 16 bit）；对比按 token 分组（同 token 32 通道一组）。同时报有损 BFP（共享指数 + 8/6-bit 尾数）的相对误差 | 无损：**全层平均压缩后 ≤ 80% 原字节**（省 ≥ 20%），且最差层 ≤ 85%；否则只剩有损路线，归到 KV 量化一类（已有 KV8 结论），U1 关闭 |
| U1b kernel | `primitives.sh bdi`：同一 Triton decode 式归约 kernel（每行 128 通道与 q 点积）分别读 bf16 / FP8(e4m3，整数位运算解码) / BDI-12bit（8-bit 符号+尾数平面 + 4-bit 指数差平面 + 每组基指数），按**逻辑 KV 字节**算有效带宽 | BDI 比 bf16 快 ≥ 15%（理论 ≤ 25%）；同时给出 FP8 位运算解码的速度，作为对「Ampere FP8 转换瓶颈」说法的直接检验 |
| U1c vLLM | FlashInfer 后端无法直接读自定义格式，需要自写 decode kernel（与 K2b 共用 Triton 框架）；无损所以不需要精度实验 | multiturn / agent TPOT p50 ↓ ≥ 8% |

### U2 PAX 通道主序块内布局（讨论稿 §2）

| 级 | 做什么 | 过门判据 |
|---|---|---|
| U2a microbench | `primitives.sh pax`：同一批 KV 页，NHD `[P,16,H,D]` vs 通道主序 `[P,H,D,16]`；(i) 密集读全部通道（对照：应相同）(ii) 每个头只读 r ∈ {8,16,32} 个通道（SparQ 式近似打分 / 混合精度的高敏感通道）。`primitives.sh ncu pax` 读 `dram__bytes_read` | (i) 差 ≤ 5%（证明密集路径不受影响）；(ii) r ≤ 32 时通道主序快 ≥ 2× 或 DRAM 字节 ↓ ≥ 50% |
| U2b 依赖 | 只有当 K2a（Quest 召回）或一个 SparQ 式离线召回实验显示「通道子集打分」够准时才进 kernel | — |

PAX 不单独进 vLLM：它是 U1/K2 的**布局选项**，不是独立收益来源。

### U3 VMM 虚拟地址镜像环形缓冲（讨论稿 §3）

| 级 | 做什么 | 过门判据 |
|---|---|---|
| U3a 前提 | U0 中 `use_sliding_window` | false → 生产动机不存在，U3 只保留 U3b |
| U3b 分页税 | `primitives.sh pagetax`：FlashInfer decode，同样 KV，(a) page 16 + 随机块 ID (b) page 16 + 连续块 ID (c) page 256 连续（≈ 线性张量）；BS ∈ {4,16,64} × ctx ∈ {2k,8k,32k} | (a)/(c) ≥ 1.05 才说明「线性化」有可回收的收益；否则 U3 关闭 |

### U4 动态头部导致的前缀缓存失效：CDC 与位置无关复用（讨论稿 §4）

| 级 | 做什么 | 过门判据 |
|---|---|---|
| U4a 问题规模 | `primitives.sh u4serve`：B1 服务，同一负载三个变体：`agent`（原样）、`agent.hdr`（每个请求在提示词**最前面**插入 7–40 个 token 的随机头部，模拟时间戳 / request_id）、`agent.hdrtail`（同样的头部放在**最后**）；multiturn、shared_prefix 同理。固定倍率，比前缀命中率、TTFT p50/p99、prefill token 数 | `.hdr` 相对原样命中率下降 ≥ 30 个百分点，问题才算成立；`.hdrtail` 若恢复到原样 ±3 个百分点，**零 kernel 改动的方案（改提示词模板）就是 U4 的答案**，U4b/c 只在模板不可控（第三方 agent 框架）时才继续 |
| U4b 离线精度 | `primitives.sh pic`：HF 上取真实文本，头部 A（长度 a）+ 正文 C（2k–4k）+ 尾部问题。真值 = 头部 B + C + 尾部完整前向。近似 = C 的 KV 在头部 A 下算出，复用到头部 B 下：(i) 不修正位置 (ii) delta-RoPE 旋转 b−a（= 讨论稿的 Pre-RoPE 方案，数学等价）(iii) (ii) + C 的前 r ∈ {16, 64} 个 token 重算 (iv) 完全重算。比尾部 64 个位置的 logits：KL、top-1 一致率，以及每层 K/V 相对偏差 | (ii) 的 top-1 一致率 ≥ 99% 且平均 KL ≤ 0.01，才能宣称「近似无损」；否则看 (iii) 需要重算多少 token，换算成 prefill 节省 |
| U4c vLLM | 自定义 `BlockHasher`（分隔符锚定 + 块内 token 哈希）+ 注意力加载时 delta-RoPE；改动大，只有 U4a 成立、模板不可控、U4b 过门时才做 | `.hdr` 负载命中率恢复到原样的 ≥ 80%，λ\* ↑ |

### U5 Runahead 跨层 L2 预取（讨论稿 §5）

| 级 | 做什么 | 过门判据 |
|---|---|---|
| U5a microbench | `primitives.sh runahead`：一层的关键路径 = FFN 大小权重流（bf16 等字节量 ≈ W8 的 ~260 MB）→ 下一层 decode attention。变体：(A) 串行 (B) FFN 同时旁路流上跑「L2 预取」kernel（`.cg` 加载，只经 L2，取前 `min(KV, 24 MB)`）再 attention。BS ∈ {1,4,16,64} × ctx ∈ {1k,4k,16k}。量**总时间**（FFN+attention），也单独报 attention | 在 B1 的工作区（BS 16–48、ctx 2k–8k）总时间 ↓ ≥ 5%；预期：只有 KV ≤ ~24 MB（BS·ctx ≤ ~6k token）才可能有收益 |
| U5b ncu | `primitives.sh ncu runahead`：attention kernel 的 `lts__t_sector_hit_rate`、`dram__bytes_read` | 用来解释 U5a，不单独作判据 |
| U5c vLLM | 只有 U5a 过门：在 FFN 之后插一个旁路流预取（或 `cudaAccessPolicyWindow` 持久化 L2） | 低负载 TPOT p50 ↓ ≥ 5% |

### U6 寄存器常驻超块融合 + 单态分桶（讨论稿 §6）

| 级 | 做什么 | 过门判据 |
|---|---|---|
| U6a 剖面 | 读 K0 的 `kernel_summary.md`：`norm/rope/act` + `kv-cache write` + `other` 小 kernel 的 GPU 时间占比，以及 GPU 空闲（kernel 间空隙）占比 | 合计 ≥ 10% 才有融合空间 |
| U6b 上限 | `primitives.sh launchfloor`：在 CUDA Graph 里连续跑 N 个 decode 形状（BS × 5120 bf16）的小 elementwise kernel vs 1 个做同样事情的融合 kernel，得到 Graph 内每个小 kernel 的固定开销（µs）；乘以每层可合并的 kernel 数 × 40 层，对比 K0 的步时间 | 理论上限 ≥ 5% 步时间才写融合 kernel（RoPE+KV 写入+Quest 元数据更新，与 K2 合做） |
| 单态分桶 | vLLM 已按 `cudagraph_capture_sizes` 逐桶捕获 Graph，tile 形状由 Marlin/FlashInfer 的 plan 决定 | 不做实验，关闭（U0 中核对捕获尺寸列表即可） |

## 3. 顺序、GPU 时间与产出

| 顺序 | 实验 | GPU 时间 | 需要 vLLM 服务 | 产出 |
|---|---|---|---|---|
| 0 | K0 剖面（若未跑） | ~1 h | 是 | `results/vllm/B1/profile_*/kernel_summary.md` |
| 1 | U0 前提 | 5 min | 否 | `results/primitives/premise.md` |
| 2 | U1b / U2a / U3b / U5a / U6b microbench | ~30 min | 否（需要整张卡空闲更准） | `results/primitives/*.json`、`micro.md` |
| 3 | U1a（KV 压缩率）+ U4b（位置无关复用精度） | ~40 min | 否（需要停服务，HF 加载 28 GB） | `kvcomp.md`、`pic.md` |
| 4 | U4a 服务对照（3 负载 × 3 变体，固定倍率） | ~1.5 h | 是 | `results/vllm/B1/u4_*/`、打包 |
| 5 | 按判据挑过门项写 kernel / 补丁 | 视结果 | — | — |

**事先登记的预期**（写在这里，事后对照，防止事后解释）：U1a 无损约省 10–20%（可能不过门）；U2a(i) 相同、(ii) 通道主序明显更快；U3b 分页税 < 5%（关闭）；U4a `.hdr` 命中率大跌、`.hdrtail` 基本恢复；U4b (ii) 有可测偏差、需要部分重算；U5a 在工作区无收益；U6a/U6b 上限 < 5%。
若结果与预期相反，优先怀疑测量（重复 3 次、换 seed），再修改结论。

## 4. 文件

```
docs/plan_u_primitives.md          本文
scripts/primitives.sh              统一入口：premise | micro | bdi | pax | pagetax | runahead | launchfloor | kvcomp | pic | u4serve | ncu <mode> | all | pack
kernels/bench_primitives.py        U1b bdi / U2a pax / U3b pagetax / U5a runahead / U6b launchfloor（Triton + FlashInfer）
kernels/kv_compress.py             U1a：真实文本上取 K/V，bf16 位域压缩率统计（无损 BDI + 有损 BFP）
kernels/pic_reuse.py               U4b：位置无关块复用的精度（delta-RoPE、部分重算）
bench/load.py                      新增负载变体 <workload>.hdr / <workload>.hdrtail（U4a），原 5 个负载不变
tests/test_primitives.py           纯 Python 单测：负载变体、bf16 位域压缩计数参考实现
```
