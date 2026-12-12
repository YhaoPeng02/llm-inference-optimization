# KV 管理 × 批次管理：从 CPU/OS 到 LLM 推理的范式迁移验证

## 0. 目标

验证四项 CPU/OS 技术迁移到 LLM 推理的 KV 管理与批次管理后的效果，以及它们之间的**耦合效应**：

| CPU/OS 技术 | 迁移对象 | 核心假设 |
|---|---|---|
| GreedyDual-Size（代价感知替换） | KV block 淘汰 | 淘汰应看"找回它要花多少代价"，而不只是"多久没用" |
| 预取（Prefetching） | CPU→GPU 的 KV 搬运 | 调度器知道等待队列 = 知道未来访问序列 |
| Write-through / Write-back | GPU→CPU 的 KV 备份 | KV block 写满即只读 → 一致性免费，写穿成本只有带宽 |
| 组调度（Gang Scheduling） | 并行采样 / 多分支请求 | 组内成员互相依赖，部分运行会浪费 KV 与算力 |

## 1. 架构

```
请求接口 → 调度 → [P/D 分离: 本期不做，预留为"远端存储层"]
                        │
     ┌──────── 批次管理 (Scheduler) ─────────┐     ┌──────── KV 管理 (KVManager) ────────┐
     │ continuous batching + chunked prefill │     │ 前缀树(链式哈希) + 引用计数 + COW     │
     │ 组调度: 成组准入 / fork / 成组抢占      │──▶ │ 淘汰: LRU / GDS / GDSF (+未来提示)    │
     │ 抢占: 最晚到达者优先牺牲                │     │ 分层: GPU ↔ CPU (CopyEngine 模拟 PCIe)│
     │ 未来信息: 等待队列前 K 个              │◀── │ 写策略: none / WB / WT / 释放时刷写   │
     └───────────────────────────────────────┘     │ 预取: 等待队列 → H2D 后台搬运         │
                        │                          └──────────────────────────────────────┘
                  worker（本期：代价模型；下期：真实模型前向）
```

接口（对应 OS 的 `madvise` / `mlock`）：

- Scheduler → KV：`plan_need(req)`、`admit(req)`、`release(req)`、`set_hints(hashes)`（≈ `MADV_WILLNEED`）、`prefetch(blocks)`
- KV → Scheduler：`can_allocate(n)`、load 完成回调（请求从 LOADING → PREFILL）

## 2. KV block 状态机

```
               写满(register)              WT/刷写完成
  [私有槽位] ───────────▶ [GPU·脏] ──────────────────▶ [GPU+CPU·干净]
                              │                              │ 淘汰(零代价)
                  淘汰 ┌──────┴──────┐                       ▼
             tier=none │             │ tier≠none         [仅CPU] ──预取/按需──▶ [加载中] ──▶ [GPU+CPU·干净]
                       ▼             ▼ (同步写回: 计入停顿)     │
                    [删除]       [仅CPU]                       ▼ CPU LRU 淘汰
                (以后只能重算)                               [删除]
```

不变量（`KVManager.check()` 每步校验）：

1. `free + Σ(on_gpu 或 loading 的 block) + Σ(请求私有槽位) == GPU 总槽位`
2. 引用计数 == 活跃请求对该 block 的引用数
3. **前缀闭包**：GPU 上的 block，其父 block 也在 GPU 上（或正在加载） → 只能淘汰"GPU 叶子"
4. `n_cached` == GPU 上 ref=0 的 block 数（可回收量）

## 3. 四项技术的具体设计

### 3.1 GreedyDual-Size
- `H(b) = L + freq(b) × cost(b) / size(b)`；淘汰 H 最小者，并令 `L = H(victim)`（老化）
- size 恒为 1 block；`cost` 是关键：
  - 有 CPU 副本（干净）：`cost = H2D 时间`
  - 无副本且 tier=none：`cost = 重算时间(depth)`（越深的 block attention 越贵）
  - 无副本且有 CPU 层：`cost = D2H + H2D`（先同步写回再取回）
- `GDS` = freq 恒 1；`GDSF` = freq 为命中次数 + 1
- 未来提示（`future_hint`）：等待队列前 K 个请求要用的 block 在淘汰时被跳过（≈ Belady 方向的修正）

### 3.2 预取
- 每步扫描等待队列前 `prefetch_depth` 个请求，把它们在 CPU 上的前缀 block 后台搬回 GPU
- 只使用空闲槽位（可选：允许挤掉干净 block）
- 指标：issued / used / late（用时仍在路上）/ wasted（用前被淘汰 = 预取污染）

### 3.3 写策略
| tier | 行为 | CPU 类比 |
|---|---|---|
| `none` | 无 CPU 层，淘汰即丢弃，以后重算 | 无 swap，丢页 |
| `writeback` | 淘汰脏 block 时**同步**拷到 CPU（停顿计入 step 时间） | 写回缓存 |
| `writethrough` | block 一写满就**后台**拷到 CPU | 写穿缓存 |
| `flush_on_release` | 请求释放 block（ref→0）时后台拷 | Linux 后台刷脏页线程 / 选择性写穿 |

后三者在 block 仍脏时被淘汰都会退化为同步写回。

### 3.4 组调度
- 关闭：组内 n 个成员作为独立请求排队（vLLM V1 行为：靠前缀缓存去重，但同时 prefill 会重复计算）
- 开启：
  - **成组准入**：组内所有成员需求之和满足才准入（all-or-nothing）
  - **fork**：首次准入时只有 leader 做 prefill，完成后 follower 引用同一批 block（COW，只复制尾部未满 block）
  - **成组抢占**：牺牲单位是整组
- 指标：组完成延迟（最后一个成员完成时间 − 到达时间）、冗余计算 token

## 4. 代价模型（由 4090 实测校准）

```
step_time = overhead
          + max(权重字节/HBM带宽, 2·P·N_tokens/FLOPS)         # 线性层：带宽或算力瓶颈
          + Σ_decode ctx·kv_bytes / kv_read_bw                 # decode attention：读 KV
          + Σ_prefill 4·L·Hq·d·chunk·(start+chunk/2) / attn_FLOPS
H2D(block) = copy_latency + block_bytes / h2d_bw
重算(block@depth) = 2·P·bs/FLOPS + prefill_attn(bs, depth·bs)
```

`bench/` 下脚本实测 `hbm_bw / flops / attn_flops / kv_read_bw / h2d_bw / d2h_bw / duplex / copy_latency`，写入 `results/*.json`，模拟器用 `--calib results` 加载。

## 5. 实验矩阵

| 编号 | 问题 | 负载 | 变量 |
|---|---|---|---|
| E0 | 重算 vs 搬回，代价比是多少？ | GPU 实测 | block 大小、深度、批量 |
| E1 | 代价感知淘汰是否优于 LRU？ | shared_prefix（热点系统提示 + 一次性长文档） | evict × gpu_kv × tier |
| E2 | 写穿/写回/后台刷写的取舍 | multiturn | tier × gpu_kv |
| E3 | 预取的覆盖率/及时性/污染 | multiturn（有排队） | prefetch × depth × hint |
| E4 | 组调度的收益 | gang | gang on/off × gpu_kv |
| E5 | 耦合效应 | mixed | evict × tier × prefetch × gang |

## 6. CPU 类比失效之处（重点观察）

- KV 完全可由 token 重建 → 全是"干净页"，但 GQA 下重算比搬回贵约 50 倍 → 依然值得写穿
- KV 只追加、写满不变 → 写穿无需一致性协议
- 调度器知道未来 → 预取可以近乎完美，瓶颈转为"预取距离 vs 显存占用"
- GPU 上 block 按层存储 → 一个 block 的搬运 = 2×层数 次小拷贝（scatter-gather），DMA 粒度问题比 CPU 页更严重（E0 中测量）

## 7. 硬件方案：A800 80G（2026-11-26 起）

| | RTX 4090 48G（原方案） | **A800 80G（现方案）** | 对实验的影响 |
|---|---|---|---|
| HBM 带宽 | ~1.0 TB/s | **~2.0 TB/s** | decode 更快 → 每步 CPU 调度开销占比更高 |
| FP16 Tensor | 165 T（fp32 累加） | **312 T** | 重算更便宜 |
| PCIe | Gen4 x16 ~25GB/s | **Gen4 x16 ~25GB/s（不变）** | 搬回代价不变 → **"重算/搬回"比值约减半** |
| 显存 | 48 GB | **80 GB** | 主力模型从 7B 换成 **14B**（权重 29GB，KV 余量 ~46GB ≈ 240k token） |
| 内存 / vCPU | 58 GB / 14 | **120 GB / 30** | CPU 层可到 ~88GB（14B 约 460k token）；模拟并行度翻倍 |

设计调整：

1. **主力模型 14B**：每 token KV 192KB（7B 的 3.4 倍，48 层 × 8 KV head）。每个 block 3MB，按层存储时被切成 96 段 32KB → 搬运粒度问题比 7B 更严重（E0-a 重点看）。
2. **KV 容量按 token 计**（`gpu_kv_tokens` / `cpu_kv_tokens`），让 7B/14B、4090/A800 的结果可以直接对比。
3. **新增 E6 跨硬件实验**：同一负载、同一策略，在 {4090, A800} × {7B, 14B} 四种组合下比较。
   核心假设：A800 上算力/带宽翻倍而 PCIe 不变，"重算 vs 搬回"的天平向重算倾斜，
   CPU 层与写穿的收益应比在 4090 上小，而 CPU 调度开销（step_overhead）的占比变大。
   这正是"同一思想、不同硬件 → 不同最优解"的直接验证。
4. 4090 的参数保留为预设（`HW_PRESETS["4090"]`），A800 实测后用 `--calib` 覆盖 A800 预设。
