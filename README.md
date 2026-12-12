# LLM 推理优化实验 / LLM Inference Optimization

按硬件平台分文件夹，记录在不同 GPU 上对 LLM 在线推理（vLLM）所做的优化实验。
Experiments on LLM serving optimization, organized by GPU platform.

## 目录 / Layout

| 文件夹 | 硬件 | 状态 | 说明 |
|---|---|---|---|
| [`A800/`](A800) | 1× NVIDIA A800-SXM4-80GB | 已完成 | Qwen3-14B + vLLM 0.34.0，80 GB 显存下 KV 容量不是瓶颈 |

后续其他硬件（如 RTX 4090）的实验将以同样结构放入各自的同级文件夹。

## A800/ 采用的方法

核心思路：把经典 CPU / 操作系统优化思想转化为可证伪的实验，在真实服务栈上验证哪些能迁移到 LLM 推理。
指标为 λ\*：满足 SLO（P99 TTFT ≤ 2 s、P99 TPOT ≤ 50 ms）的最高请求速率。正负结果均记录并解释机理。

| 子文件夹 | 采用的方法 |
|---|---|
| `A800/kvsim/` | KV 管理与批处理的离散事件模拟器（纯 Python），用于容量相关策略（代价感知淘汰、CPU offload、gang 调度）的评估 |
| `A800/bench/` | 压测与 λ\* 自动搜索（开环到达 + 闭环会话追问）；五类合成负载与真实 ShareGPT；PCIe / roofline 等硬件微基准 |
| `A800/vllm_patches/` | vLLM 调度器插件（`--scheduler-cls`）：slack/EDF prefill 预算、SJF/LPT 准入顺序、缓存亲和窗口 |
| `A800/kernels/` | Triton / FlashInfer 微基准与离线分析：L2 runahead 预取、superblock 融合、BDI KV 压缩、位置无关 KV 复用、稀疏召回，以及 nsys 内核分类 |
| `A800/configs/vllm/` | 每个配置一个 vLLM 参数文件：B0 默认、B1 调优基线（FP8 权重 + FlashInfer + 2048 步预算）、EAGLE-3 / n-gram / 异步调度等变体 |
| `A800/experiments/` | 模拟器实验矩阵（各轮次与 slack 预算） |
| `A800/scripts/` | 入口脚本：`vllm.sh`（启动 / λ\* 搜索 / 扫描 / 精度 / nsys 剖析）、`kernels.sh`、`primitives.sh`、`start.sh` |
| `A800/tests/` | 单元测试：模拟器不变量、插件（对 fake vLLM）、分析代码 |
| `A800/docs/` | 各轮计划与结果（中文），`RESULTS_SUMMARY.md` 为英文总结 |
| `A800/measurements/` | 精选实测结果：汇总、逐探测 JSONL、CSV、nsys 统计 |

主要结论（详见 [`A800/README.md`](A800/README.md) 与 [`A800/docs/RESULTS_SUMMARY.md`](A800/docs/RESULTS_SUMMARY.md)）：

- 调优基线（FP8 权重 + FlashInfer + 2048 步预算）相对默认 vLLM，4/5 负载 λ\* 提升 31%–50%。
- 投机解码节流（类比分支预测器）：EAGLE-3 按批大小取草稿长度 3/1/1，低负载 TPOT 中位数 −35%。
- 异步提交（类比 `io_uring`）：关闭会使 TPOT 中位数上升 10%–21%。
- 调度类启发式（EDF/slack、SJF、亲和）在 SLO 边界无收益；内核级思想（预取、融合、压缩）在 `sm_80` 上未见收益。

## License

[MIT](LICENSE)
