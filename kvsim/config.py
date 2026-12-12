"""配置：模型规格、硬件参数、KV 管理与调度策略。"""
import json
import os
from dataclasses import dataclass, field


@dataclass
class ModelSpec:
    name: str = "qwen2.5-7b"
    n_params: float = 7.6e9
    n_layers: int = 28
    hidden: int = 3584
    n_q_heads: int = 28
    n_kv_heads: int = 4
    head_dim: int = 128
    intermediate: int = 18944
    vocab: int = 152064
    dtype_bytes: int = 2

    @property
    def weight_bytes(self) -> float:
        return self.n_params * self.dtype_bytes

    @property
    def kv_bytes_per_token(self) -> int:
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.dtype_bytes

    @classmethod
    def from_hf(cls, path: str) -> "ModelSpec":
        """从 HuggingFace 模型目录的 config.json 读取结构（Qwen2/Qwen3/Llama 系通用）。"""
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            c = json.load(f)
        H, L = c["hidden_size"], c["num_hidden_layers"]
        nq = c["num_attention_heads"]
        nkv = c.get("num_key_value_heads", nq)
        hd = c.get("head_dim") or H // nq
        inter, vocab = c["intermediate_size"], c["vocab_size"]
        per_layer = H * (nq + 2 * nkv) * hd + nq * hd * H + 3 * H * inter
        emb = vocab * H * (1 if c.get("tie_word_embeddings") else 2)
        return cls(name=os.path.basename(os.path.normpath(path)), n_params=L * per_layer + emb,
                   n_layers=L, hidden=H, n_q_heads=nq, n_kv_heads=nkv, head_dim=hd,
                   intermediate=inter, vocab=vocab, dtype_bytes=2)


MODELS = {
    "7b": ModelSpec(),
    "1.5b": ModelSpec(name="qwen2.5-1.5b", n_params=1.54e9, n_layers=28, hidden=1536,
                      n_q_heads=12, n_kv_heads=2, head_dim=128, intermediate=8960),
    # A800 主力：权重 29GB，KV 每 token 192KB（7B 的 3.4 倍）
    "14b": ModelSpec(name="qwen2.5-14b", n_params=14.7e9, n_layers=48, hidden=5120,
                     n_q_heads=40, n_kv_heads=8, head_dim=128, intermediate=13824),
    # 服务器数据盘上的真实模型；KV 每 token 160KB（40 层 × 8 KV head × 128）
    "qwen3-14b": ModelSpec(name="Qwen3-14B", n_params=14.8e9, n_layers=40, hidden=5120,
                           n_q_heads=40, n_kv_heads=8, head_dim=128, intermediate=17408, vocab=151936),
}


def get_model(name_or_path: str) -> ModelSpec:
    """预设名，或含 config.json 的模型目录。"""
    if name_or_path in MODELS:
        return MODELS[name_or_path]
    if os.path.isfile(os.path.join(name_or_path, "config.json")):
        return ModelSpec.from_hf(name_or_path)
    raise ValueError(f"未知模型 {name_or_path}：既不是预设 {list(MODELS)}，也不是含 config.json 的目录")


@dataclass
class HardwareSpec:
    """默认值是 4090 的粗略估计；跑完 bench/ 后用实测值覆盖。"""
    hbm_bw: float = 800e9        # 线性层读权重的有效带宽 B/s
    flops: float = 1.2e14        # 线性层有效 fp16 算力
    attn_flops: float = 0.8e14   # prefill attention 有效算力
    kv_read_bw: float = 700e9    # decode attention 读 KV 的有效带宽
    h2d_bw: float = 20e9
    d2h_bw: float = 20e9
    duplex: bool = True          # H2D 与 D2H 能否同时满速
    copy_latency: float = 10e-6  # 每个 block 一次 DMA 的固定开销
    step_overhead: float = 2e-3  # 每步 CPU 调度 + kernel launch 开销
    graph_overhead: float = 1.3e-3   # 用 CUDA Graph 发起一步 decode 的开销（第一轮合成模型实测 ≈1.26ms）
    sched_overhead: float = 0.0      # 每次调度的固定 CPU 开销（多步调度可摊薄；0 = 已含在 step_overhead 里）
    per_req_overhead: float = 0.0    # 每次调度每个活跃请求的 CPU 开销（组批、构造输入、采样后处理）
    seg_latency: float = 14e-6   # KV 按层存储时，每个小段(每层 K 或 V)一次 DMA 的额外固定开销（A800 实测 ≈14µs）


# 未实测时的硬件预设（有效值≈峰值×利用率）；bench/ 实测后用 --calib 覆盖
HW_PRESETS = {
    # RTX 4090 48G：HBM 1.0TB/s，fp16 tensor(fp32 累加) 165T，PCIe Gen4 x16
    "4090": HardwareSpec(),
    # A800 80G：HBM2e ~2.0TB/s，fp16 tensor 312T，PCIe Gen4 x16（与 4090 相同！）
    "a800": HardwareSpec(hbm_bw=1.6e12, flops=2.0e14, attn_flops=1.5e14, kv_read_bw=1.4e12,
                         h2d_bw=22e9, d2h_bw=22e9, duplex=True, copy_latency=10e-6,
                         step_overhead=2e-3),
}


@dataclass
class KVConfig:
    block_size: int = 16
    gpu_kv_gb: float = 8.0
    cpu_kv_gb: float = 40.0
    # 若设置则按 token 数定容量（跨模型对比时用），覆盖上面的 GB 设置
    gpu_kv_tokens: int = 0
    cpu_kv_tokens: int = 0
    # none | writeback | writethrough | flush_on_release
    # | selective_wt（只写"预期会复用"的 block） | adaptive（按 CPU 层压力在写穿/选择性写穿间切换）
    tier: str = "none"
    evict: str = "lru"            # lru | gds | gdsf | bottleneck（代价 = 资源时间 × 资源繁忙度，带频率）
    future_hint: bool = False     # 淘汰时保护等待队列即将使用的 block
    prefetch: bool = False
    prefetch_depth: int = 8       # 向前看多少个等待中的请求
    prefetch_evict_clean: bool = False  # 预取是否可以挤掉干净 block
    watermark: float = 0.01       # 准入时保留的空闲比例
    prefetch_throttle: bool = False   # 按预取准确率反馈调节预取深度（feedback-directed prefetching）
    prefetch_lead: float = 0.0    # 请求到达前多少秒调度器就能得知（提前通知/会话感知预取）；0 = 不知道
    kv_layout: str = "gathered"   # gathered（聚合后一次 DMA）| layered（按层存储，每层一次小 DMA）
    copy_prio: str = "demand"     # 共享总线上：demand（按需 H2D > 写 > 预取）| fair（读写交替）
    adaptive_hi: float = 0.3      # adaptive：CPU 层淘汰/写入比 > hi → 切到选择性写穿
    adaptive_lo: float = 0.05     # adaptive：< lo → 切回写穿
    # ---- 第三轮 B 线
    # tier 另可取 exclusive（排他式：淘汰时才写、取回后 CPU 副本作废）| auto（CPU/GPU 容量比 ≥ auto_ratio 用写穿，否则排他式）
    auto_ratio: float = 2.0
    bg_writeback: bool = False    # 后台回写（kswapd）：可回收的干净槽位低于水位时提前把 LRU 尾部脏 block 写到 CPU
    bg_low: float = 0.05          # 低水位（占 GPU 槽位比例）：低于它开始后台回写
    bg_high: float = 0.10         # 高水位：写到这里停
    bg_inflight: int = 256        # 后台写最大在途 block 数
    reload: str = "always"        # always（CPU 命中一律搬回）| dynamic（按瓶颈资源比较搬回 vs 重算）
    util_tau: float = 1.0         # GPU/PCIe 利用率滑动平均的时间常数(秒)
    # ---- 第四轮 D 线（KV 管理）
    miss_trace: bool = False      # 记录准入访问序列，结束时做缺失分类（首次/并发/容量/策略，后两者对照 Belady OPT）


@dataclass
class SchedConfig:
    max_batch_tokens: int = 2048  # 每步 token 预算（chunked prefill 的"时间片"）
    max_running: int = 256
    gang: bool = False
    overlap: bool = False         # CPU 调度/发起与 GPU 计算流水线重叠：step = max(overhead, gpu)
    queue: str = "fcfs"           # fcfs（队头阻塞）| skip（可越过队头）| srpt（剩余 prefill 最短优先）| affinity（GPU 命中多者优先）
    victim: str = "latest"        # 抢占牺牲者：latest（最晚到达）| cheapest（每释放一个 block 的恢复代价最低）
    starve_s: float = 30.0        # 非 fcfs 策略的饥饿保护：等待超过此时间的单位按 FCFS 严格优先
    window: int = 64              # 非 fcfs 策略每步考察的等待队列长度
    # ---- 第三轮 A 线
    multi_step: int = 1           # 一次调度连续跑 N 步 decode（内部步不准入、不做 prefill，只付发起开销）
    graph_bucket: int = 0         # >0：纯 decode 步用 CUDA Graph，batch 按此粒度补齐；0 = 不用
    graph_max: int = 512          # 捕获的最大 batch
    budget: str = "fixed"         # fixed（max_batch_tokens）| knee（roofline 拐点 × knee_mult）| slo（步时间 ≤ slo_frac × TPOT SLO）
    #                               | slack（第六轮：步时间 ≤ slo_frac × 运行中 decode 的最小 TPOT 余量，类比 EDF / slack stealing）
    slack_oracle: bool = False    # slack：True = 已知每个请求剩余输出长度（上界）；False = 只用已攒下的余量（可实现）
    knee_mult: float = 2.0
    slo_frac: float = 0.8
    min_prefill: int = 64         # knee/slo 下每步至少给 prefill 的 token（防止饿死）
    aging: float = 0.0            # srpt 老化：每等待 1 秒等效剩余 prefill 减少多少 token
    demote_after: float = 0.0     # 过载降级：从未准入且等待超过此秒数的请求降到队尾（不丢弃，仍会被服务）；0 = 不降级
    preempt_mode: str = "recompute"   # recompute（释放后按缓存/重算恢复）| swap（抢占时把 block 写到 CPU）


@dataclass
class SimConfig:
    model: ModelSpec = field(default_factory=ModelSpec)
    hw: HardwareSpec = field(default_factory=HardwareSpec)
    kv: KVConfig = field(default_factory=KVConfig)
    sched: SchedConfig = field(default_factory=SchedConfig)
    max_time: float = 3600.0
    max_wall: float = 0.0         # 单次模拟的墙钟时间上限(秒)，0 = 不限；超出记为 timeout（过载探测用）
    check_invariants: bool = False
    slo_ttft: float = 2.0         # SLO：首 token 延迟
    slo_tpot: float = 0.1         # SLO：平均每输出 token 时间
