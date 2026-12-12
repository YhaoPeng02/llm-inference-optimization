"""代价模型：step 时间、block 搬运时间、block 重算时间。"""
import json
import os

from .config import HardwareSpec, ModelSpec


class CostModel:
    def __init__(self, model: ModelSpec, hw: HardwareSpec, block_size: int,
                 overlap: bool = False, kv_layout: str = "gathered"):
        self.m = model
        self.hw = hw
        self.bs = block_size
        self.overlap = overlap
        self.block_bytes = model.kv_bytes_per_token * block_size
        if kv_layout not in ("gathered", "layered"):
            raise ValueError(kv_layout)
        # 按层存储：一个 block = 2 × 层数 个小段，每段一次 DMA
        self.copy_fixed = hw.copy_latency + (2 * model.n_layers * hw.seg_latency if kv_layout == "layered" else 0.0)
        # 每个 query token 每个 key 的 attention FLOPs（QK^T + PV）
        self._attn_coef = 4 * model.n_layers * model.n_q_heads * model.head_dim

    def linear_time(self, n_tokens: int) -> float:
        if n_tokens <= 0:
            return 0.0
        return max(self.m.weight_bytes / self.hw.hbm_bw,
                   2 * self.m.n_params * n_tokens / self.hw.flops)

    def decode_attn_time(self, kv_tokens: int) -> float:
        return kv_tokens * self.m.kv_bytes_per_token / self.hw.kv_read_bw

    def prefill_attn_time(self, chunk: int, start: int) -> float:
        return self._attn_coef * chunk * (start + chunk / 2) / self.hw.attn_flops

    def knee_tokens(self) -> float:
        """roofline 拐点：线性层读权重时间 = 计算时间 时的 token 数（低于它多放 token 几乎免费）。"""
        return self.m.weight_bytes * self.hw.flops / (2 * self.m.n_params * self.hw.hbm_bw)

    def gpu_time(self, n_tok: int, decode_ctx: int, prefills) -> float:
        """一步的纯 GPU 时间（不含 CPU 开销）。n_tok：线性层处理的 token 数（含 CUDA Graph 补齐）。"""
        if n_tok <= 0:
            return 0.0
        g = self.linear_time(n_tok) + self.decode_attn_time(decode_ctx)
        for c, s in prefills:
            g += self.prefill_attn_time(c, s)
        return g

    def step_time(self, n_decode: int, decode_ctx: int, prefills) -> float:
        n_tok = n_decode + sum(c for c, _ in prefills)
        if n_tok == 0:
            return 0.0
        g = self.gpu_time(n_tok, decode_ctx, prefills)
        # 串行：CPU 准备完才发起 GPU；重叠：CPU 准备下一步与 GPU 执行本步并行
        return max(self.hw.step_overhead, g) if self.overlap else self.hw.step_overhead + g

    def h2d_block_time(self) -> float:
        return self.copy_fixed + self.block_bytes / self.hw.h2d_bw

    def d2h_block_time(self) -> float:
        return self.copy_fixed + self.block_bytes / self.hw.d2h_bw

    def recompute_block_time(self, depth: int) -> float:
        """边际重算一个 block 的时间（按算力瓶颈计）。"""
        return (2 * self.m.n_params * self.bs / self.hw.flops
                + self.prefill_attn_time(self.bs, depth * self.bs))


def load_calibration(hw: HardwareSpec, calib_dir: str) -> HardwareSpec:
    """用 bench/ 输出的 pcie.json / compute.json 覆盖硬件参数。"""
    for name in ("pcie.json", "compute.json"):
        path = os.path.join(calib_dir, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for k, v in data.get("calib", {}).items():
            if hasattr(hw, k):
                setattr(hw, k, v)
        # 按层存储的每段固定开销：(按层 - 连续) / 段数
        blk = data.get("block")
        if blk and "B_per_layer_h2d" in blk and "A_contig_block_h2d" in blk:
            seg = (blk["B_per_layer_h2d"]["per_block_us"] - blk["A_contig_block_h2d"]["per_block_us"])                 / blk["n_chunks_per_block"] * 1e-6
            if seg > 0:
                hw.seg_latency = seg
    return hw
