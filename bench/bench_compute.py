"""E0-b: 算力/带宽实测 + "重算 vs 搬回" 代价比。

用与目标模型同形状的随机权重（无需下载模型），测：
  1. 线性层时间 t(T)：T 小 → 读权重带宽瓶颈；T 大 → 算力瓶颈（roofline 拐点）
  2. eager vs CUDA Graph：kernel launch 开销（≈ 系统调用开销 → 批量提交）
  3. decode attention 读 KV 的有效带宽
  4. prefill attention 有效算力
  5. 重算一个 KV block vs 从 CPU 搬回的代价比（单独重算 / 搭车重算）

用法: python -m bench.bench_compute --model /path/to/Qwen3-14B
"""
import argparse

import torch
import torch.nn.functional as F

from bench.common import cuda_time, save, load, env_info
from kvsim.config import get_model


class FakeModel:
    def __init__(self, m):
        dt, dev = torch.float16, "cuda"
        H, d, L = m.hidden, m.head_dim, m.n_layers
        self.m = m
        self.layers = []
        for _ in range(L):
            self.layers.append((
                torch.randn(H, (m.n_q_heads + 2 * m.n_kv_heads) * d, dtype=dt, device=dev) * 0.02,
                torch.randn(m.n_q_heads * d, H, dtype=dt, device=dev) * 0.02,
                torch.randn(H, 2 * m.intermediate, dtype=dt, device=dev) * 0.02,
                torch.randn(m.intermediate, H, dtype=dt, device=dev) * 0.02,
            ))
        self.lm_head = torch.randn(H, m.vocab, dtype=dt, device=dev) * 0.02
        self.n_bytes = sum(w.numel() * 2 for ws in self.layers for w in ws) + self.lm_head.numel() * 2
        self.n_params = self.n_bytes / 2

    def linear(self, x, logits_rows):
        qd = self.m.n_q_heads * self.m.head_dim
        I = self.m.intermediate
        for wqkv, wo, wgu, wd in self.layers:
            h = x @ wqkv
            x = x + h[:, :qd] @ wo
            g = x @ wgu
            x = x + (F.silu(g[:, :I]) * g[:, I:]) @ wd
        return x[-logits_rows:] @ self.lm_head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-14b", help="预设名或模型目录(读 config.json)")
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()
    m, bs = get_model(args.model), args.block_size
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    out = {"env": env_info(), "model": m.name}
    print(out["env"])
    fm = FakeModel(m)
    print(f"模型权重 {fm.n_bytes / 1e9:.2f} GB, 参数 {fm.n_params / 1e9:.2f} B")

    # ---------------------------------------------------------------- 1. 线性层 roofline
    print("\n[1] 线性层时间 t(T)")
    out["linear"] = []
    for T in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]:
        x = torch.randn(T, m.hidden, dtype=torch.float16, device="cuda")
        rows = min(T, 256)
        t = cuda_time(lambda: fm.linear(x, rows), iters=10 if T < 2048 else 5)
        bw = fm.n_bytes / t
        fl = 2 * fm.n_params * T / t
        out["linear"].append({"T": T, "ms": t * 1e3, "eff_GB_s": bw / 1e9, "eff_TFLOPS": fl / 1e12})
        print(f"  T={T:5d}  {t * 1e3:8.2f} ms   等效读权重 {bw / 1e9:7.1f} GB/s   等效算力 {fl / 1e12:6.1f} TFLOPS")

    # ---------------------------------------------------------------- 2. launch 开销
    print("\n[2] eager vs CUDA Graph (T=1, decode 单步)")
    x1 = torch.randn(1, m.hidden, dtype=torch.float16, device="cuda")
    t_eager = cuda_time(lambda: fm.linear(x1, 1), iters=20)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fm.linear(x1, 1)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fm.linear(x1, 1)
    t_graph = cuda_time(g.replay, iters=50)
    out["launch"] = {"eager_ms": t_eager * 1e3, "graph_ms": t_graph * 1e3,
                     "kernels_approx": 7 * m.n_layers + 1}
    print(f"  eager {t_eager * 1e3:.2f} ms   graph {t_graph * 1e3:.2f} ms   差值 {(t_eager - t_graph) * 1e3:.2f} ms")
    hbm_bw = fm.n_bytes / t_graph

    # ---------------------------------------------------------------- 3. decode attention
    print("\n[3] decode attention 读 KV 带宽（单层）")
    out["decode_attn"] = []
    kv_bws = []
    for B, ctx in [(1, 4096), (8, 2048), (32, 2048), (64, 1024), (32, 8192), (128, 2048)]:
        q = torch.randn(B, m.n_q_heads, 1, m.head_dim, dtype=torch.float16, device="cuda")
        k = torch.randn(B, m.n_kv_heads, ctx, m.head_dim, dtype=torch.float16, device="cuda")
        v = torch.randn_like(k)
        t = cuda_time(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True), iters=20)
        bw = 2 * k.numel() * 2 / t
        kv_bws.append(bw)
        out["decode_attn"].append({"B": B, "ctx": ctx, "us": t * 1e6, "GB_s": bw / 1e9})
        print(f"  B={B:4d} ctx={ctx:5d}  {t * 1e6:8.1f} us   {bw / 1e9:7.1f} GB/s")
        del q, k, v
    kv_read_bw = sorted(kv_bws)[len(kv_bws) // 2]

    # ---------------------------------------------------------------- 4. prefill attention
    print("\n[4] prefill attention 算力（单层，causal）")
    out["prefill_attn"] = []
    best = 0
    for c in [1024, 2048, 4096, 8192]:
        q = torch.randn(1, m.n_q_heads, c, m.head_dim, dtype=torch.float16, device="cuda")
        k = torch.randn(1, m.n_kv_heads, c, m.head_dim, dtype=torch.float16, device="cuda")
        v = torch.randn_like(k)
        t = cuda_time(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True), iters=10)
        fl = 4 * m.n_q_heads * m.head_dim * c * c / 2 / t
        best = max(best, fl)
        out["prefill_attn"].append({"chunk": c, "ms": t * 1e3, "TFLOPS": fl / 1e12})
        print(f"  chunk={c:5d}  {t * 1e3:7.2f} ms   {fl / 1e12:6.1f} TFLOPS")
        del q, k, v

    lin = {r["T"]: r["ms"] / 1e3 for r in out["linear"]}
    flops = 2 * fm.n_params * 8192 / lin[8192]

    # ---------------------------------------------------------------- 5. 重算 vs 搬回
    print("\n[5] 重算 KV vs 从 CPU 搬回（E0 核心问题）")
    pcie = load("pcie.json")
    h2d = pcie["calib"]["h2d_bw"] if pcie else 20e9
    lat = pcie["calib"]["copy_latency"] if pcie else 10e-6
    if not pcie:
        print("  (未找到 results/pcie.json，H2D 按 20GB/s 估算；建议先跑 bench_pcie)")
    block_bytes = m.kv_bytes_per_token * bs
    out["recompute_vs_load"] = []
    print(f"  {'blocks':>6} {'depth':>6} | {'单独重算ms':>10} {'搭车重算ms':>10} {'搬回ms':>8} | {'单独/搬回':>9} {'搭车/搬回':>9}")
    for nb in [1, 8, 64, 256]:
        T = nb * bs
        t_lin_alone = lin[min(lin, key=lambda k: abs(k - T))]        # 单独一次前向：至少读一遍权重
        t_lin_marg = 2 * fm.n_params * T / flops                     # 搭在已有 batch 上：只算边际 FLOPs
        for depth in [0, 2048, 8192]:
            q = torch.randn(1, m.n_q_heads, T, m.head_dim, dtype=torch.float16, device="cuda")
            k = torch.randn(1, m.n_kv_heads, depth + T, m.head_dim, dtype=torch.float16, device="cuda")
            v = torch.randn_like(k)
            t_attn = cuda_time(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True), iters=10) * m.n_layers
            alone, marg = t_lin_alone + t_attn, t_lin_marg + t_attn
            t_load = nb * (lat + block_bytes / h2d)
            row = {"blocks": nb, "depth": depth, "recompute_alone_ms": alone * 1e3,
                   "recompute_marginal_ms": marg * 1e3, "load_ms": t_load * 1e3,
                   "ratio_alone": alone / t_load, "ratio_marginal": marg / t_load}
            out["recompute_vs_load"].append(row)
            print(f"  {nb:6d} {depth:6d} | {alone * 1e3:10.3f} {marg * 1e3:10.3f} {t_load * 1e3:8.3f} | "
                  f"{alone / t_load:9.1f} {marg / t_load:9.1f}")
            del q, k, v

    out["calib"] = {"hbm_bw": hbm_bw, "flops": flops, "attn_flops": best, "kv_read_bw": kv_read_bw,
                    "step_overhead": max(0.0, t_eager - t_graph) + 1e-3}
    print(f"\n校准参数: { {k: f'{v:.3g}' for k, v in out['calib'].items()} }")
    print("  (step_overhead = 实测 launch 开销 + 1ms 调度器开销估计)")
    save("compute.json", out)


if __name__ == "__main__":
    main()
