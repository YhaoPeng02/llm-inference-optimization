"""E0-a: PCIe 实测 —— 带宽、双工、以及 KV block 的搬运粒度问题。

CPU 类比：
  pinned vs pageable    ≈ DMA 需要锁页内存（否则驱动先拷到 bounce buffer）
  双向同时拷            ≈ 全双工总线
  逐层小拷贝 vs 聚合    ≈ scatter-gather DMA / 批量系统调用：固定开销 vs 有效载荷

用法: python -m bench.bench_pcie --model /path/to/Qwen3-14B
"""
import argparse
import time

import torch

from bench.common import cuda_time, save, env_info
from kvsim.config import get_model

MB = 1 << 20


def bw_test(size, direction, pinned=True):
    n = size // 2
    host = torch.empty(n, dtype=torch.float16, pin_memory=pinned)
    dev = torch.empty(n, dtype=torch.float16, device="cuda")
    if direction == "h2d":
        fn = lambda: dev.copy_(host, non_blocking=pinned)
    else:
        fn = lambda: host.copy_(dev, non_blocking=pinned)
    iters = max(3, min(50, int(2e9 / size)))
    t = cuda_time(fn, iters=iters)
    return size / t


def bidir_test(size):
    n = size // 2
    h1 = torch.empty(n, dtype=torch.float16, pin_memory=True)
    h2 = torch.empty(n, dtype=torch.float16, pin_memory=True)
    d1 = torch.empty(n, dtype=torch.float16, device="cuda")
    d2 = torch.empty(n, dtype=torch.float16, device="cuda")
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    iters = 10

    def run():
        with torch.cuda.stream(s1):
            d1.copy_(h1, non_blocking=True)
        with torch.cuda.stream(s2):
            h2.copy_(d2, non_blocking=True)

    run()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        run()
    torch.cuda.synchronize()
    t = (time.perf_counter() - t0) / iters
    return 2 * size / t


def block_tests(m, bs, n_blocks=256, pool_blocks=1024):
    """比较三种 KV block 搬运方式（H2D 与 D2H 各测一遍）。"""
    chunk = bs * m.n_kv_heads * m.head_dim * m.dtype_bytes          # 每层每个 K 或 V 的字节
    n_chunks = 2 * m.n_layers
    block_bytes = chunk * n_chunks
    el_chunk = chunk // 2
    # 布局 A：block 连续（[block][layer][kv][...]）
    host = torch.empty(pool_blocks, n_chunks * el_chunk, dtype=torch.float16, pin_memory=True)
    dev = torch.empty(pool_blocks, n_chunks * el_chunk, dtype=torch.float16, device="cuda")
    # 布局 B：按层存储（[layer][kv][block][...]），一个 block 分散在 2L 处
    host_l = torch.empty(n_chunks, pool_blocks, el_chunk, dtype=torch.float16, pin_memory=True)
    dev_l = torch.empty(n_chunks, pool_blocks, el_chunk, dtype=torch.float16, device="cuda")
    staging_h = torch.empty(n_blocks, n_chunks * el_chunk, dtype=torch.float16, pin_memory=True)
    staging_d = torch.empty(n_blocks, n_chunks * el_chunk, dtype=torch.float16, device="cuda")
    idx = torch.randperm(pool_blocks)[:n_blocks]
    idx_l = idx.tolist()
    idx_d = idx.cuda()

    res = {"block_bytes": block_bytes, "chunk_bytes": chunk, "n_chunks_per_block": n_chunks,
           "n_blocks": n_blocks}

    def a_h2d():
        for i in idx_l:
            dev[i].copy_(host[i], non_blocking=True)

    def a_d2h():
        for i in idx_l:
            host[i].copy_(dev[i], non_blocking=True)

    def b_h2d():
        for i in idx_l:
            for c in range(n_chunks):
                dev_l[c, i].copy_(host_l[c, i], non_blocking=True)

    def b_d2h():
        for i in idx_l:
            for c in range(n_chunks):
                host_l[c, i].copy_(dev_l[c, i], non_blocking=True)

    def c_d2h():   # GPU 上先 gather 到连续暂存区，再一次性 D2H
        torch.index_select(dev, 0, idx_d, out=staging_d)
        staging_h.copy_(staging_d, non_blocking=True)

    def c_h2d():   # 一次性 H2D 到暂存区，再在 GPU 上 scatter
        staging_d.copy_(staging_h, non_blocking=True)
        dev.index_copy_(0, idx_d, staging_d)

    for name, fn, iters in [("A_contig_block_h2d", a_h2d, 5), ("A_contig_block_d2h", a_d2h, 5),
                            ("B_per_layer_h2d", b_h2d, 2), ("B_per_layer_d2h", b_d2h, 2),
                            ("C_gather_batch_h2d", c_h2d, 10), ("C_gather_batch_d2h", c_d2h, 10)]:
        t = cuda_time(fn, iters=iters, warmup=1)
        res[name] = {"per_block_us": t / n_blocks * 1e6, "GB_s": block_bytes * n_blocks / t / 1e9}
        print(f"  {name:22s} 每 block {t / n_blocks * 1e6:8.1f} us   有效带宽 {res[name]['GB_s']:6.2f} GB/s")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-14b", help="预设名或模型目录(读 config.json)")
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()
    m = get_model(args.model)
    out = {"env": env_info(), "model": m.name}
    print(out["env"])

    print("\n[1] 连续拷贝带宽 (pinned)")
    sizes = [64 * 1024, 256 * 1024, 1 * MB, 4 * MB, 16 * MB, 64 * MB, 256 * MB]
    out["contig"] = []
    for s in sizes:
        h, d = bw_test(s, "h2d"), bw_test(s, "d2h")
        out["contig"].append({"bytes": s, "h2d_GB_s": h / 1e9, "d2h_GB_s": d / 1e9})
        print(f"  {s / MB:8.2f} MB   H2D {h / 1e9:6.2f} GB/s   D2H {d / 1e9:6.2f} GB/s")

    print("\n[2] pageable vs pinned (64MB)")
    out["pageable_h2d_GB_s"] = bw_test(64 * MB, "h2d", pinned=False) / 1e9
    out["pageable_d2h_GB_s"] = bw_test(64 * MB, "d2h", pinned=False) / 1e9
    print(f"  pageable H2D {out['pageable_h2d_GB_s']:.2f} GB/s   D2H {out['pageable_d2h_GB_s']:.2f} GB/s")

    print("\n[3] 双向同时拷贝 (256MB 每方向)")
    agg = bidir_test(256 * MB)
    h2d, d2h = out["contig"][-1]["h2d_GB_s"] * 1e9, out["contig"][-1]["d2h_GB_s"] * 1e9
    out["bidir_agg_GB_s"] = agg / 1e9
    duplex = agg > 1.5 * min(h2d, d2h)
    print(f"  聚合 {agg / 1e9:.2f} GB/s  (单向 H2D {h2d / 1e9:.2f}, D2H {d2h / 1e9:.2f}) → duplex={duplex}")

    print(f"\n[4] KV block 搬运粒度 (bs={args.block_size})")
    blk = block_tests(m, args.block_size)
    out["block"] = blk
    a = blk["A_contig_block_h2d"]["per_block_us"] * 1e-6
    copy_latency = max(0.0, a - blk["block_bytes"] / h2d)

    out["calib"] = {"h2d_bw": h2d, "d2h_bw": d2h, "duplex": bool(duplex), "copy_latency": copy_latency}
    print(f"\n校准参数: {out['calib']}")
    save("pcie.json", out)


if __name__ == "__main__":
    main()
