"""Decode-attention microbenchmarks on Qwen3-14B shapes with FlashInfer (docs/plan_tier1_kv.md K3a / K4a).

  roofline  dense paged decode, BS x context sweep -> effective KV read bandwidth (ceiling for K2/K5a)
  cascade   K3a: N queries sharing a prefix. Baseline BatchDecodeWithPagedKVCacheWrapper (prefix read N times)
            vs MultiLevelCascadeAttentionWrapper (prefix read once per group, merged with merge_state).
  l2        K4a: identical pages, only (a) batch order of prefix-sharing requests (grouped vs interleaved) and
            (b) physical page ids of private contexts (contiguous vs random) change.

  python -m kernels.bench_decode_attn roofline
  python -m kernels.bench_decode_attn cascade --groups 8 --n 8 --prefix 2048 --suffix 512
  python -m kernels.bench_decode_attn l2 --groups 8 --n 8 --prefix 2048 --suffix 256
Run under ncu via scripts/kernels.sh ncu <mode> to read L2 hit rate / DRAM bytes.
"""
import argparse
import json
import random
from pathlib import Path

import torch

H_Q, H_KV, D, PAGE = 40, 8, 128, 16       # Qwen3-14B
DT = torch.bfloat16
TENSOR_CORES = True
KV_BYTES_PER_TOKEN_LAYER = H_KV * D * 2 * 2   # K+V, bf16, one layer


def _fi():
    try:
        import flashinfer
        return flashinfer
    except ImportError:
        raise SystemExit('flashinfer not installed (it ships with vLLM; run inside the vLLM venv)')


def time_ms(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


def workspace():
    return torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device='cuda')


def kv_pool(num_pages):
    return torch.randn(num_pages, 2, PAGE, H_KV, D, dtype=DT, device='cuda')


def pages_for(tokens):
    return (tokens + PAGE - 1) // PAGE


def last_len(tokens):
    return tokens - (pages_for(tokens) - 1) * PAGE


def decode_wrapper(page_lists, lens):
    fi = _fi()
    # GQA group 40/8 = 5 has no dedicated CUDA-core decode kernel; vLLM's FlashInfer backend uses the
    # tensor-core path for such group sizes, so mirror that by default
    w = fi.BatchDecodeWithPagedKVCacheWrapper(workspace(), 'NHD', use_tensor_cores=TENSOR_CORES)
    indptr = torch.tensor([0] + [sum(len(p) for p in page_lists[:i + 1]) for i in range(len(page_lists))],
                          dtype=torch.int32, device='cuda')
    indices = torch.tensor([x for p in page_lists for x in p], dtype=torch.int32, device='cuda')
    last = torch.tensor([last_len(n) for n in lens], dtype=torch.int32, device='cuda')
    w.plan(indptr, indices, last, H_Q, H_KV, D, PAGE, q_data_type=DT, kv_data_type=DT)
    return w


# ---------------------------------------------------------------- roofline
def run_roofline(a):
    rows = []
    for ctx in a.contexts:
        for bs in a.batch:
            np_ = pages_for(ctx)
            kv = kv_pool(bs * np_)
            pl = [list(range(i * np_, (i + 1) * np_)) for i in range(bs)]
            w = decode_wrapper(pl, [ctx] * bs)
            q = torch.randn(bs, H_Q, D, dtype=DT, device='cuda')
            ms = time_ms(lambda: w.run(q, kv))
            gb = bs * ctx * KV_BYTES_PER_TOKEN_LAYER / 1e9
            rows.append(dict(ctx=ctx, bs=bs, ms=ms, kv_gb=gb, gbps=gb / ms * 1e3))
            print(f'ctx {ctx:6d} bs {bs:3d}: {ms * 1e3:8.1f} us  {gb / ms * 1e3:7.0f} GB/s', flush=True)
            del kv
    return rows


# ---------------------------------------------------------------- cascade (K3a)
def shared_layout(groups, n, prefix, suffix):
    """Prefix pages shared within a group; suffix pages private. Returns (kv, prefix_pages[g], suffix_pages[r])."""
    pp, sp = pages_for(prefix), pages_for(suffix)
    assert prefix % PAGE == 0, 'prefix must be a multiple of the page size (level-0 pages must be full)'
    total = groups * pp + groups * n * sp
    kv = kv_pool(total)
    prefix_pages = [list(range(g * pp, (g + 1) * pp)) for g in range(groups)]
    base = groups * pp
    suffix_pages = [list(range(base + r * sp, base + (r + 1) * sp)) for r in range(groups * n)]
    return kv, prefix_pages, suffix_pages


def run_cascade(a):
    fi = _fi()
    G, n, P, S = a.groups, a.n, a.prefix, a.suffix
    kv, prefix_pages, suffix_pages = shared_layout(G, n, P, S)
    N = G * n
    q = torch.randn(N, H_Q, D, dtype=DT, device='cuda')
    # baseline: every request's page list = its group's prefix + its own suffix
    pl = [prefix_pages[r // n] + suffix_pages[r] for r in range(N)]
    base = decode_wrapper(pl, [P + S] * N)
    t_base = time_ms(lambda: base.run(q, kv))
    out_base = base.run(q, kv)

    w = fi.MultiLevelCascadeAttentionWrapper(2, workspace(), 'NHD')
    i32 = dict(dtype=torch.int32, device='cuda')
    qo0 = torch.arange(0, N + 1, n, **i32)                       # one "request" per group with n queries
    kv0_indptr = torch.tensor([g * len(prefix_pages[0]) for g in range(G + 1)], **i32)
    kv0_idx = torch.tensor([x for p in prefix_pages for x in p], **i32)
    kv0_last = torch.full((G,), PAGE, **i32)
    qo1 = torch.arange(0, N + 1, **i32)
    sp = len(suffix_pages[0])
    kv1_indptr = torch.arange(0, N * sp + 1, sp, **i32)
    kv1_idx = torch.tensor([x for p in suffix_pages for x in p], **i32)
    kv1_last = torch.full((N,), last_len(S), **i32)
    try:
        w.plan([qo0, qo1], [kv0_indptr, kv1_indptr], [kv0_idx, kv1_idx], [kv0_last, kv1_last],
               H_Q, H_KV, D, PAGE, causal=False, q_data_type=DT)
    except TypeError:  # older/newer signature without q_data_type
        w.plan([qo0, qo1], [kv0_indptr, kv1_indptr], [kv0_idx, kv1_idx], [kv0_last, kv1_last],
               H_Q, H_KV, D, PAGE)
    t_cas = time_ms(lambda: w.run(q, kv))
    out_cas = w.run(q, kv)
    err = (out_cas.float() - out_base.float()).abs().max().item()
    uniq = (G * P + N * S) * KV_BYTES_PER_TOKEN_LAYER / 1e9
    naive = N * (P + S) * KV_BYTES_PER_TOKEN_LAYER / 1e9
    row = dict(groups=G, n=n, prefix=P, suffix=S, base_us=t_base * 1e3, cascade_us=t_cas * 1e3,
               ratio=t_cas / t_base, max_abs_err=err, naive_gb=naive, unique_gb=uniq,
               ok=err < 2e-2, gate_pass=err < 2e-2 and t_cas / t_base <= 0.6)
    print(json.dumps(row, indent=1))
    return [row]


# ---------------------------------------------------------------- L2 ordering / page ids (K4a)
def run_l2(a):
    G, n, P, S = a.groups, a.n, a.prefix, a.suffix
    kv, prefix_pages, suffix_pages = shared_layout(G, n, P, S)
    N = G * n
    q = torch.randn(N, H_Q, D, dtype=DT, device='cuda')
    rows = []
    grouped = list(range(N))                                     # r = g*n + i -> members adjacent
    interleaved = sorted(range(N), key=lambda r: (r % n, r // n))  # g0i0, g1i0, ..., g0i1: groups spread out
    for name, order in (('shared/grouped', grouped), ('shared/interleaved', interleaved)):
        pl = [prefix_pages[r // n] + suffix_pages[r] for r in order]
        w = decode_wrapper(pl, [P + S] * N)
        rows.append(dict(case=name, us=time_ms(lambda: w.run(q, kv)) * 1e3))
    # private contexts: same total pages, contiguous vs randomly permuted physical ids
    ctx = P + S
    np_ = pages_for(ctx)
    kv2 = kv_pool(N * np_)
    contiguous = [list(range(r * np_, (r + 1) * np_)) for r in range(N)]
    perm = list(range(N * np_))
    random.Random(0).shuffle(perm)
    scattered = [perm[r * np_:(r + 1) * np_] for r in range(N)]
    for name, pl in (('private/contiguous', contiguous), ('private/scattered', scattered)):
        w = decode_wrapper(pl, [ctx] * N)
        rows.append(dict(case=name, us=time_ms(lambda: w.run(q, kv2)) * 1e3))
    g, i = rows[0]['us'], rows[1]['us']
    for r in rows:
        print(f"{r['case']:22s} {r['us']:9.1f} us")
    print(f'grouped vs interleaved: {i / g:.3f}x  (gate: >= 1.10x, or DRAM bytes -20% under ncu)')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('roofline', 'cascade', 'l2'))
    p.add_argument('--batch', type=int, nargs='+', default=[4, 8, 16, 32, 64])
    p.add_argument('--contexts', type=int, nargs='+', default=[2048, 8192, 32768])
    p.add_argument('--groups', type=int, default=8)
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--prefix', type=int, default=2048)
    p.add_argument('--suffix', type=int, default=512)
    p.add_argument('--out', type=Path, default=Path('results/kernels'))
    p.add_argument('--no-tensor-cores', action='store_true', help='CUDA-core decode path (may not support group 5)')
    a = p.parse_args()
    global TENSOR_CORES
    TENSOR_CORES = not a.no_tensor_cores
    torch.manual_seed(0)
    rows = dict(roofline=run_roofline, cascade=run_cascade, l2=run_l2)[a.mode](a)
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / f'{a.mode}_{a.groups}x{a.n}_p{a.prefix}_s{a.suffix}.json' if a.mode != 'roofline' else a.out / 'roofline.json'
    f.write_text(json.dumps(dict(args=vars(a) | dict(out=str(a.out)), rows=rows), indent=1), encoding='utf-8')
    print('->', f)


if __name__ == '__main__':
    main()
