"""U-series microbenchmarks (docs/plan_u_primitives.md) on Qwen3-14B shapes, A800.

  premise      U0: model config facts (KV bytes/token, sliding window, RoPE) + vLLM source facts (no GPU needed)
  bdi          U1b: decode-style reduction reading bf16 / FP8-e4m3 (integer bit decode) / BDI-12bit (int unpack)
  pax          U2a: channel-subset reads, NHD [P,16,H,D] vs channel-major [P,H,D,16] (same kernel, different strides)
  pagetax      U3b: FlashInfer decode, page 16 random ids / page 16 contiguous / page 256 contiguous
  runahead     U5a: FFN-sized weight stream -> decode attention, with/without a side-stream L2 prefetch of the KV
  launchfloor  U6b: N tiny decode-shaped elementwise kernels inside one CUDA Graph vs one fused kernel
  u4report     U4a: summarize bench.serving sweeps of <w> / <w>.hdr / <w>.hdrtail (no GPU needed)

  python -m kernels.bench_primitives bdi --out results/primitives
Each mode writes <out>/<mode>.json and <out>/<mode>.md.
"""
import argparse
import json
import re
import statistics
from pathlib import Path

H_Q, H_KV, D, PAGE = 40, 8, 128, 16          # Qwen3-14B attention
HIDDEN, FFN, LAYERS = 5120, 17408, 40
KV_TOKEN_LAYER = H_KV * D * 2 * 2             # K+V bf16, one layer = 4 KB


def write(out, mode, rows, md_lines):
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{mode}.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    (out / f'{mode}.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print('\n'.join(md_lines))
    print(f'-> {out / (mode + ".md")}')


# ====================================================================== U0 premise (CPU only)
def run_premise(a):
    lines = ['# U0 premise checks', '']
    cfg_path = Path(a.model) / 'config.json'
    rows = {}
    if cfg_path.is_file():
        c = json.loads(cfg_path.read_text(encoding='utf-8'))
        c = c.get('text_config', c)
        L, kvh = c['num_hidden_layers'], c['num_key_value_heads']
        hd = c.get('head_dim') or c['hidden_size'] // c['num_attention_heads']
        per_tok = 2 * L * kvh * hd * 2
        rows['config'] = dict(layers=L, q_heads=c['num_attention_heads'], kv_heads=kvh, head_dim=hd,
                              hidden=c['hidden_size'], ffn=c.get('intermediate_size'),
                              use_sliding_window=c.get('use_sliding_window'), sliding_window=c.get('sliding_window'),
                              max_window_layers=c.get('max_window_layers'), rope_theta=c.get('rope_theta'),
                              rope_scaling=c.get('rope_scaling'), kv_bytes_per_token=per_tok)
        lines += ['## Model config', '', '| key | value |', '|---|---|']
        lines += [f'| {k} | {v} |' for k, v in rows['config'].items()]
        lines += ['', f'- KV per token = {per_tok / 1024:.0f} KB; 16-token block = {16 * per_tok / 2**20:.2f} MB '
                  f'(all layers), {16 * per_tok / L / 1024:.0f} KB per layer (discussion doc said 3.0 MB)',
                  f'- sliding window in use: **{bool(c.get("use_sliding_window"))}** → '
                  + ('U3 has a production motive' if c.get('use_sliding_window') else
                     'U3 has no production motive on Qwen3-14B; keep only the U3b paging-tax number'),
                  f'- RoPE scaling: {c.get("rope_scaling")} (delta-RoPE re-rotation in U4b assumes plain RoPE)', '']
    else:
        lines += [f'⚠ no {cfg_path}; pass --model', '']
    try:
        import vllm
        root = Path(vllm.__file__).parent
        rows['vllm'] = vllm.__version__
        probes = {
            'fused_add_rms_norm (U6: residual+norm already fused)': r'fused_add_rms_norm',
            'cudagraph capture sizes (U6 monomorphic buckets)': r'cudagraph_capture_sizes',
            'block hash over parent hash + token ids (U4: position-free only through the prefix chain)':
                r'def hash_block_tokens',
            'sliding window handling in KV manager (U3)': r'SlidingWindowManager|sliding_window',
            'cascade attention (K3)': r'use_cascade_attention|cascade',
        }
        lines += [f'## vLLM {vllm.__version__} source facts ({root})', '', '| fact | files matching |', '|---|---|']
        hits = {}
        files = [p for p in root.rglob('*.py') if '/tests/' not in p.as_posix()]
        for label, pat in probes.items():
            rx = re.compile(pat)
            m = []
            for p in files:
                try:
                    if rx.search(p.read_text(encoding='utf-8', errors='ignore')):
                        m.append(p.relative_to(root).as_posix())
                except OSError:
                    pass
            hits[label] = m
            lines.append(f'| {label} | {len(m)}: {", ".join(m[:4])}{" …" if len(m) > 4 else ""} |')
        rows['vllm_hits'] = hits
    except ImportError:
        lines += ['(vllm not importable here; run inside the vLLM venv for source facts)']
    write(a.out, 'premise', rows, lines)


# ====================================================================== Triton kernels
def _triton():
    import triton
    import triton.language as tl

    @triton.jit
    def dot_bf16(x_ptr, q_ptr, o_ptr, N, D: tl.constexpr, BR: tl.constexpr):
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        c = tl.arange(0, D)
        m = r < N
        x = tl.load(x_ptr + r[:, None] * D + c[None, :], mask=m[:, None], other=0.).to(tl.float32)
        q = tl.load(q_ptr + c).to(tl.float32)
        tl.store(o_ptr + r, tl.sum(x * q[None, :], axis=1), mask=m)

    @triton.jit
    def dot_fp8(x_ptr, q_ptr, o_ptr, N, D: tl.constexpr, BR: tl.constexpr):
        # e4m3 -> bf16 with integer ops only (what sm_80 has to do anyway: no cvt.e4m3 instruction); subnormals -> 0
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        c = tl.arange(0, D)
        m = r < N
        b = tl.load(x_ptr + r[:, None] * D + c[None, :], mask=m[:, None], other=0).to(tl.int32)
        e = (b >> 3) & 0xF
        bits = tl.where(e == 0, 0, ((b & 0x80) << 8) | ((e + 120) << 7) | ((b & 0x7) << 4))
        x = bits.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        q = tl.load(q_ptr + c).to(tl.float32)
        tl.store(o_ptr + r, tl.sum(x * q[None, :], axis=1), mask=m)

    @triton.jit
    def dot_bdi(sm_ptr, dl_ptr, base_ptr, q_ptr, o_ptr, N, D: tl.constexpr, BR: tl.constexpr, G: tl.constexpr):
        # 8-bit sign|mantissa plane + 4-bit exponent-delta plane (2 per byte) + 8-bit base per (G rows, channel)
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        c = tl.arange(0, D)
        m = r < N
        sm = tl.load(sm_ptr + r[:, None] * D + c[None, :], mask=m[:, None], other=0).to(tl.int32)
        nib = tl.load(dl_ptr + r[:, None] * (D // 2) + (c[None, :] // 2), mask=m[:, None], other=0).to(tl.int32)
        d = (nib >> ((c[None, :] % 2) * 4)) & 0xF
        base = tl.load(base_ptr + (r[:, None] // G) * D + c[None, :], mask=m[:, None], other=0).to(tl.int32)
        bits = ((sm & 0x80) << 8) | ((base - d) << 7) | (sm & 0x7F)
        x = bits.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        q = tl.load(q_ptr + c).to(tl.float32)
        tl.store(o_ptr + r, tl.sum(x * q[None, :], axis=1), mask=m)

    @triton.jit
    def gather(x_ptr, idx_ptr, o_ptr, sp, st, sh, sc, R: tl.constexpr, H: tl.constexpr, T: tl.constexpr):
        # read R selected channels per head for all T tokens of one page; layout only enters through strides
        p = tl.program_id(0)
        t = tl.arange(0, T)
        h = tl.arange(0, H)
        j = tl.arange(0, R)
        ch = tl.load(idx_ptr + h[:, None] * R + j[None, :])
        off = p * sp + t[:, None, None] * st + h[None, :, None] * sh + ch[None, :, :] * sc
        v = tl.load(x_ptr + off).to(tl.float32)
        tl.store(o_ptr + p, tl.sum(tl.sum(tl.sum(v, axis=2), axis=1), axis=0))

    @triton.jit
    def touch_l2(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
        # "prefetch": load through L2 only (.cg), keep a trivial reduction so the load is not dead code
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + off, mask=off < n, other=0, cache_modifier='.cg')
        tl.store(o_ptr + tl.program_id(0), tl.sum(v, axis=0))

    @triton.jit
    def chain(x_ptr, n, NOPS: tl.constexpr, BLOCK: tl.constexpr):
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = off < n
        x = tl.load(x_ptr + off, mask=m).to(tl.float32)
        for i in tl.static_range(NOPS):
            if i % 2 == 0:
                x = x * 1.0001
            else:
                x = x + 0.5
        tl.store(x_ptr + off, x.to(tl.bfloat16), mask=m)

    return dict(dot_bf16=dot_bf16, dot_fp8=dot_fp8, dot_bdi=dot_bdi, gather=gather, touch_l2=touch_l2, chain=chain)


def _torch():
    import torch
    from kernels.bench_decode_attn import time_ms
    return torch, time_ms


# ====================================================================== U1b BDI
def bdi_pack(x, G=16):
    """x [N, D] bf16 (rows grouped by G consecutive rows) -> planes; exponent deltas clamped to 15 (escape-free
    upper bound: escaped elements are reconstructed lossy here, their count is reported)."""
    import torch
    N, Dd = x.shape
    bits = x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    exp = (bits >> 7) & 0xFF
    sm = (((bits >> 8) & 0x80) | (bits & 0x7F)).to(torch.uint8)
    base = exp.view(N // G, G, Dd).amax(1)                                    # [N/G, D]
    delta = base.repeat_interleave(G, 0) - exp
    esc = (delta > 15).float().mean().item()
    delta = delta.clamp(max=15)
    dl = (delta[:, 0::2] | (delta[:, 1::2] << 4)).to(torch.uint8).contiguous()
    rec = (((sm.to(torch.int32) & 0x80) << 8) | ((base.repeat_interleave(G, 0) - delta) << 7)
           | (sm.to(torch.int32) & 0x7F))
    x_eff = rec.to(torch.int16).view(torch.bfloat16)
    return sm.contiguous(), dl, base.to(torch.uint8).contiguous(), x_eff, esc


def run_bdi(a):
    torch, time_ms = _torch()
    K = _triton()
    BR, G = 64, 16
    rows, lines = [], ['# U1b BDI / FP8 / bf16 decode-reduction throughput', '',
                       'Same reduction (each 128-channel row · q). GB/s is **logical bf16 bytes** / time, so a format that '
                       'reads fewer bytes at equal speed shows a higher number. BDI = 12 bit/elem + 1/16 base (78% of bf16), '
                       'escape-free upper bound.', '',
                       '| logical MB | bf16 µs | fp8-int µs | bdi µs | bf16 GB/s | fp8 GB/s | bdi GB/s | bdi vs bf16 | '
                       'esc frac | max err bdi / fp8 |', '|---|---|---|---|---|---|---|---|---|---|']
    torch.manual_seed(0)
    for mb in a.sizes_mb:
        N = (mb * 2**20 // (D * 2)) // G * G
        # lognormal per-channel scale: outlier channels like real K
        x = (torch.randn(N, D, device='cuda') * torch.exp(torch.randn(D, device='cuda'))).to(torch.bfloat16)
        q = torch.randn(D, device='cuda', dtype=torch.bfloat16)
        o = torch.empty(N, device='cuda', dtype=torch.float32)
        sm, dl, base, x_eff, esc = bdi_pack(x, G)
        x8 = x.float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        grid = ((N + BR - 1) // BR,)
        f_bf16 = lambda: K['dot_bf16'][grid](x, q, o, N, D=D, BR=BR)
        f_fp8 = lambda: K['dot_fp8'][grid](x8, q, o, N, D=D, BR=BR)
        f_bdi = lambda: K['dot_bdi'][grid](sm, dl, base, q, o, N, D=D, BR=BR, G=G)
        f_bdi(); torch.cuda.synchronize()
        ref = x_eff.float() @ q.float()
        err_bdi = ((o - ref).abs().max() / ref.abs().max().clamp(min=1e-6)).item()
        f_fp8(); torch.cuda.synchronize()
        x8f = x8.view(torch.float8_e4m3fn).float()
        x8f[(x8 & 0x78) == 0] = 0                                              # subnormals flushed in the kernel
        ref8 = x8f @ q.float()
        err_fp8 = ((o - ref8).abs().max() / ref8.abs().max().clamp(min=1e-6)).item()
        t = [time_ms(f, iters=a.iters) * 1e3 for f in (f_bf16, f_fp8, f_bdi)]
        gb = N * D * 2 / 1e9
        r = dict(logical_mb=mb, rows=N, us_bf16=t[0], us_fp8=t[1], us_bdi=t[2], esc_frac=esc,
                 gbps=[gb / (u * 1e-6) for u in t], speedup_bdi=t[0] / t[2], speedup_fp8=t[0] / t[1],
                 err_bdi=err_bdi, err_fp8=err_fp8)
        rows.append(r)
        lines.append(f'| {mb} | {t[0]:.1f} | {t[1]:.1f} | {t[2]:.1f} | {r["gbps"][0]:.0f} | {r["gbps"][1]:.0f} | '
                     f'{r["gbps"][2]:.0f} | {r["speedup_bdi"]:.2f}× | {esc:.2%} | {err_bdi:.1e} / {err_fp8:.1e} |')
        del x, x8, sm, dl, base, x_eff
        torch.cuda.empty_cache()
    big = rows[-1]
    lines += ['', f'Gate U1b (BDI ≥ 1.15× bf16 at the largest size): **{"PASS" if big["speedup_bdi"] >= 1.15 else "FAIL"}** '
              f'({big["speedup_bdi"]:.2f}×). FP8 integer decode = {big["speedup_fp8"]:.2f}× bf16 '
              f'(ideal 2×; well below 2× means the Ampere FP8 decode cost claim holds, near 2× means it does not).']
    write(a.out, 'bdi', rows, lines)


# ====================================================================== U2a PAX
def run_pax(a):
    torch, time_ms = _torch()
    K = _triton()
    rows = []
    lines = ['# U2a PAX: channel-subset reads, NHD vs channel-major', '',
             'K of one layer for BS × ctx tokens, page = 16 tokens. r = channels read per head per token (128 = dense).',
             '', '| BS×ctx | r | NHD µs | chan-major µs | NHD/CM | useful GB/s NHD | useful GB/s CM |',
             '|---|---|---|---|---|---|---|']
    torch.manual_seed(0)
    for bs, ctx in a.shapes:
        P = bs * ctx // PAGE
        nhd = torch.randn(P, PAGE, H_KV, D, device='cuda', dtype=torch.bfloat16)
        cm = nhd.permute(0, 2, 3, 1).contiguous()                               # [P, H, D, 16]
        o = torch.empty(P, device='cuda', dtype=torch.float32)
        for r_ in a.channels:
            idx = torch.stack([torch.randperm(D, device='cuda')[:r_].sort().values for _ in range(H_KV)]).int()
            if r_ == D:
                idx = torch.arange(D, device='cuda', dtype=torch.int32).repeat(H_KV, 1)
            f_n = lambda: K['gather'][(P,)](nhd, idx, o, PAGE * H_KV * D, H_KV * D, D, 1, R=r_, H=H_KV, T=PAGE)
            f_c = lambda: K['gather'][(P,)](cm, idx, o, H_KV * D * PAGE, 1, D * PAGE, PAGE, R=r_, H=H_KV, T=PAGE)
            f_n(); torch.cuda.synchronize(); s1 = o.sum().item()
            f_c(); torch.cuda.synchronize(); s2 = o.sum().item()
            assert abs(s1 - s2) <= 1e-3 * max(1.0, abs(s1)), (s1, s2)          # same values, different layout
            tn, tc = time_ms(f_n, iters=a.iters) * 1e3, time_ms(f_c, iters=a.iters) * 1e3
            useful = P * PAGE * H_KV * r_ * 2 / 1e9
            rows.append(dict(bs=bs, ctx=ctx, r=r_, us_nhd=tn, us_cm=tc, ratio=tn / tc,
                             gbps_nhd=useful / tn * 1e6, gbps_cm=useful / tc * 1e6))
            lines.append(f'| {bs}×{ctx} | {r_} | {tn:.1f} | {tc:.1f} | {tn / tc:.2f} | {useful / tn * 1e6:.0f} | '
                         f'{useful / tc * 1e6:.0f} |')
        del nhd, cm
        torch.cuda.empty_cache()
    dense = [r for r in rows if r['r'] == D]
    sub = [r for r in rows if r['r'] <= 32]
    ok_dense = all(0.95 <= r['ratio'] <= 1.05 for r in dense)
    ok_sub = sub and min(r['ratio'] for r in sub) >= 2.0
    lines += ['', f'Gate U2a(i) dense unchanged (±5%): **{"PASS" if ok_dense else "FAIL"}**; '
              f'(ii) r ≤ 32 channel-major ≥ 2×: **{"PASS" if ok_sub else "FAIL"}** '
              f'(min {min((r["ratio"] for r in sub), default=0):.2f}×). Confirm bytes with `primitives.sh ncu pax`.']
    write(a.out, 'pax', rows, lines)


# ====================================================================== U3b paging tax
def run_pagetax(a):
    torch, time_ms = _torch()
    from kernels.bench_decode_attn import _fi, workspace
    fi = _fi()
    i32 = dict(dtype=torch.int32, device='cuda')

    def plan(page_lists, ctx, page):
        w = fi.BatchDecodeWithPagedKVCacheWrapper(workspace(), 'NHD', use_tensor_cores=True)
        indptr = torch.tensor([0] + [len(p) * (i + 1) for i, p in enumerate(page_lists)], **i32)
        idx = torch.tensor([x for p in page_lists for x in p], **i32)
        last = torch.full((len(page_lists),), ctx - (len(page_lists[0]) - 1) * page, **i32)
        w.plan(indptr, idx, last, H_Q, H_KV, D, page, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
        return w

    rows, lines = [], ['# U3b paging tax: FlashInfer decode, same KV, different page geometry', '',
                       '| BS | ctx | p16 random µs | p16 contiguous µs | p256 contiguous µs | random/p256 | contig/p256 |',
                       '|---|---|---|---|---|---|---|']
    import random
    for bs in a.batch:
        for ctx in a.contexts:
            if bs * ctx > a.max_tokens:
                continue
            q = torch.randn(bs, H_Q, D, device='cuda', dtype=torch.bfloat16)
            res = {}
            for name, page, shuffle in (('p16r', 16, True), ('p16c', 16, False), ('p256', 256, False)):
                n = (ctx + page - 1) // page
                kv = torch.randn(bs * n, 2, page, H_KV, D, device='cuda', dtype=torch.bfloat16)
                ids = list(range(bs * n))
                if shuffle:
                    random.Random(0).shuffle(ids)
                w = plan([ids[i * n:(i + 1) * n] for i in range(bs)], ctx, page)
                res[name] = time_ms(lambda: w.run(q, kv), iters=a.iters) * 1e3
                del kv, w
                torch.cuda.empty_cache()
            r = dict(bs=bs, ctx=ctx, **res, tax_random=res['p16r'] / res['p256'], tax_contig=res['p16c'] / res['p256'])
            rows.append(r)
            lines.append(f'| {bs} | {ctx} | {res["p16r"]:.1f} | {res["p16c"]:.1f} | {res["p256"]:.1f} | '
                         f'{r["tax_random"]:.3f} | {r["tax_contig"]:.3f} |')
    worst = max(r['tax_random'] for r in rows)
    lines += ['', f'Gate U3b (paging tax ≥ 1.05 anywhere): **{"PASS — linearization has something to recover" if worst >= 1.05 else "FAIL — close U3"}** '
              f'(max {worst:.3f}).']
    write(a.out, 'pagetax', rows, lines)


# ====================================================================== U5a runahead
def run_runahead(a):
    torch, time_ms = _torch()
    from kernels.bench_decode_attn import decode_wrapper, kv_pool, pages_for
    K = _triton()
    ncol = int(a.ffn_mb * 1e6 / 2 / HIDDEN)                                   # bf16 matrix with W8-FFN byte count
    W = torch.randn(HIDDEN, ncol, device='cuda', dtype=torch.bfloat16)
    s1 = torch.cuda.Stream()
    rows, lines = [], [f'# U5a runahead: FFN weight stream ({ncol * HIDDEN * 2 / 1e6:.0f} MB) → decode attention', '',
                       f'B = FFN on the main stream while a side stream loads the first min(KV, {a.pf_mb} MB) of the next '
                       'layer\'s KV through L2 (.cg). attn-warm = attention right after the prefetch with nothing in '
                       'between (upper bound of what prefetch can buy).', '',
                       '| BS | ctx | KV MB | FFN µs | attn cold µs | attn warm µs | A serial µs | B overlap µs | B/A |',
                       '|---|---|---|---|---|---|---|---|---|']
    for bs in a.batch:
        for ctx in a.contexts:
            np_ = pages_for(ctx)
            kv = kv_pool(bs * np_)
            w = decode_wrapper([list(range(i * np_, (i + 1) * np_)) for i in range(bs)], [ctx] * bs)
            q = torch.randn(bs, H_Q, D, device='cuda', dtype=torch.bfloat16)
            x = torch.randn(bs, HIDDEN, device='cuda', dtype=torch.bfloat16)
            flat = kv.view(-1).view(torch.int32)
            n_pf = min(flat.numel(), int(a.pf_mb * 2**20 // 4))
            BLOCK = 4096
            po = torch.empty((n_pf + BLOCK - 1) // BLOCK, device='cuda', dtype=torch.int32)
            pf = lambda: K['touch_l2'][(po.numel(),)](flat, po, n_pf, BLOCK=BLOCK)
            ffn = lambda: torch.matmul(x, W)
            attn = lambda: w.run(q, kv)

            def serial():
                ffn(); attn()

            def overlap():
                main = torch.cuda.current_stream()
                s1.wait_stream(main)
                with torch.cuda.stream(s1):
                    pf()
                ffn()
                main.wait_stream(s1)
                attn()

            def warm():
                pf(); attn()

            t_ffn = time_ms(ffn, iters=a.iters) * 1e3
            t_ser = time_ms(serial, iters=a.iters) * 1e3
            t_ovl = time_ms(overlap, iters=a.iters) * 1e3
            t_pf = time_ms(pf, iters=a.iters) * 1e3
            t_warm = time_ms(warm, iters=a.iters) * 1e3 - t_pf
            t_cold = t_ser - t_ffn
            kv_mb = bs * ctx * KV_TOKEN_LAYER / 2**20
            r = dict(bs=bs, ctx=ctx, kv_mb=kv_mb, us_ffn=t_ffn, us_attn_cold=t_cold, us_attn_warm=t_warm,
                     us_prefetch=t_pf, us_serial=t_ser, us_overlap=t_ovl, ratio=t_ovl / t_ser)
            rows.append(r)
            lines.append(f'| {bs} | {ctx} | {kv_mb:.0f} | {t_ffn:.0f} | {t_cold:.0f} | {t_warm:.0f} | {t_ser:.0f} | '
                         f'{t_ovl:.0f} | {r["ratio"]:.3f} |')
            del kv, w
            torch.cuda.empty_cache()
    work = [r for r in rows if 16 <= r['bs'] <= 64 and 2048 <= r['ctx'] <= 8192]
    best = min((r['ratio'] for r in work), default=1.0)
    lines += ['', f'Gate U5a (B ≤ 0.95 × A in the B1 working region BS 16–64, ctx 2k–8k): '
              f'**{"PASS" if best <= 0.95 else "FAIL"}** (best {best:.3f}). '
              'Kernel-level L2 hit rate: `primitives.sh ncu runahead`.']
    write(a.out, 'runahead', rows, lines)


# ====================================================================== U6b launch floor
def run_launchfloor(a):
    torch, _ = _torch()
    K = _triton()
    rows, lines = [], ['# U6b launch floor inside one CUDA Graph (decode-shaped BS × 5120 bf16)', '',
                       '| BS | N ops | N separate kernels µs | 1 fused kernel µs | per extra kernel µs |',
                       '|---|---|---|---|---|']

    def graph_time(body, reps=200):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            body()                                                           # warm up / compile outside capture
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            body()
        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        return statistics.median(ts)

    BLOCK = 1024
    for bs in a.batch:
        x = torch.randn(bs * HIDDEN, device='cuda', dtype=torch.bfloat16)
        grid = ((x.numel() + BLOCK - 1) // BLOCK,)
        for n in a.nops:
            def sep():
                for i in range(n):
                    if i % 2 == 0:
                        x.mul_(1.0001)
                    else:
                        x.add_(0.5)
            fused = lambda: K['chain'][grid](x, x.numel(), NOPS=n, BLOCK=BLOCK)
            ts, tf = graph_time(sep), graph_time(fused)
            per = (ts - tf) / max(1, n - 1)
            rows.append(dict(bs=bs, nops=n, us_separate=ts, us_fused=tf, us_per_extra_kernel=per))
            lines.append(f'| {bs} | {n} | {ts:.1f} | {tf:.1f} | {per:.2f} |')
    per = statistics.median(r['us_per_extra_kernel'] for r in rows if r['nops'] > 1)
    saved_ms = per * a.mergeable * LAYERS / 1e3
    lines += ['', f'Median cost per extra in-graph kernel ≈ **{per:.2f} µs**. Merging {a.mergeable} kernels per layer × '
              f'{LAYERS} layers saves ≈ **{saved_ms:.2f} ms per decode step**; compare with the B1 step time from K0 '
              f'(TPOT p50 36–39 ms at the boundary → {saved_ms / 37 * 100:.1f}%). Gate U6b: ≥ 5% of step time.']
    write(a.out, 'launchfloor', rows, lines)


# ====================================================================== U4a report (CPU only)
def run_u4report(a):
    rows, lines = [], ['# U4a dynamic header vs prefix cache (fixed multiplier, same server)', '',
                       '| workload | mult | prefix hit | uncached prompt k-tok | TTFT p50 / p99 (s) | TPOT p50 / p99 (ms) | pass |',
                       '|---|---|---|---|---|---|---|']
    for f in sorted(Path(a.dir).rglob('probes.jsonl')):
        for ln in f.read_text(encoding='utf-8').splitlines():
            s = json.loads(ln)
            sv = s.get('server', {})
            raw = sv.get('raw', {})
            hits = sum(v for k, v in raw.items() if k.endswith('prefix_cache_hits_total') and 'external' not in k)
            qs = sum(v for k, v in raw.items() if k.endswith('prefix_cache_queries_total') and 'external' not in k)
            unc = (qs - hits) / 1e3 if qs else None
            r = dict(workload=s['workload'], mult=s['mult'], hit=sv.get('prefix_hit_rate'), uncached_ktok=unc,
                     ttft_p50=s.get('ttft_p50'), ttft_p99=s.get('ttft_p99'), tpot_p50=s.get('tpot_p50'),
                     tpot_p99=s.get('tpot_p99'), passed=s.get('pass'))
            rows.append(r)
    rows.sort(key=lambda r: (r['workload'].split('.')[0], r['mult'], r['workload']))
    f = lambda v, k=1, d=2: '-' if v is None else f'{v * k:.{d}f}'
    for r in rows:
        lines.append(f"| {r['workload']} | {r['mult']:g} | {f(r['hit'], 100, 1)}% | {f(r['uncached_ktok'], 1, 0)} | "
                     f"{f(r['ttft_p50'])} / {f(r['ttft_p99'])} | {f(r['tpot_p50'], 1e3, 1)} / {f(r['tpot_p99'], 1e3, 1)} | "
                     f"{'PASS' if r['passed'] else 'fail'} |")
    lines += ['', 'Gates: `.hdr` hit rate ≥ 30 pp below the original → the problem is real; `.hdrtail` within ±3 pp of the '
              'original → moving the dynamic header to the end of the prompt is the fix (no kernel work).']
    for base in sorted({r['workload'].split('.')[0] for r in rows}):
        get = {r['workload']: r for r in rows if r['workload'].split('.')[0] == base}
        o, h, t = get.get(base), get.get(base + '.hdr'), get.get(base + '.hdrtail')
        if o and h and t and None not in (o['hit'], h['hit'], t['hit']):
            lines.append(f"- {base}: original {o['hit']:.1%}, header-first {h['hit']:.1%} "
                         f"({(o['hit'] - h['hit']) * 100:+.1f} pp drop → {'real' if o['hit'] - h['hit'] >= .30 else 'small'}), "
                         f"header-last {t['hit']:.1%} ({'recovers' if abs(o['hit'] - t['hit']) <= .03 else 'does not fully recover'})")
    write(Path(a.out), 'u4a', rows, lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def add(name, fn, **extra):
        s = sub.add_parser(name)
        s.add_argument('--out', type=Path, default=Path('results/primitives'))
        s.add_argument('--iters', type=int, default=50)
        for k, (typ, default) in extra.items():
            if isinstance(default, list):
                s.add_argument('--' + k.replace('_', '-'), type=typ, nargs='+', default=default)
            else:
                s.add_argument('--' + k.replace('_', '-'), type=typ, default=default)
        s.set_defaults(fn=fn)
        return s

    add('premise', run_premise, model=(str, ''))
    add('bdi', run_bdi, sizes_mb=(int, [64, 256, 1024]))
    s = add('pax', run_pax, channels=(int, [8, 16, 32, 128]))
    s.add_argument('--shapes', type=lambda t: tuple(int(v) for v in t.split('x')), nargs='+',
                   default=[(16, 4096), (64, 8192)], help='BSxCTX, e.g. 16x4096')
    add('pagetax', run_pagetax, batch=(int, [4, 16, 64]), contexts=(int, [2048, 8192, 32768]),
        max_tokens=(int, 2_200_000))
    add('runahead', run_runahead, batch=(int, [1, 4, 16, 64]), contexts=(int, [1024, 4096, 16384]),
        ffn_mb=(float, 267.0), pf_mb=(float, 24.0))
    add('launchfloor', run_launchfloor, batch=(int, [1, 16, 64]), nops=(int, [1, 8, 32]), mergeable=(int, 6))
    s = add('u4report', run_u4report)
    s.add_argument('dir')
    a = p.parse_args()
    a.fn(a)


if __name__ == '__main__':
    main()
