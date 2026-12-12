"""U1a (docs/plan_u_primitives.md): how compressible is the real Qwen3-14B KV cache under BDI / shared-exponent encoding?

Runs one HF prefill per (text, length) with use_cache=True and analyses, per layer, the tensors the KV cache actually stores
(K after RoPE, V), as bf16 bit fields (1 sign + 8 exponent + 7 mantissa):

Lossless BDI (zero accuracy risk):
  group = 16 tokens x 1 channel of one KV head ("chan16", the discussion doc's proposal) or 1 token x 32 channels ("tok32");
  base = max exponent in the group (8 bit per group); each element stores sign+mantissa (8 bit) + b-bit exponent delta;
  delta code 2^b-1 is the escape marker, escaped elements store their full 8-bit exponent in a side stream.
  bits/element = 8 + b + 8 * escape_fraction + 8 / group_size.   ratio = bits / 16.
Lossy block floating point (for reference; this is KV quantization, already covered by the KV8 conclusion):
  shared exponent per group + m-bit signed integer mantissa, m in {8, 6}; relative Frobenius error vs bf16.
  FP8 e4m3 (vLLM KV8 default scale 1.0) error is reported next to it.

  python -m kernels.kv_compress --model /data/models/Qwen3-14B \
      --sharegpt data/ShareGPT_V3_unfiltered_cleaned_split.json --lengths 4096 8192 --samples 2 --out results/primitives
Stop the vLLM server first (needs ~30 GB for the bf16 model + cache).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

GROUPINGS = ('chan16', 'tok32')
DELTA_BITS = (2, 3, 4)
GATE_MEAN, GATE_WORST = 0.80, 0.85


def group_cost_bits(exps, b):
    """Pure-Python reference for one group: total bits for the elements' exponent fields + base (sign/mantissa excluded)."""
    base = max(exps)
    esc = sum(1 for e in exps if base - e >= (1 << b) - 1)
    return len(exps) * b + esc * 8 + 8


def bdi_stats(x, grouping):
    """x: [KVH, L, D] bf16 tensor (L multiple of 16). Returns {b: ratio} and escape fractions (torch, any device)."""
    import torch
    bits = x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    exp = (bits >> 7) & 0xFF
    kvh, L, d = exp.shape
    if grouping == 'chan16':
        g = exp.view(kvh, L // 16, 16, d).transpose(2, 3)       # [..., 16]
    elif grouping == 'tok32':
        g = exp.view(kvh, L, d // 32, 32)
    else:
        raise ValueError(grouping)
    gs = g.shape[-1]
    delta = g.amax(-1, keepdim=True) - g
    n = g.numel()
    out = {}
    for b in DELTA_BITS:
        esc = (delta >= (1 << b) - 1).sum().item() / n
        out[b] = dict(ratio=(8 + b + 8 * esc + 8 / gs) / 16, esc=esc)
    return out


def bfp_error(x, grouping, m):
    """Relative error of shared-exponent + m-bit signed mantissa (lossy)."""
    import torch
    xf = x.float()
    kvh, L, d = xf.shape
    g = xf.view(kvh, L // 16, 16, d).transpose(2, 3) if grouping == 'chan16' else xf.view(kvh, L, d // 32, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    scale = torch.exp2(torch.floor(torch.log2(amax)) + 1 - (m - 1))      # power-of-two step: shared exponent
    lim = 2 ** (m - 1) - 1
    gq = (g / scale).round().clamp(-lim, lim) * scale
    return ((gq - g).norm() / g.norm().clamp(min=1e-30)).item()


def fp8_error(x):
    import torch
    xf = x.float()
    xq = xf.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return ((xq - xf).norm() / xf.norm().clamp(min=1e-30)).item()


def cache_kv(cache, i):
    if hasattr(cache, 'layers'):
        lay = cache.layers[i]
        return lay.keys, lay.values
    if hasattr(cache, 'key_cache'):
        return cache.key_cache[i], cache.value_cache[i]
    return cache[i][0], cache[i][1]


def analyse_layer(k, v):
    res = {}
    for name, t in (('K', k), ('V', v)):
        L = t.shape[1] // 16 * 16
        t = t[:, :L]
        for gp in GROUPINGS:
            for b, s in bdi_stats(t, gp).items():
                res[f'{name}/{gp}/b{b}'] = s['ratio']
                res[f'{name}/{gp}/b{b}/esc'] = s['esc']
            for m in (8, 6):
                res[f'{name}/{gp}/bfp{m}_err'] = bfp_error(t, gp, m)
        res[f'{name}/fp8_err'] = fp8_error(t)
    return res


def report(per_layer, out):
    """per_layer: {layer: [res, ...]} -> markdown + gate."""
    keys = sorted({k for rs in per_layer.values() for r in rs for k in r})
    mean_l = {li: {k: sum(r[k] for r in rs) / len(rs) for k in keys} for li, rs in per_layer.items()}
    lines = ['# U1a KV compressibility (real text, Qwen3-14B cache tensors)', '',
             'Lossless BDI: ratio = compressed / bf16 bytes (lower is better; 0.75 is the best a 4-bit delta can do).', '',
             '| tensor | grouping | b=2 mean / worst | b=3 mean / worst | b=4 mean / worst | escapes @best b |',
             '|---|---|---|---|---|---|']
    best = {}
    for t in ('K', 'V'):
        for gp in GROUPINGS:
            cells, bb = [], None
            for b in DELTA_BITS:
                vals = [m[f'{t}/{gp}/b{b}'] for m in mean_l.values()]
                mean, worst = sum(vals) / len(vals), max(vals)
                cells.append(f'{mean:.3f} / {worst:.3f}')
                if bb is None or mean < bb[1]:
                    bb = (b, mean, worst)
            esc = sum(m[f'{t}/{gp}/b{bb[0]}/esc'] for m in mean_l.values()) / len(mean_l)
            best[(t, gp)] = bb
            lines.append(f'| {t} | {gp} | ' + ' | '.join(cells) + f' | {esc:.2%} (b={bb[0]}) |')
    lines += ['', 'Lossy reference (relative error, mean over layers):', '',
              '| tensor | grouping | BFP 8-bit (≈ 0.53 of bf16) | BFP 6-bit (≈ 0.41) | FP8 e4m3 (0.5) |', '|---|---|---|---|---|']
    for t in ('K', 'V'):
        for gp in GROUPINGS:
            e = [sum(m[f'{t}/{gp}/{k}'] for m in mean_l.values()) / len(mean_l) for k in ('bfp8_err', 'bfp6_err')]
            f8 = sum(m[f'{t}/fp8_err'] for m in mean_l.values()) / len(mean_l)
            lines.append(f'| {t} | {gp} | {e[0]:.2e} | {e[1]:.2e} | {f8:.2e} |')
    lines += ['', '## Per layer (best grouping chan16, b = best for K / V)', '', '| layer | K ratio | V ratio |', '|---|---|---|']
    bk, bv = best[('K', 'chan16')][0], best[('V', 'chan16')][0]
    for li in sorted(mean_l):
        lines.append(f"| {li} | {mean_l[li][f'K/chan16/b{bk}']:.3f} | {mean_l[li][f'V/chan16/b{bv}']:.3f} |")
    # gate: K and V together (equal bytes) with the best lossless config for each
    kb = min((best[('K', gp)] for gp in GROUPINGS), key=lambda x: x[1])
    vb = min((best[('V', gp)] for gp in GROUPINGS), key=lambda x: x[1])
    mean_kv, worst_kv = (kb[1] + vb[1]) / 2, (kb[2] + vb[2]) / 2
    ok = mean_kv <= GATE_MEAN and worst_kv <= GATE_WORST
    lines += ['', f'**Gate U1a** (lossless K+V ≤ {GATE_MEAN:.2f} mean and ≤ {GATE_WORST:.2f} worst layer): '
              f'mean {mean_kv:.3f}, worst {worst_kv:.3f} → **{"PASS" if ok else "FAIL — U1 lossless route closed"}**. '
              f'End-to-end ceiling at the B1 boundary ≈ {(1 - mean_kv) / 2:.0%} of step time (KV ≈ half the bytes per step).']
    out.mkdir(parents=True, exist_ok=True)
    (out / 'kvcomp.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out / 'kvcomp.json').write_text(json.dumps({str(k): v for k, v in mean_l.items()}, indent=1), encoding='utf-8')
    print('\n'.join(lines))
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--sharegpt')
    src.add_argument('--text-file', nargs='+')
    p.add_argument('--lengths', type=int, nargs='+', default=[4096, 8192])
    p.add_argument('--samples', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=Path('results/primitives'))
    a = p.parse_args()

    import torch
    from kernels.capture_qk import build_ids, sharegpt_texts
    from kernels.pic_reuse import load_model
    tok, model = load_model(a.model)
    per_layer = defaultdict(list)
    for si in range(a.samples):
        if a.sharegpt:
            source = sharegpt_texts(a.sharegpt, tok, a.seed + si)
        else:
            text = '\n\n'.join(Path(f).read_text(encoding='utf-8', errors='replace') for f in a.text_file)
            source = iter([text] * 64)
        base = build_ids(tok, source, max(a.lengths))
        for L in a.lengths:
            with torch.inference_mode():
                out = model.model(input_ids=torch.tensor([base[:L]], device='cuda'), use_cache=True)
                cache = out.past_key_values
                nl = model.config.num_hidden_layers
                for li in range(nl):
                    k, v = cache_kv(cache, li)
                    per_layer[li].append(analyse_layer(k[0], v[0]))
            print(f'sample {si} L={L}: analysed {nl} layers', flush=True)
            del out, cache
            torch.cuda.empty_cache()
    report(per_layer, a.out)


if __name__ == '__main__':
    main()
