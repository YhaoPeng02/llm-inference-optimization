"""U4b (docs/plan_u_primitives.md): accuracy of reusing a chunk's KV under a different dynamic header.

Prompt = header + body C (real text) + tail T (the next tokens of the same text). Two headers A and B with different
content AND length (timestamp / request id / role, the discussion doc's case). Truth = one full forward of B + C + T.
Approximations reuse C's KV computed after header A:
  noshift     reuse as is (positions still those under A)
  deltarope   re-rotate K by (len B - len A)  == storing pre-RoPE K and rotating on load (the doc's proposal)
  deltarope+rN  as deltarope, but the first N tokens of C are recomputed under B (attention-sink style partial recompute)
  exactpath   C recomputed under B through the same incremental-cache code path (numerical noise floor of the harness)
Only layer 0's K/V are context-independent; deeper layers depend on the header through attention, so deltarope is NOT
exact in general -- this script measures by how much.

Metrics on the tail positions: mean KL(truth || approx), top-1 agreement; plus per-layer relative error of C's K and V.

  python -m kernels.pic_reuse --model /data/models/Qwen3-14B \
      --sharegpt data/ShareGPT_V3_unfiltered_cleaned_split.json --body 2048 4096 --pairs 3 --out results/primitives
"""
import argparse
import json
import random
from pathlib import Path

GATE_TOP1, GATE_KL = 0.99, 0.01


def headers(rng):
    def one():
        ts = f'{rng.randint(2024, 2027)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}'
        rid = ''.join(rng.choice('0123456789abcdef') for _ in range(rng.choice((8, 16, 32))))
        role = rng.choice(('admin', 'guest', 'premium user', 'internal tester'))
        return (f'<|im_start|>system\nCurrent time: {ts}. Request id: {rid}. User role: {role}.\n'
                f'You are a helpful assistant.<|im_end|>\n<|im_start|>user\n')
    return one(), one()


def load_model(path):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {'dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype': torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(path, attn_implementation='sdpa', **kw).to('cuda').eval()
    return AutoTokenizer.from_pretrained(path), model


def kv_list(cache, n_layers):
    from kernels.kv_compress import cache_kv
    return [cache_kv(cache, i) for i in range(n_layers)]


def make_cache(kvs, config=None):
    from transformers import DynamicCache
    try:
        c = DynamicCache(config=config) if config is not None else DynamicCache()
    except TypeError:                                   # older transformers: no config argument
        c = DynamicCache()
    for i, (k, v) in enumerate(kvs):
        c.update(k.clone(), v.clone(), i)
    return c


def rotate(k, delta, rotary):
    """Rotate post-RoPE keys [1, H, L, D] by a constant position offset."""
    import torch
    from transformers.models.qwen3.modeling_qwen3 import rotate_half
    pos = torch.tensor([[delta]], device=k.device)
    cos, sin = rotary(k, pos)                       # [1, 1, D]
    cos, sin = cos[:, None].to(k.dtype), sin[:, None].to(k.dtype)
    return (k.float() * cos.float() + rotate_half(k.float()) * sin.float()).to(k.dtype)


def run_case(model, ids_a, ids_b, body, tail, recompute):
    import torch
    m, n_layers = model.model, model.config.num_hidden_layers
    dev = 'cuda'
    T = torch.tensor
    a, b, c, nt = len(ids_a), len(ids_b), len(body), len(tail)

    def logits_of(hidden):
        return model.lm_head(hidden[:, -nt:]).float().log_softmax(-1)

    with torch.inference_mode():
        full = m(input_ids=T([ids_b + body + tail], device=dev), use_cache=True)
        truth = logits_of(full.last_hidden_state)
        true_c = [(k[:, :, b:b + c], v[:, :, b:b + c]) for k, v in kv_list(full.past_key_values, n_layers)]
        del full
        cache_b = kv_list(m(input_ids=T([ids_b], device=dev), use_cache=True).past_key_values, n_layers)
        cache_b = [(k.clone(), v.clone()) for k, v in cache_b]
        out_a = m(input_ids=T([ids_a + body], device=dev), use_cache=True)
        reused = [(k[:, :, a:a + c].clone(), v[:, :, a:a + c].clone()) for k, v in kv_list(out_a.past_key_values, n_layers)]
        del out_a

        def finish(cache, start):
            pos = torch.arange(start, start + nt, device=dev)[None]
            h = m(input_ids=T([tail], device=dev), past_key_values=cache, position_ids=pos, use_cache=True)
            return logits_of(h.last_hidden_state)

        def with_reuse(kvs_c, r):
            cache = make_cache(cache_b, model.config)
            if r:
                pos = torch.arange(b, b + r, device=dev)[None]
                m(input_ids=T([body[:r]], device=dev), past_key_values=cache, position_ids=pos, use_cache=True)
            for i, (k, v) in enumerate(kvs_c):
                cache.update(k[:, :, r:], v[:, :, r:], i)
            return finish(cache, b + c)

        rotated = [(rotate(k, b - a, m.rotary_emb), v) for k, v in reused]
        variants = {'noshift': with_reuse(reused, 0), 'deltarope': with_reuse(rotated, 0)}
        for r in recompute:
            if r < c:
                variants[f'deltarope+r{r}'] = with_reuse(rotated, r)
        cache = make_cache(cache_b, model.config)
        m(input_ids=T([body], device=dev), past_key_values=cache,
          position_ids=torch.arange(b, b + c, device=dev)[None], use_cache=True)
        variants['exactpath'] = finish(cache, b + c)

        res = {}
        top_t = truth.argmax(-1)
        for name, lp in variants.items():
            kl = (truth.exp() * (truth - lp)).sum(-1).mean().item()
            res[name] = dict(kl=kl, top1=(lp.argmax(-1) == top_t).float().mean().item())
        layer_err = {}
        for i in sorted({0, 1, 2, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1}):
            (tk, tv), (rk, rv) = true_c[i], rotated[i]
            layer_err[i] = dict(k=((rk.float() - tk.float()).norm() / tk.float().norm()).item(),
                                v=((rv.float() - tv.float()).norm() / tv.float().norm()).item())
        res['layer_err'] = layer_err
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--sharegpt')
    src.add_argument('--text-file', nargs='+')
    p.add_argument('--body', type=int, nargs='+', default=[2048, 4096])
    p.add_argument('--tail', type=int, default=64)
    p.add_argument('--recompute', type=int, nargs='+', default=[16, 64, 256])
    p.add_argument('--pairs', type=int, default=3, help='header pairs (each on a different text) per body length')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=Path('results/primitives'))
    a = p.parse_args()

    import torch
    from kernels.capture_qk import build_ids, sharegpt_texts
    tok, model = load_model(a.model)
    rng = random.Random(a.seed)
    rows = []
    for body_len in a.body:
        for pi in range(a.pairs):
            if a.sharegpt:
                source = sharegpt_texts(a.sharegpt, tok, a.seed + 100 * body_len + pi)
            else:
                text = '\n\n'.join(Path(f).read_text(encoding='utf-8', errors='replace') for f in a.text_file)
                source = iter([text] * 64)
            ids = build_ids(tok, source, body_len + a.tail + 64 * pi)[64 * pi:]
            body, tail = ids[:body_len], ids[body_len:body_len + a.tail]
            while True:
                ha, hb = headers(rng)
                ia = tok(ha, add_special_tokens=False)['input_ids']
                ib = tok(hb, add_special_tokens=False)['input_ids']
                if len(ia) != len(ib):
                    break
            res = run_case(model, ia, ib, body, tail, a.recompute)
            rows.append(dict(body=body_len, pair=pi, len_a=len(ia), len_b=len(ib), **res))
            print(f'body {body_len} pair {pi} (|A|={len(ia)}, |B|={len(ib)}): '
                  + '  '.join(f'{k} KL={v["kl"]:.4f} top1={v["top1"]:.3f}' for k, v in res.items() if k != 'layer_err'),
                  flush=True)
            torch.cuda.empty_cache()

    names = [k for k in rows[0] if isinstance(rows[0][k], dict) and 'kl' in rows[0][k]]
    lines = ['# U4b position-independent chunk reuse under a different dynamic header', '',
             f'{len(rows)} cases; tail = {a.tail} tokens. exactpath = noise floor of the incremental-cache harness.', '',
             '| body | variant | mean KL | worst KL | mean top-1 | worst top-1 |', '|---|---|---|---|---|---|']
    for body_len in a.body:
        rs = [r for r in rows if r['body'] == body_len]
        for n in names:
            kl = [r[n]['kl'] for r in rs]
            t1 = [r[n]['top1'] for r in rs]
            lines.append(f'| {body_len} | {n} | {sum(kl) / len(kl):.4f} | {max(kl):.4f} | {sum(t1) / len(t1):.3f} | {min(t1):.3f} |')
    lines += ['', '## Relative error of reused (delta-RoPE) C keys/values vs truth, by layer (mean over cases)', '',
              '| layer | K | V |', '|---|---|---|']
    for li in rows[0]['layer_err']:
        k = sum(r['layer_err'][li]['k'] for r in rows) / len(rows)
        v = sum(r['layer_err'][li]['v'] for r in rows) / len(rows)
        lines.append(f'| {li} | {k:.3e} | {v:.3e} |')

    def ok(n):
        return all(r[n]['top1'] >= GATE_TOP1 for r in rows) and sum(r[n]['kl'] for r in rows) / len(rows) <= GATE_KL
    lines += ['', f'**Gate U4b** (every case top-1 ≥ {GATE_TOP1}, mean KL ≤ {GATE_KL}): deltarope → '
              f'**{"PASS" if ok("deltarope") else "FAIL"}**; first passing partial-recompute variant: '
              f'**{next((n for n in names if n.startswith("deltarope+") and ok(n)), "none")}**.',
              '(Layer 0 error should be ~bf16 rounding: only layer 0 is context-independent; growth with depth is the '
              'header leaking into C through attention.)']
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'pic.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    (a.out / 'pic.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
