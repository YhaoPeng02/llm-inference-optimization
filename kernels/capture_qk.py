"""Capture post-RoPE Q/K from Qwen3-14B on real long text, for kernels/analyze_qk.py (K2a / K5a-1).

Runs one HF prefill per (text, context length) and records, for selected layers:
  k: all keys        [KVH, L, D]   (bf16)
  q: last --nq queries [H, nq, D]  (decode-like: the queries that would attend over the whole context)
Only the base model runs (no lm_head), so a 32k prefill fits on one A800 next to the 28 GB of bf16 weights.
Stop the vLLM server first; this needs the GPU memory.

Text sources (real text matters: bench/traces use random token ids, whose attention is meaningless):
  --sharegpt data/ShareGPT_V3_unfiltered_cleaned_split.json  conversations concatenated with the chat template
  --text-file a.txt [b.txt ...]                               long documents (repeated/truncated to length)

  python -m kernels.capture_qk --model /data/models/Qwen3-14B --sharegpt data/ShareGPT_V3_unfiltered_cleaned_split.json \
      --lengths 4096 8192 16384 32768 --samples 2 --out results/kernels/qk
"""
import argparse
import json
import random
from pathlib import Path

import torch

CAPTURE = {}          # layer_idx -> {'q': ..., 'k': ...}
STATE = dict(layers=set(), nq=64)


def _record(module, q, k):
    li = getattr(module, 'layer_idx', None)
    if li in STATE['layers']:
        # q [B, H, L, D], k [B, KVH, L, D] after RoPE (k before GQA repeat)
        CAPTURE[li] = dict(q=q[0, :, -STATE['nq']:].detach().to(torch.bfloat16).cpu(),
                           k=k[0].detach().to(torch.bfloat16).cpu())


def install_hooks(model):
    """Preferred: wrap modeling_qwen3.apply_rotary_pos_emb (attention stays plain SDPA, masks untouched) and track
    the current layer with forward pre-hooks. Fallback: a registered attention function that records, then SDPA."""
    import transformers.models.qwen3.modeling_qwen3 as mq
    if hasattr(mq, 'apply_rotary_pos_emb'):
        orig = mq.apply_rotary_pos_emb
        current = {}

        def patched(q, k, *a, **kw):
            q2, k2 = orig(q, k, *a, **kw)
            if 'm' in current:
                _record(current['m'], q2, k2)
            return q2, k2

        mq.apply_rotary_pos_emb = patched
        n = 0
        for m in model.modules():
            if type(m).__name__ == 'Qwen3Attention':
                m.register_forward_pre_hook(lambda mod, args: current.__setitem__('m', mod))
                n += 1
        if n:
            return 'rope_patch'
        mq.apply_rotary_pos_emb = orig
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def capture_attention(module, query, key, value, attention_mask, **kw):
        _record(module, query, key)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)

    AttentionInterface.register('capture_sdpa', capture_attention)
    for m in model.modules():
        if hasattr(m, 'config') and hasattr(m.config, '_attn_implementation'):
            m.config._attn_implementation = 'capture_sdpa'
    return 'attention_interface'


def sharegpt_texts(path, tok, seed):
    convs = json.loads(Path(path).read_text(encoding='utf-8'))
    random.Random(seed).shuffle(convs)
    role = {'human': 'user', 'gpt': 'assistant', 'user': 'user', 'assistant': 'assistant'}
    for c in convs:
        msgs = [dict(role=role.get(t.get('from'), 'user'), content=t.get('value', '')) for t in c.get('conversations', [])]
        if len(msgs) >= 2:
            yield tok.apply_chat_template(msgs, tokenize=False)


def build_ids(tok, source, length):
    """Concatenate texts until `length` tokens."""
    ids = []
    for text in source:
        ids += tok(text, add_special_tokens=False)['input_ids']
        if len(ids) >= length:
            return ids[:length]
    raise SystemExit(f'text source exhausted before {length} tokens')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--sharegpt')
    src.add_argument('--text-file', nargs='+')
    p.add_argument('--lengths', type=int, nargs='+', default=[4096, 8192, 16384, 32768])
    p.add_argument('--samples', type=int, default=2, help='independent texts per length')
    p.add_argument('--layers', type=int, nargs='+', default=[0, 6, 12, 20, 28, 34, 39])   # Qwen3-14B has 40 layers (0..39)
    p.add_argument('--nq', type=int, default=64, help='last N query positions to keep')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=Path('results/kernels/qk'))
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    model.to('cuda').eval()
    how = install_hooks(model)
    STATE.update(layers=set(a.layers), nq=a.nq)
    a.out.mkdir(parents=True, exist_ok=True)
    print(f'hooks: {how}; layers {sorted(STATE["layers"])}', flush=True)

    for si in range(a.samples):
        if a.sharegpt:
            source = sharegpt_texts(a.sharegpt, tok, a.seed + si)
        else:
            text = '\n\n'.join(Path(f).read_text(encoding='utf-8', errors='replace') for f in a.text_file)
            source = iter([text] * 64)
        base = build_ids(tok, source, max(a.lengths))
        for L in a.lengths:
            CAPTURE.clear()
            ids = torch.tensor([base[:L]], device='cuda')
            with torch.inference_mode():
                model.model(input_ids=ids, use_cache=False)  # base model only: no 32k x 152k logits
            missing = STATE['layers'] - set(CAPTURE)
            if missing:
                raise SystemExit(f'hooks did not capture layers {sorted(missing)} (transformers version changed?)')
            f = a.out / f'qk_L{L}_s{si}.pt'
            torch.save(dict(layers=dict(CAPTURE), q_pos=torch.arange(L - a.nq, L),
                            meta=dict(model=a.model, L=L, sample=si, source='sharegpt' if a.sharegpt else 'text',
                                      hooks=how)), f)
            print(f'saved {f}  ({len(CAPTURE)} layers)', flush=True)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
