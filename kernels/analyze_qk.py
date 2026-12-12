"""K2a / K5a-1 offline analysis on captured post-RoPE Q/K (see docs/plan_tier1_kv.md).

K2a  Quest-style training-free sparse block retrieval: per 16-token block keep channel-wise Key min/max;
     score ub(q, b) = sum_d max(q_d * kmin_d, q_d * kmax_d), shared within a GQA group (max over its Q heads),
     always keep the sink block and the most recent blocks, read Top-K. Report attention-mass recall vs budget,
     plus an oracle that picks blocks by true attention mass (the ceiling for any block selector).
K5a  Speculative online softmax: walk keys tile by tile (restarting at every split-KV chunk) and count tiles whose
     max exceeds the running max by more than tau (tau = 0: strict; tau = ln 256: lazy rescale, still exact).

Input: files written by kernels/capture_qk.py, each a dict
  {'layers': {layer_idx: {'q': [H, nq, D], 'k': [KVH, L, D]}}, 'q_pos': [nq] absolute positions, 'meta': {...}}

  python -m kernels.analyze_qk results/kernels/qk/*.pt --out results/kernels/analysis
"""
import argparse
import json
import math
from pathlib import Path

import torch

BLOCK = 16


def _group_scores(q, k, q_pos):
    """q [G, nq, D], k [L, D] -> causal softmax probs [G, nq, L] (fp32)."""
    d = q.shape[-1]
    s = torch.einsum('gqd,ld->gql', q.float(), k.float()) / math.sqrt(d)
    L = k.shape[0]
    mask = torch.arange(L, device=k.device)[None, :] > q_pos[:, None]  # [nq, L] future keys
    s = s.masked_fill(mask[None], float('-inf'))
    return s


def block_minmax(k):
    """k [L, D] -> kmin, kmax [nb, D] over 16-token blocks (last block may be partial)."""
    L, D = k.shape
    nb = (L + BLOCK - 1) // BLOCK
    pad = nb * BLOCK - L
    kf = k.float()
    if pad:
        kmin = torch.cat([kf, kf[-1:].expand(pad, D)]).view(nb, BLOCK, D).amin(1)
        kmax = torch.cat([kf, kf[-1:].expand(pad, D)]).view(nb, BLOCK, D).amax(1)
    else:
        kmin, kmax = kf.view(nb, BLOCK, D).amin(1), kf.view(nb, BLOCK, D).amax(1)
    return kmin, kmax


def block_mass(probs, L):
    """probs [G, nq, L] -> [G, nq, nb] attention mass per block."""
    G, nq, _ = probs.shape
    nb = (L + BLOCK - 1) // BLOCK
    pad = nb * BLOCK - L
    if pad:
        probs = torch.cat([probs, probs.new_zeros(G, nq, pad)], -1)
    return probs.view(G, nq, nb, BLOCK).sum(-1)


def select_topk(score, valid_nb, budget, n_recent):
    """score [nq, nb] (group-shared) -> bool mask [nq, nb]: sink + recent + top-`budget` of the rest.
    valid_nb [nq]: number of blocks visible to each query (causal)."""
    nq, nb = score.shape
    idx = torch.arange(nb, device=score.device)[None, :]
    visible = idx < valid_nb[:, None]
    forced = (idx == 0) | ((idx >= valid_nb[:, None] - n_recent) & visible)
    s = score.masked_fill(~visible | forced, float('-inf'))
    k = min(budget, nb)
    sel = torch.zeros_like(visible)
    if k > 0:
        top = s.topk(k, dim=-1).indices
        sel.scatter_(1, top, True)
        sel &= torch.isfinite(s)  # fewer candidates than k: drop the -inf picks
    return sel | forced


def quest_layer(q, k, q_pos, group, fracs, n_recent=2):
    """One layer. q [H, nq, D], k [KVH, L, D]. Returns {frac: dict(recall_mean, recall_p5, oracle_mean, oracle_p5, read_frac)}."""
    H, nq, D = q.shape
    KVH, L, _ = k.shape
    nb = (L + BLOCK - 1) // BLOCK
    valid_nb = (q_pos // BLOCK) + 1
    out = {f: dict(rec=[], orc=[], read=[]) for f in fracs}
    for g in range(KVH):
        qg = q[g * group:(g + 1) * group]
        s = _group_scores(qg, k[g], q_pos)
        probs = torch.softmax(s, -1)
        mass = block_mass(probs, L)                              # [G, nq, nb]
        kmin, kmax = block_minmax(k[g])
        ub = torch.maximum(qg.float()[..., None, :] * kmin, qg.float()[..., None, :] * kmax).sum(-1)  # [G, nq, nb]
        quest_score = ub.amax(0)                                 # group-shared
        oracle_score = mass.amax(0)
        for f in fracs:
            budget = max(1, int(round(f * nb)))
            for score, key in ((quest_score, 'rec'), (oracle_score, 'orc')):
                sel = select_topk(score, valid_nb, budget, n_recent)  # [nq, nb]
                rec = (mass * sel[None]).sum(-1)                 # [G, nq]
                out[f][key].append(rec.amin(0))                  # worst head in the group
            out[f]['read'].append(sel.sum(-1).float() / valid_nb.float())
    res = {}
    for f, d in out.items():
        rec, orc, read = (torch.cat(d[x]) for x in ('rec', 'orc', 'read'))
        res[f] = dict(recall_mean=rec.mean().item(), recall_p5=rec.quantile(0.05).item(),
                      oracle_mean=orc.mean().item(), oracle_p5=orc.quantile(0.05).item(),
                      read_frac=read.mean().item())
    return res


def rollback_layer(q, k, q_pos, group, tiles, chunks, taus):
    """Fraction of tiles (after the first in each split-KV chunk) whose max exceeds running max + tau."""
    H, nq, D = q.shape
    KVH = k.shape[0]
    res = {}
    scores = [_group_scores(q[g * group:(g + 1) * group], k[g], q_pos) for g in range(KVH)]
    s_all = torch.cat(scores)                                    # [H, nq, L]
    L = s_all.shape[-1]
    for t in tiles:
        for c in chunks:
            if c % t:
                continue
            nt = (L + t - 1) // t
            pad = nt * t - L
            s = torch.cat([s_all, s_all.new_full((H, nq, pad), float('-inf'))], -1) if pad else s_all
            tmax = s.view(H, nq, nt, t).amax(-1)                 # [H, nq, nt]
            per_chunk = c // t
            tile_idx = torch.arange(nt, device=s.device)
            first_in_chunk = (tile_idx % per_chunk) == 0
            # running max within each chunk, excluding the current tile
            run = tmax.clone()
            for i in range(1, nt):
                if not first_in_chunk[i]:
                    run[..., i] = torch.maximum(run[..., i - 1], tmax[..., i])
            prev = torch.cat([tmax.new_full((H, nq, 1), float('-inf')), run[..., :-1]], -1)
            live = torch.isfinite(tmax) & ~first_in_chunk[None, None, :] & torch.isfinite(prev)
            for tau in taus:
                ev = (tmax > prev + tau) & live
                res[f't{t}_c{c}_tau{tau:.2f}'] = dict(rate=(ev.sum() / live.sum().clamp(min=1)).item(),
                                                    tiles=int(live.sum().item()))
    return res


def analyze_file(path, fracs, tiles, chunks, taus, device):
    data = torch.load(path, map_location=device)
    q_pos = data['q_pos'].to(device)
    rows = []
    for li, t in sorted(data['layers'].items()):
        q, k = t['q'].to(device), t['k'].to(device)
        group = q.shape[0] // k.shape[0]
        rows.append(dict(file=Path(path).name, layer=int(li), ctx=int(k.shape[1]),
                         quest=quest_layer(q, k, q_pos, group, fracs),
                         rollback=rollback_layer(q, k, q_pos, group, tiles, chunks, taus)))
    return rows


def write_report(rows, out, fracs):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'analysis.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    lines = ['# K2a / K5a-1 offline analysis', '',
             '## K2a: attention-mass recall vs block budget (worst Q head in each GQA group)', '',
             'Gate: at budget <= 25% of blocks, Quest recall p5 >= 0.95 on every layer and context length.', '',
             '| ctx | layer | ' + ' | '.join(f'{f:.0%} quest mean/p5 (oracle p5)' for f in fracs) + ' |',
             '|---|---|' + '---|' * len(fracs)]
    for r in sorted(rows, key=lambda r: (r['ctx'], r['layer'])):
        cells = [f"{r['quest'][f]['recall_mean']:.3f}/{r['quest'][f]['recall_p5']:.3f} ({r['quest'][f]['oracle_p5']:.3f})"
                 for f in fracs]
        lines.append(f"| {r['ctx']} | {r['layer']} | " + ' | '.join(cells) + ' |')
    keys = sorted({k for r in rows for k in r['rollback']})
    lines += ['', '## K5a-1: speculative softmax rollback rate (tiles needing rescale)', '',
              'Gate: rollback rate <= 5%. tau=0 strict; tau=5.55 (ln 256) lazy rescale.', '',
              '| setting | mean rate | max rate (over layers/files) |', '|---|---|---|']
    for k in keys:
        rates = [r['rollback'][k]['rate'] for r in rows if k in r['rollback']]
        lines.append(f'| {k} | {sum(rates) / len(rates):.4f} | {max(rates):.4f} |')
    (out / 'analysis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', nargs='+')
    p.add_argument('--out', type=Path, default=Path('results/kernels/analysis'))
    p.add_argument('--fracs', type=float, nargs='+', default=[1 / 16, 1 / 8, 1 / 4, 1 / 2])
    p.add_argument('--tiles', type=int, nargs='+', default=[64, 128])
    p.add_argument('--chunks', type=int, nargs='+', default=[512, 2048])
    p.add_argument('--taus', type=float, nargs='+', default=[0.0, math.log(256)])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    rows = []
    for f in a.files:
        print('analyzing', f, flush=True)
        rows += analyze_file(f, a.fracs, a.tiles, a.chunks, a.taus, a.device)
    print(write_report(rows, a.out, a.fracs))


if __name__ == '__main__':
    main()
