"""Serving workloads for vLLM benchmarks, built from the kvsim generators.

make_rows(name, mult, duration, seed) returns requests whose openers arrive within `duration`
seconds at `mult` x the kvsim default arrival rate. Rows:
  {id, tag, prompt (token ids), max_tokens, [n, temperature, seed],
   at      -- opener arrival time (s), or
   parent, after -- follow-up turn: send `after` seconds after request `parent` finishes}
Token ids are synthetic; blocks shared in kvsim (system prompts, earlier turns) are shared here too,
so prefix-cache reuse matches the simulator. Earlier turns' *outputs* are synthetic, not what the
model generated, so only the prompt side of history is reusable (same as the simulator's hashes).
"""
import heapq
import math
import random

from kvsim.workload import Agent, Mixed, MultiTurn, ParallelSampling, SharedPrefix

BS = 16
# kvsim default opener rates at mult=1 (sessions/s, requests/s or groups/s).
BASE = {'multiturn': 1.0, 'shared_prefix': 8.0, 'parallel_sampling': 0.5, 'agent': 0.2, 'mixed': None}
NAMES = tuple(BASE)
# U4a (docs/plan_u_primitives.md): '<workload>.hdr' prepends a per-request dynamic header (timestamp / request_id
# stand-in, 7-40 tokens, never a multiple-of-16 shift by design) to every prompt; '<workload>.hdrtail' appends the
# same header instead. Not in NAMES, so default benchmark runs are unchanged.
HEADER_MODES = ('hdr', 'hdrtail')
HEADER_BASES = ('agent', 'multiturn', 'shared_prefix')
VARIANT_NAMES = tuple(f'{b}.{m}' for b in HEADER_BASES for m in HEADER_MODES)


def _workload(name, mult, duration, seed):
    # 30% more openers than the window needs; rows past `duration` are dropped below.
    def count(rate):
        return max(1, math.ceil(rate * mult * duration * 1.3))
    if name == 'multiturn':
        return MultiTurn(BS, seed, n_sessions=count(1.0), rate=1.0 * mult)
    if name == 'shared_prefix':
        return SharedPrefix(BS, seed, n_reqs=count(8.0), rate=8.0 * mult)
    if name == 'parallel_sampling':
        return ParallelSampling(BS, seed, n_groups=count(0.5), rate=0.5 * mult)
    if name == 'agent':
        return Agent(BS, seed, n_sessions=count(0.2), rate=0.2 * mult)
    if name == 'mixed':
        # Mixed: counts 300c/2000c/150c at rates m/8m/0.5m -> window ~300c/m.
        return Mixed(BS, seed, scale=1.0, rate_mult=mult, count_mult=duration * mult * 1.3 / 300)
    raise ValueError(f'unknown workload {name!r}; choose from {NAMES}')


def _prompt(r):
    ids = []
    for h in r.hashes[:r.prompt_len // BS]:
        ids.extend(random.Random(h).choices(range(256, 30000), k=BS))
    ids.extend(random.Random(r.rid).choices(range(256, 30000), k=r.prompt_len % BS))
    return ids


def header_tokens(seed, row_id):
    rng = random.Random(f'hdr/{seed}/{row_id}')
    return rng.choices(range(30000, 60000), k=rng.randint(7, 40))   # disjoint from body ids (256..30000)


def make_rows(name, mult, duration, seed=0):
    base, _, mode = name.partition('.')
    if mode:
        if mode not in HEADER_MODES or base not in HEADER_BASES:
            raise ValueError(f'unknown workload {name!r}; variants: {VARIANT_NAMES}')
        rows = make_rows(base, mult, duration, seed)
        for r in rows:
            h = header_tokens(seed, r['id'])
            r['prompt'] = h + r['prompt'] if mode == 'hdr' else r['prompt'] + h
            r['tag'] = f"{r['tag']}.{mode}"
        return rows
    w = _workload(name, mult, duration, seed)
    # Expand session chains with zero service time; the client re-times follow-ups at run time.
    queue = [(r.arrival, r.rid, r, None) for r in w.initial() if r.arrival <= duration]
    heapq.heapify(queue)
    rows, row_of = [], {}
    while queue:
        at, _, r, parent = heapq.heappop(queue)
        if r.gang and r is not r.gang.members[0]:
            continue
        row = dict(id=len(rows), tag=r.tag, prompt=_prompt(r), max_tokens=r.max_new)
        if parent is None:
            row['at'] = at
        else:
            row['parent'], row['after'] = row_of[parent.rid], at - parent.arrival
        if r.gang:
            row.update(n=len(r.gang.members), temperature=.8, seed=seed + r.rid)
        row_of[r.rid] = row['id']
        rows.append(row)
        for child in w.on_finish(r, at):
            heapq.heappush(queue, (child.arrival, child.rid, child, r))
    return rows


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Print workload statistics.')
    p.add_argument('--mult', type=float, default=1.0)
    p.add_argument('--duration', type=float, default=60)
    a = p.parse_args()
    for n in NAMES:
        rows = make_rows(n, a.mult, a.duration)
        pl = [len(r['prompt']) for r in rows]
        print(f"{n:18s} requests={len(rows):5d} openers={sum('at' in r for r in rows):5d} "
              f"prompt avg={sum(pl) / len(pl):7.0f} max={max(pl):6d} "
              f"out avg={sum(r['max_tokens'] for r in rows) / len(rows):5.0f}")
