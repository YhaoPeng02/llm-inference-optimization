"""Generate small open-loop smoke traces from simulator workloads (not benchmark results)."""
import argparse
import heapq
import json
import random
from pathlib import Path
from kvsim.workload import Agent, Mixed, MultiTurn, ParallelSampling, SharedPrefix


def rows(name, seed):
    bs = 16
    w = {'agent': lambda: Agent(bs, seed, n_sessions=1, turns=(2, 2)),
         'mixed': lambda: Mixed(bs, seed, scale=.003),
         'multiturn': lambda: MultiTurn(bs, seed, n_sessions=2, turns=(2, 3)),
         'shared_prefix': lambda: SharedPrefix(bs, seed, n_reqs=8, n_prefix=2),
         'parallel_sampling': lambda: ParallelSampling(bs, seed, n_groups=2, n=4)}[name]()
    queue = [(r.arrival, r.rid, r) for r in w.initial()]
    heapq.heapify(queue)
    while queue:
        at, _, r = heapq.heappop(queue)
        if r.gang and r is not r.gang.members[0]:
            continue
        # Materialize shared full blocks identically; synthesize the partial tail.
        prompt = []
        for h in r.hashes[:r.prompt_len // bs]:
            prompt.extend(random.Random(h).choices(range(256, 30000), k=bs))
        prompt.extend(random.Random(r.rid).choices(range(256, 30000), k=r.prompt_len % bs))
        row = dict(at=at, prompt=prompt, max_tokens=r.max_new, tag=r.tag)
        if r.gang:
            # HTTP n uses one max_tokens for all branches, unlike simulator lengths.
            row.update(n=len(r.gang.members), temperature=.8, seed=seed+r.rid)
        yield row
        # Freeze follow-up times using zero service time; histories are synthetic.
        for child in w.on_finish(r, at):
            heapq.heappush(queue, (child.arrival, child.rid, child))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=Path('bench/traces'))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in ('agent', 'mixed', 'multiturn', 'shared_prefix', 'parallel_sampling'):
        with (a.out / (name+'.jsonl')).open('x', encoding='utf-8') as f:
            for row in rows(name, a.seed):
                f.write(json.dumps(row, separators=(',', ':'))+'\n')
