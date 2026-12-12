"""Real-text chat workload from ShareGPT-format conversations, for bench.serving (workload 'sharegpt').

Only the *user* turns come from the dataset; every assistant turn is the served model's own reply,
fed back as history by the client. So follow-up prompts are what a real chat client would send and
prefix caching sees realistic reuse. Generation stops naturally (no ignore_eos), capped at max_tokens.

Sessions arrive as a Poisson process at mult x BASE_RATE sessions/s; the next turn is sent an
exponential think time (mean THINK s) after the previous reply finishes. Rows:
  {id, tag='chat', user, max_tokens, at | parent, after}
Sessions are drawn in a fixed seeded order, so a higher mult replays a superset of a lower one.

Input: ShareGPT JSON ([{"conversations": [{"from": "human"|"gpt", "value": str}, ...]}, ...]).
A filtered copy (<data>.sessions.jsonl, user turns only) is cached next to it on first use.
"""
import json
import random
from pathlib import Path

BASE_RATE = 1.0     # sessions/s at mult=1 (same as the synthetic multiturn workload)
THINK = 10.0        # mean seconds between a reply and the user's next turn
MAX_TURNS = 8
MAX_CHARS = 6000    # skip conversations with a longer user message (~1.5k tokens)


def _sessions(path):
    path = Path(path)
    cache = path.with_name(path.name + '.sessions.jsonl')
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        # Split on '\n' only: str.splitlines() also breaks on U+2028/U+0085 etc., which
        # json.dumps(ensure_ascii=False) leaves raw and ShareGPT text contains.
        return [json.loads(l) for l in cache.read_text(encoding='utf-8').split('\n') if l.strip()]
    out = []
    for conv in json.loads(path.read_text(encoding='utf-8')):
        turns = conv.get('conversations') or conv.get('conversation') or []
        users = []
        for i, t in enumerate(turns):
            role = t.get('from') or t.get('role')
            text = (t.get('value') or t.get('content') or '').strip()
            want = 'human' if i % 2 == 0 else 'gpt'
            if role not in (want, {'human': 'user', 'gpt': 'assistant'}[want]):
                break                              # require strict user/assistant alternation
            if i % 2 == 0:
                if not text or len(text) > MAX_CHARS:
                    users = None
                    break
                users.append(text)
        if users:
            out.append(users[:MAX_TURNS])
    cache.write_text(''.join(json.dumps(u, ensure_ascii=False) + '\n' for u in out), encoding='utf-8')
    return out


def make_rows(path, mult, duration, seed=0, max_tokens=1024):
    sessions = _sessions(path)
    if not sessions:
        raise SystemExit(f'no usable conversations in {path}')
    order = list(range(len(sessions)))
    random.Random(seed).shuffle(order)
    arrivals, think = random.Random(seed + 1), random.Random(seed + 2)
    rows, t, k = [], 0.0, 0
    while True:
        t += arrivals.expovariate(BASE_RATE * mult)
        if t > duration:
            return rows
        parent = None
        for j, text in enumerate(sessions[order[k % len(order)]]):
            row = dict(id=len(rows), tag='chat', user=text, max_tokens=max_tokens)
            if j == 0:
                row['at'] = t
            else:
                row['parent'], row['after'] = parent, think.expovariate(1 / THINK)
            rows.append(row)
            parent = row['id']
        k += 1


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Print chat workload statistics.')
    p.add_argument('data')
    p.add_argument('--mult', type=float, default=1.0)
    p.add_argument('--duration', type=float, default=240)
    a = p.parse_args()
    s = _sessions(a.data)
    rows = make_rows(a.data, a.mult, a.duration)
    print(f'{len(s)} usable conversations; avg user turns {sum(map(len, s)) / len(s):.2f}; '
          f'probe: {sum("at" in r for r in rows)} sessions, {len(rows)} turns, '
          f'avg user chars {sum(len(r["user"]) for r in rows) / len(rows):.0f}')
