"""Online-serving benchmark for an OpenAI-compatible server (vLLM): load probes, SLO check, λ* search.

  python -m bench.serving search --model qwen3-14b --out results/vllm/B0 [--workloads mixed agent ...]
  python -m bench.serving sweep  --model qwen3-14b --out results/vllm/B0 --mults 0.5 1 2

A probe replays bench.load.make_rows(workload, mult, duration): openers at their arrival times,
session follow-ups `after` seconds after the previous turn actually finishes, no new sends after
`duration`. Requests sent in [warmup, duration] are scored; anything unfinished at duration+drain
counts as an error. Each probe starts from an idle server with an empty prefix cache.

Synthetic workloads (bench.load): /v1/completions with token-id prompts and ignore_eos, so every
choice is exactly max_tokens long (checked against usage). Workload 'sharegpt' (bench.chatload):
/v1/chat/completions with real text, the model's own replies fed back as history, natural stop;
the token count comes from usage. Per choice: TTFT = first chunk with content;
TPOT = (last - first) / (tokens - 1). With speculative decoding one chunk may carry several tokens.
SLO: no errors, P99 TTFT <= --ttft, P99 TPOT <= --tpot. λ* = offered req/s of the highest passing probe.
"""
import argparse
import asyncio
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

from bench import chatload
from bench.load import NAMES, VARIANT_NAMES, make_rows

CHAT = 'sharegpt'


# ---------------------------------------------------------------- client
async def _send(client, url, model, row, res):
    payload = dict(model=model, prompt=row['prompt'], max_tokens=row['max_tokens'],
                   temperature=row.get('temperature', 0), ignore_eos=True, stream=True,
                   stream_options={'include_usage': True})
    payload.update({k: row[k] for k in ('n', 'seed') if k in row})
    n = row.get('n', 1)
    res.update(first=[None] * n, last=[None] * n, chunks=[0] * n)
    sent = time.monotonic()
    async with client.stream('POST', url + '/v1/completions', json=payload) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f'HTTP {resp.status_code}: {(await resp.aread())[:300]!r}')
        async for line in resp.aiter_lines():
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                res['done'] = True
                break
            obj = json.loads(data)
            t = time.monotonic() - sent
            for c in obj.get('choices') or ():
                i = c['index']
                if res['first'][i] is None:
                    res['first'][i] = t
                res['last'][i] = t
                res['chunks'][i] += 1
            if obj.get('usage'):
                res['usage'] = obj['usage']
    if not res.get('done'):
        raise RuntimeError('stream ended before [DONE]')


async def _send_chat(client, url, model, row, res, messages, thinking):
    payload = dict(model=model, messages=messages, max_tokens=row['max_tokens'], temperature=0,
                   stream=True, stream_options={'include_usage': True},
                   chat_template_kwargs={'enable_thinking': thinking})
    res.update(first=[None], last=[None], chunks=[0])
    text = []
    sent = time.monotonic()
    async with client.stream('POST', url + '/v1/chat/completions', json=payload) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f'HTTP {resp.status_code}: {(await resp.aread())[:300]!r}')
        async for line in resp.aiter_lines():
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                res['done'] = True
                break
            obj = json.loads(data)
            t = time.monotonic() - sent
            for c in obj.get('choices') or ():
                delta = c.get('delta') or {}
                piece = delta.get('content') or ''
                if piece or delta.get('reasoning_content') or delta.get('reasoning'):
                    if res['first'][0] is None:
                        res['first'][0] = t
                    res['last'][0] = t
                    res['chunks'][0] += 1
                text.append(piece)
                if c.get('finish_reason'):
                    res['finish'] = c['finish_reason']
            if obj.get('usage'):
                res['usage'] = obj['usage']
    if not res.get('done'):
        raise RuntimeError('stream ended before [DONE]')
    u = res.get('usage') or {}
    if 'completion_tokens' not in u:
        raise RuntimeError('no usage in stream')
    if res['first'][0] is None:
        raise RuntimeError('empty reply')
    res['tokens'] = [u['completion_tokens']]
    res['prompt_len'] = u.get('prompt_tokens', 0)
    return ''.join(text)


async def run_probe(rows, url, model, duration, drain, raw=None, thinking=False):
    """Replay rows; return one result dict per sent request (times in s relative to probe start)."""
    import httpx
    children = defaultdict(list)
    for r in rows:
        if 'parent' in r:
            children[r['parent']].append(r)
    results, tasks, history = [], set(), {}
    loop = asyncio.get_running_loop()
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=30), limits=limits) as client:
        start = loop.time()

        def spawn(row, when):
            if when - start <= duration:
                t = asyncio.ensure_future(one(row, when))
                tasks.add(t)

        async def one(row, when):
            await asyncio.sleep(max(0.0, when - loop.time()))
            res = dict(id=row['id'], tag=row['tag'], n=row.get('n', 1), max_tokens=row['max_tokens'],
                       prompt_len=len(row.get('prompt', ())), scheduled=when - start, sent=loop.time() - start)
            results.append(res)
            try:
                if 'user' in row:
                    messages = history.pop(row.get('parent'), []) + [dict(role='user', content=row['user'])]
                    reply = await _send_chat(client, url, model, row, res, messages, thinking)
                    if children[row['id']]:
                        history[row['id']] = messages + [dict(role='assistant', content=reply)]
                else:
                    await _send(client, url, model, row, res)
                    res['tokens'] = [res['max_tokens']] * res['n']
                    got = (res.get('usage') or {}).get('completion_tokens')
                    if got is not None and got != res['n'] * res['max_tokens']:
                        res['error'] = f"completion_tokens {got} != {res['n'] * res['max_tokens']}"
            except asyncio.CancelledError:
                res['error'] = 'timeout (unfinished at duration+drain)'
                raise
            except Exception as exc:  # noqa: BLE001 - every failure is a scored error
                res['error'] = f'{type(exc).__name__}: {exc}'
            finally:
                res['elapsed'] = loop.time() - start - res['sent']
                if raw:
                    raw.write(json.dumps(res) + '\n')
            if 'error' not in res:
                for c in children[row['id']]:
                    spawn(c, loop.time() + c['after'])

        for r in rows:
            if 'at' in r:
                spawn(r, start + r['at'])
        deadline = start + duration + drain
        while tasks:
            done, _ = await asyncio.wait(set(tasks), timeout=max(0.0, deadline - loop.time()),
                                         return_when=asyncio.FIRST_COMPLETED)
            tasks -= done
            if loop.time() >= deadline:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                break
    return results


# ---------------------------------------------------------------- server helpers
def _metrics(url):
    """Sum Prometheus counters/gauges by metric name (labels dropped). Empty dict if unavailable."""
    import httpx
    try:
        text = httpx.get(url + '/metrics', timeout=10).text
    except Exception:  # noqa: BLE001
        return {}
    out = defaultdict(float)
    for line in text.splitlines():
        m = re.match(r'^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+(\S+)', line)
        if m and not line.startswith('#'):
            try:
                out[m.group(1)] += float(m.group(3))
            except ValueError:
                pass
    return dict(out)


def _gauge(metrics, key):
    return sum(v for k, v in metrics.items() if k.endswith(key))


def wait_idle(url, timeout=600):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        m = _metrics(url)
        if not m or _gauge(m, 'num_requests_running') + _gauge(m, 'num_requests_waiting') == 0:
            return True
        time.sleep(2)
    return False


def reset_prefix_cache(url):
    import httpx
    try:
        return httpx.post(url + '/reset_prefix_cache', timeout=60).status_code == 200
    except Exception:  # noqa: BLE001
        return False


def warmup(url, model, n=4):
    rows = [dict(id=i, tag='warmup', prompt=list(range(1000 + i, 1512 + i)), max_tokens=32, at=0.0)
            for i in range(n)]
    res = asyncio.run(run_probe(rows, url, model, duration=1, drain=600))
    bad = [r['error'] for r in res if 'error' in r]
    if bad:
        raise SystemExit(f'warmup failed: {bad[0]}')


# ---------------------------------------------------------------- scoring
def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(q / 100 * len(xs)) - 1))]


def score(results, warmup_s, duration, slo_ttft, slo_tpot):
    window = duration - warmup_s
    scored = [r for r in results if warmup_s <= r['sent'] <= duration]
    ok = [r for r in scored if 'error' not in r]
    ttft, tpot = [], []
    for r in ok:
        for f, l, k in zip(r['first'], r['last'], r.get('tokens') or [r['max_tokens']] * r['n']):
            ttft.append(f)
            if k > 1:
                tpot.append((l - f) / (k - 1))
    lag = [r['sent'] - r['scheduled'] for r in scored]
    s = dict(requests=len(scored), errors=len(scored) - len(ok),
             offered_rps=len(scored) / window,
             out_tok_s=sum(sum(r.get('tokens') or [r['max_tokens']] * r['n']) for r in ok) / window,
             prompt_tok_s=sum(r['prompt_len'] for r in ok) / window,
             send_lag_p99=pct(lag, 99))
    for name, xs in (('ttft', ttft), ('tpot', tpot), ('e2e', [r['elapsed'] for r in ok])):
        for q in (50, 90, 99):
            s[f'{name}_p{q}'] = pct(xs, q)
    first_err = next((r['error'] for r in scored if 'error' in r), None)
    if first_err:
        s['first_error'] = first_err
    toks = [k for r in ok for k in (r.get('tokens') or ())]
    if toks:
        s['out_tokens_avg'] = sum(toks) / len(toks)
        s['hit_max_tokens'] = sum(r.get('finish') == 'length' for r in ok)
    s['pass'] = bool(scored) and not s['errors'] and s['ttft_p99'] <= slo_ttft and s['tpot_p99'] <= slo_tpot
    return s


def server_delta(before, after):
    d = {k: after[k] - before.get(k, 0.0) for k in after
         if k.endswith(('_total', '_count', '_sum')) and after[k] != before.get(k, 0.0)}
    out = dict(raw=d)
    pre = [after[k] - before.get(k, 0.0) for k in after if 'preempt' in k and k.endswith('_total')]
    if pre:
        out['preemptions'] = sum(pre)
    # vLLM V1: vllm:prefix_cache_{hits,queries}_total (tokens); older: vllm:gpu_prefix_cache_*.
    hits = sum(v for k, v in d.items() if k.endswith('prefix_cache_hits_total') and 'external' not in k)
    queries = sum(v for k, v in d.items() if k.endswith('prefix_cache_queries_total') and 'external' not in k)
    if queries:
        out['prefix_hit_rate'] = hits / queries
    # Speculative decoding: vllm:spec_decode_num_{drafts,draft_tokens,accepted_tokens}_total.
    sd = {name: sum(v for k, v in d.items() if k.endswith(f'spec_decode_num_{name}_total'))
          for name in ('drafts', 'draft_tokens', 'accepted_tokens')}
    if sd['draft_tokens']:
        out['spec_accept_rate'] = sd['accepted_tokens'] / sd['draft_tokens']
    if sd['drafts']:
        out['spec_mean_accepted_len'] = 1 + sd['accepted_tokens'] / sd['drafts']
    return out


# ---------------------------------------------------------------- probe / search
class Bench:
    def __init__(self, a):
        self.a = a
        self.url = a.url.rstrip('/')
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.reset_ok = None

    def probe(self, workload, mult):
        a = self.a
        if not wait_idle(self.url):
            print('  ! server still busy after 600 s; probing anyway', flush=True)
        ok = reset_prefix_cache(self.url)
        if self.reset_ok is None and not ok:
            print('  ! POST /reset_prefix_cache failed (start vLLM with VLLM_SERVER_DEV_MODE=1); '
                  'probes will share a warm prefix cache', flush=True)
        self.reset_ok = ok
        if workload == CHAT:
            rows = chatload.make_rows(a.data, mult, a.duration, a.seed, a.chat_max_tokens)
        else:
            rows = make_rows(workload, mult, a.duration, a.seed)
        d = self.out / workload
        d.mkdir(exist_ok=True)
        before = _metrics(self.url)
        t0 = time.time()
        with (d / f'raw_m{mult:.4g}.jsonl').open('w', encoding='utf-8') as raw:
            results = asyncio.run(run_probe(rows, self.url, a.model, a.duration, a.drain, raw,
                                            thinking=getattr(a, 'thinking', False)))
        s = score(results, a.warmup, a.duration, a.ttft, a.tpot)
        s.update(workload=workload, mult=mult, wall_s=time.time() - t0, prefix_cache_reset=ok,
                 server=server_delta(before, _metrics(self.url)))
        with (d / 'probes.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(s) + '\n')
        print(f"  {workload:18s} m={mult:<7.4g} {s['offered_rps']:6.2f} req/s  "
              f"TTFT p99={_fmt(s['ttft_p99'])}  TPOT p99={_fmt(s['tpot_p99'], 1000, 'ms')}  "
              f"err={s['errors']}  {'PASS' if s['pass'] else 'fail'}"
              + (f"  accept-len={s['server']['spec_mean_accepted_len']:.2f}"
                 if 'spec_mean_accepted_len' in s['server'] else ''), flush=True)
        if s['send_lag_p99'] and s['send_lag_p99'] > 0.1:
            print(f"  ! client send lag p99 {s['send_lag_p99']:.2f}s: load generator is falling behind", flush=True)
        return s

    def search(self, workload, start=None):
        a = self.a
        best, fail, m, probes = None, None, start or a.start, []
        for _ in range(a.max_probes):
            s = self.probe(workload, m)
            probes.append(s)
            if s['pass']:
                best = s if best is None or m > best['mult'] else best
            elif fail is None or m < fail:
                fail = m
            if best and fail:
                if fail / best['mult'] <= 1 + a.tol:
                    break
                m = math.sqrt(best['mult'] * fail)
            elif best:
                m *= a.step
            else:
                m /= a.step
                if m < a.min_mult:
                    break
        return dict(workload=workload, lambda_star=best['offered_rps'] if best else 0.0,
                    best=best, fail_mult=fail, probes=len(probes))


def _fmt(x, k=1, unit='s'):
    return '   -  ' if x is None else f'{x * k:6.3f}{unit}' if unit == 's' else f'{x * k:5.1f}{unit}'


def write_summary(out, a, rows):
    args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    (out / 'summary.json').write_text(json.dumps(dict(args=args, results=rows), indent=1), encoding='utf-8')
    lines = [f'# {out.name}: λ* (SLO: P99 TTFT ≤ {a.ttft}s, P99 TPOT ≤ {a.tpot * 1000:g}ms)', '',
             f'duration {a.duration}s, warmup {a.warmup}s, seed {a.seed}', '',
             '| workload | λ* req/s | mult | out tok/s | TTFT p50/p99 (s) | TPOT p50/p99 (ms) | preempt | prefix hit '
             '| spec accept len | probes |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        b = r['best']
        if not b:
            lines.append(f"| {r['workload']} | 0 (no passing probe) | | | | | | | | {r['probes']} |")
            continue
        sv = b['server']
        hit = f"{sv['prefix_hit_rate']:.0%}" if 'prefix_hit_rate' in sv else '-'
        pre = f"{sv['preemptions']:g}" if 'preemptions' in sv else '-'
        acc = f"{sv['spec_mean_accepted_len']:.2f}" if 'spec_mean_accepted_len' in sv else '-'
        lines.append(f"| {r['workload']} | {r['lambda_star']:.2f} | {b['mult']:.3g} | {b['out_tok_s']:.0f} | "
                     f"{b['ttft_p50']:.2f} / {b['ttft_p99']:.2f} | "
                     f"{b['tpot_p50'] * 1000:.1f} / {b['tpot_p99'] * 1000:.1f} | {pre} | {hit} | {acc} | {r['probes']} |")
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('search', 'sweep'))
    p.add_argument('--url', default='http://127.0.0.1:8000')
    p.add_argument('--model', default='qwen3-14b')
    p.add_argument('--out', required=True)
    p.add_argument('--workloads', nargs='+', default=list(NAMES), choices=NAMES + VARIANT_NAMES + (CHAT,),
                   help=f"default: the synthetic ones; '{CHAT}' = real-text chat (needs --data)")
    p.add_argument('--data', default='data/ShareGPT_V3_unfiltered_cleaned_split.json',
                   help=f"ShareGPT JSON for workload '{CHAT}'")
    p.add_argument('--chat-max-tokens', type=int, default=1024, help=f"'{CHAT}': cap per reply")
    p.add_argument('--thinking', action='store_true', help=f"'{CHAT}': enable Qwen3 thinking mode")
    p.add_argument('--duration', type=float, default=240, help='send window per probe (s)')
    p.add_argument('--warmup', type=float, default=60, help='requests sent before this are not scored (s)')
    p.add_argument('--drain', type=float, default=180, help='extra time for in-flight requests (s)')
    p.add_argument('--ttft', type=float, default=2.0, help='P99 TTFT SLO (s)')
    p.add_argument('--tpot', type=float, default=0.05, help='P99 TPOT SLO (s)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--start', type=float, default=1.0, help='search: first rate multiplier')
    p.add_argument('--tol', type=float, default=0.1, help='search: stop when fail/pass multiplier <= 1+tol')
    p.add_argument('--max-probes', type=int, default=8)
    p.add_argument('--min-mult', type=float, default=1 / 64)
    p.add_argument('--step', type=float, default=2.0, help='search: up/down factor before a bracket is found')
    p.add_argument('--start-from', type=Path,
                   help="search: earlier summary.json; each workload starts at that run's best multiplier")
    p.add_argument('--mults', type=float, nargs='+', default=[0.5, 1, 2], help='sweep: multipliers')
    a = p.parse_args()
    if not 0 <= a.warmup < a.duration:
        p.error('need 0 <= warmup < duration')
    starts = {}
    if a.start_from:
        for r in json.loads(a.start_from.read_text(encoding='utf-8'))['results']:
            starts[r['workload']] = r['best']['mult'] if r['best'] else None
    b = Bench(a)
    warmup(b.url, a.model)
    rows = []
    for w in a.workloads:
        print(f'== {w}', flush=True)
        if a.mode == 'search':
            rows.append(b.search(w, starts.get(w)))
        else:
            probes = [b.probe(w, m) for m in a.mults]
            passing = [s for s in probes if s['pass']]
            best = max(passing, key=lambda s: s['mult']) if passing else None
            rows.append(dict(workload=w, lambda_star=best['offered_rps'] if best else 0.0, best=best,
                             fail_mult=None, probes=len(probes)))
        write_summary(b.out, a, rows)
    print((b.out / 'summary.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
