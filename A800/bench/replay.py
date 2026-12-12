"""Replay JSONL {at, prompt, max_tokens} against a streaming completions service.
Times are seconds relative to the start; SSE timestamps are chunks, not tokens.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path


async def replay(rows, url, model, output):
    import httpx
    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10), limits=httpx.Limits(max_connections=None)) as client:
        start = time.monotonic()
        async def one(i, row):
            await asyncio.sleep(max(0, start + row['at'] - time.monotonic()))
            sent = time.monotonic()
            result = dict(index=i, scheduled=row['at'], sent=sent-start, chunks=[])
            try:
                payload = {k: row[k] for k in ('prompt', 'max_tokens')}
                payload.update(model=model, temperature=row.get('temperature', 0), ignore_eos=True, stream=True)
                payload.update({k: row[k] for k in ('n', 'seed') if k in row})
                async with client.stream('POST', url.rstrip('/')+'/v1/completions', json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith('data:'):
                            continue
                        data = line[5:].strip()
                        if data == '[DONE]':
                            result['done'] = True
                            break
                        for c in json.loads(data)['choices']:
                            if c.get('text'):
                                result['chunks'].append({'seconds': time.monotonic()-sent, 'index': c['index'], 'text': c['text']})
                    if not result.get('done'):
                        raise ValueError('stream ended before DONE')
            except Exception as exc:
                result['error'] = str(exc)
            result['elapsed'] = time.monotonic()-sent
            output.write(json.dumps(result, ensure_ascii=False)+'\n')
            output.flush()
            return 'error' not in result
        return all(await asyncio.gather(*(one(i, r) for i, r in enumerate(rows))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path)
    p.add_argument('--url', default='http://127.0.0.1:8000')
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    rows = [json.loads(s) for s in a.trace.read_text(encoding='utf-8').splitlines() if s.strip()]
    with a.output.open('x', encoding='utf-8') as f:
        return int(not asyncio.run(replay(rows, a.url, a.model, f)))


if __name__ == '__main__':
    raise SystemExit(main())
