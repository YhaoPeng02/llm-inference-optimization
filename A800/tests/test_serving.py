"""bench.serving against a fake OpenAI/vLLM server whose per-token latency grows with concurrency.
Needs fastapi + uvicorn + httpx (skipped otherwise). Run: python -m unittest tests.test_serving
"""
import asyncio
import json
import socket
import threading
import time
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import httpx  # noqa: F401
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import PlainTextResponse, StreamingResponse
except ImportError:  # pragma: no cover
    uvicorn = None

from bench import serving
from bench.load import make_rows


def fake_app(token_s=0.02, slow_per_req=0.05):
    app, st = FastAPI(), dict(running=0, queries=0, hits=0, resets=0, seen=set(), prompts=[], chats=[],
                              drafts=0, draft_tokens=0, accepted=0)

    @app.get('/health')
    def health():
        return {}

    @app.post('/reset_prefix_cache')
    def reset():
        st['resets'] += 1
        st['seen'].clear()
        return {}

    @app.get('/metrics', response_class=PlainTextResponse)
    def metrics():
        return (f'vllm:num_requests_running{{model_name="m"}} {st["running"]}\n'
                f'vllm:num_requests_waiting{{model_name="m"}} 0\n'
                f'vllm:prefix_cache_queries_total{{model_name="m"}} {st["queries"]}\n'
                f'vllm:prefix_cache_hits_total{{model_name="m"}} {st["hits"]}\n'
                f'vllm:num_preemptions_total{{model_name="m"}} 0\n'
                f'vllm:spec_decode_num_drafts_total{{model_name="m"}} {st["drafts"]}\n'
                f'vllm:spec_decode_num_draft_tokens_total{{model_name="m"}} {st["draft_tokens"]}\n'
                f'vllm:spec_decode_num_accepted_tokens_total{{model_name="m"}} {st["accepted"]}\n')

    @app.post('/v1/completions')
    async def completions(req: Request):
        body = await req.json()
        assert body['ignore_eos'] and body['stream'] and body['stream_options']['include_usage']
        prompt, n, k = body['prompt'], body.get('n', 1), body['max_tokens']
        st['prompts'].append(prompt)
        blocks = [tuple(prompt[:i]) for i in range(16, len(prompt) + 1, 16)]
        st['queries'] += len(prompt)
        st['hits'] += 16 * sum(b in st['seen'] for b in blocks)
        st['seen'].update(blocks)

        async def gen():
            st['running'] += 1
            loop = asyncio.get_running_loop()
            due = loop.time()
            try:
                for t in range(k):
                    # Latency rises with load, so the SLO search has a boundary to find. Pace on a
                    # cumulative schedule: Windows sleeps are ~15 ms granular.
                    due += token_s * (1 + slow_per_req * st['running'])
                    await asyncio.sleep(max(0.0, due - loop.time()))
                    chunk = dict(choices=[dict(index=i, text='x') for i in range(n)])
                    yield f'data: {json.dumps(chunk)}\n\n'
                usage = dict(prompt_tokens=len(prompt), completion_tokens=n * k)
                yield f"data: {json.dumps(dict(choices=[], usage=usage))}\n\ndata: [DONE]\n\n"
            finally:
                st['running'] -= 1
        return StreamingResponse(gen(), media_type='text/event-stream')

    @app.post('/v1/chat/completions')
    async def chat(req: Request):
        body = await req.json()
        assert body['stream'] and body['stream_options']['include_usage'] and 'ignore_eos' not in body
        assert body['chat_template_kwargs'] == {'enable_thinking': False}
        msgs = body['messages']
        st['chats'].append(msgs)
        # Natural stop: reply length depends on the question; the reply text names its turn.
        k = min(body['max_tokens'], 5 + len(msgs[-1]['content']) % 20)
        reply = [f'r{len(msgs)}'] + ['w'] * (k - 1)
        # Every chunk is "a draft of 3 tokens, 2 accepted" (spec decoding emits several tokens per chunk).
        st['drafts'] += k
        st['draft_tokens'] += 3 * k
        st['accepted'] += 2 * k

        async def gen():
            yield f"data: {json.dumps(dict(choices=[dict(index=0, delta=dict(role='assistant', content=''))]))}\n\n"
            for i, w in enumerate(reply):
                await asyncio.sleep(token_s)
                yield f"data: {json.dumps(dict(choices=[dict(index=0, delta=dict(content=w + ' '))]))}\n\n"
            yield f"data: {json.dumps(dict(choices=[dict(index=0, delta={}, finish_reason='stop')]))}\n\n"
            usage = dict(prompt_tokens=sum(len(m['content']) for m in msgs) // 4, completion_tokens=k)
            yield f"data: {json.dumps(dict(choices=[], usage=usage))}\n\ndata: [DONE]\n\n"
        return StreamingResponse(gen(), media_type='text/event-stream')
    return app, st


def sharegpt_fixture(path, n=40):
    convs = []
    for i in range(n):
        turns = []
        for j in range(1 + i % 4):
            turns += [dict(**{'from': 'human', 'value': f'question {i}.{j} ' + 'x' * (i % 7)}),
                      dict(**{'from': 'gpt', 'value': f'answer {i}.{j}'})]
        convs.append(dict(id=str(i), conversations=turns))
    convs.append(dict(id='bad', conversations=[{'from': 'gpt', 'value': 'starts with assistant'}]))
    Path(path).write_text(json.dumps(convs), encoding='utf-8')


@unittest.skipIf(uvicorn is None, 'needs fastapi, uvicorn, httpx')
class ServingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sock = socket.socket()
        sock.bind(('127.0.0.1', 0))
        cls.port = sock.getsockname()[1]
        sock.close()
        cls.app, cls.st = fake_app()
        cls.server = uvicorn.Server(uvicorn.Config(cls.app, port=cls.port, log_level='warning'))
        threading.Thread(target=cls.server.run, daemon=True).start()
        for _ in range(100):
            if cls.server.started:
                break
            time.sleep(.05)
        cls.url = f'http://127.0.0.1:{cls.port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True

    def args(self, out, **kw):
        a = dict(url=self.url, model='m', out=out, duration=4.0, warmup=1.0, drain=30.0, ttft=1.0,
                 tpot=0.05, seed=0, start=1.0, tol=0.25, max_probes=8, min_mult=1 / 64, step=2.0)
        a.update(kw)
        return types.SimpleNamespace(**a)

    def test_rows(self):
        rows = make_rows('multiturn', 1.0, 20)
        ids = {r['id'] for r in rows}
        follow = [r for r in rows if 'parent' in r]
        self.assertTrue(follow and all(r['parent'] in ids and r['after'] > 0 for r in follow))
        self.assertTrue(all(r['at'] <= 20 for r in rows if 'at' in r))
        # A follow-up's prompt extends its parent's prompt (shared history -> prefix reuse).
        by_id = {r['id']: r for r in rows}
        for r in follow:
            p = by_id[r['parent']]['prompt']
            self.assertEqual(r['prompt'][:len(p) // 16 * 16], p[:len(p) // 16 * 16])

    def test_follow_ups_wait_for_parent(self):
        rows = make_rows('multiturn', 2.0, 3)
        res = asyncio.run(serving.run_probe(rows, self.url, 'm', duration=3, drain=30))
        by_id = {r['id']: r for r in res}
        self.assertFalse([r for r in res if 'error' in r])
        for row in rows:
            if 'parent' in row and row['id'] in by_id:
                parent = by_id[row['parent']]
                self.assertGreaterEqual(by_id[row['id']]['sent'] + 1e-3,
                                        parent['sent'] + parent['elapsed'] + row['after'])
        self.assertTrue(all(r['sent'] <= 3 + 0.2 for r in res))

    def test_parallel_sampling_choices(self):
        rows = make_rows('parallel_sampling', 4.0, 2)
        res = asyncio.run(serving.run_probe(rows, self.url, 'm', duration=2, drain=30))
        self.assertTrue(res)
        for r in res:
            self.assertNotIn('error', r)
            self.assertEqual(r['n'], 8)                       # kvsim default group size
            self.assertTrue(all(c == r['max_tokens'] for c in r['chunks']))

    def test_drain_timeout_is_error(self):
        rows = [dict(id=0, tag='t', prompt=[1] * 32, max_tokens=500, at=0.0)]
        res = asyncio.run(serving.run_probe(rows, self.url, 'm', duration=1, drain=0.5))
        self.assertIn('timeout', res[0]['error'])
        s = serving.score(res, 0, 1, 10, 10)
        self.assertEqual(s['errors'], 1)
        self.assertFalse(s['pass'])

    def test_chat_history_and_tokens(self):
        from bench import chatload
        with TemporaryDirectory() as d:
            data = Path(d) / 'sg.json'
            sharegpt_fixture(data)
            rows = chatload.make_rows(data, 4.0, 3, seed=0, max_tokens=64)
            self.assertTrue(any('parent' in r for r in rows))
            self.assertFalse(any('bad' in r['user'] for r in rows))
            before = len(self.st['chats'])
            res = asyncio.run(serving.run_probe([dict(r, after=0.05) if 'parent' in r else r for r in rows],
                                                self.url, 'm', duration=3, drain=30))
            self.assertFalse([r for r in res if 'error' in r])
            chats = self.st['chats'][before:]
            # Follow-ups carry the model's own earlier replies, alternating user/assistant.
            multi = [m for m in chats if len(m) > 1]
            self.assertTrue(multi)
            for m in multi:
                self.assertEqual([x['role'] for x in m], ['user', 'assistant'] * (len(m) // 2) + ['user'])
                for i, x in enumerate(m):
                    if x['role'] == 'assistant':
                        self.assertTrue(x['content'].startswith(f'r{i} '))   # reply generated for turn i
            for r in res:
                self.assertEqual(r['tokens'][0], r['chunks'][0])       # usage tokens, not max_tokens
                self.assertGreater(r['prompt_len'], 0)
            s = serving.score(res, 0, 3, 10, 10)
            self.assertLess(s['out_tokens_avg'], 64)

    def test_chat_search_spec_metrics(self):
        with TemporaryDirectory() as d:
            data = Path(d) / 'sg.json'
            sharegpt_fixture(data)
            a = self.args(d, data=str(data), chat_max_tokens=64, thinking=False, max_probes=1)
            s = serving.Bench(a).probe(serving.CHAT, 2.0)
            self.assertAlmostEqual(s['server']['spec_accept_rate'], 2 / 3)
            self.assertAlmostEqual(s['server']['spec_mean_accepted_len'], 3.0)
            serving.write_summary(Path(d), a, [dict(workload=serving.CHAT, lambda_star=s['offered_rps'],
                                                    best=s, fail_mult=None, probes=1)])
            self.assertIn('| 3.00 |', (Path(d) / 'summary.md').read_text(encoding='utf-8'))

    def test_score(self):
        res = [dict(sent=1.0, n=2, max_tokens=11, prompt_len=5, scheduled=1.0, elapsed=2.0,
                    first=[0.5, 0.7], last=[1.5, 1.7]),
               dict(sent=0.1, n=1, max_tokens=11, prompt_len=5, scheduled=0.1, elapsed=9.0,
                    first=[9.0], last=[9.0])]
        s = serving.score(res, warmup_s=0.5, duration=2.5, slo_ttft=1, slo_tpot=0.2)
        self.assertEqual(s['requests'], 1)                    # second request is in warmup
        self.assertAlmostEqual(s['ttft_p99'], 0.7)
        self.assertAlmostEqual(s['tpot_p50'], 0.1)
        self.assertAlmostEqual(s['offered_rps'], 0.5)
        self.assertTrue(s['pass'])

    def test_search_start(self):
        with TemporaryDirectory() as d:
            r = serving.Bench(self.args(d, max_probes=1, duration=2.0, warmup=0.5)).search('parallel_sampling', 2.0)
            self.assertEqual(r['probes'], 1)
            line = (Path(d) / 'parallel_sampling' / 'probes.jsonl').read_text().splitlines()[0]
            self.assertEqual(json.loads(line)['mult'], 2.0)

    def test_search_and_summary(self):
        with TemporaryDirectory() as d:
            a = self.args(d, tpot=0.05, duration=6.0)
            b = serving.Bench(a)
            resets = self.st['resets']
            r = b.search('shared_prefix')
            self.assertGreater(self.st['resets'], resets)      # every probe resets the prefix cache
            self.assertIsNotNone(r['best'])
            self.assertIsNotNone(r['fail_mult'])
            self.assertGreater(r['fail_mult'], r['best']['mult'])
            self.assertLessEqual(r['fail_mult'] / r['best']['mult'], 1 + a.tol)
            self.assertGreater(r['best']['server']['prefix_hit_rate'], 0)  # shared prefixes hit
            serving.write_summary(Path(d), a, [r])
            md = (Path(d) / 'summary.md').read_text(encoding='utf-8')
            self.assertIn('| shared_prefix |', md)
            lines = (Path(d) / 'shared_prefix' / 'probes.jsonl').read_text().splitlines()
            self.assertEqual(len(lines), r['probes'])


if __name__ == '__main__':
    unittest.main()
