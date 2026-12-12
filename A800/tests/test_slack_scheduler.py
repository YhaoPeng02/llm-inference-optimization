"""SlackScheduler against a stub of vllm's Scheduler (no vLLM needed): checks the plugin wiring.
python -m unittest tests.test_slack_scheduler"""
import sys
import types
import unittest


class _Req:
    def __init__(self, rid, prompt, computed, outputs, prefill_chunk=False):
        self.request_id, self.num_prompt_tokens = rid, prompt
        self.num_computed_tokens, self._out = computed, outputs
        self.is_prefill_chunk, self.num_output_placeholders = prefill_chunk, 0

    @property
    def num_output_tokens(self):
        return self._out

    @property
    def num_tokens_with_spec(self):
        return self.num_prompt_tokens + self._out


class _StubScheduler:
    def __init__(self, budget=2048):
        self.max_num_scheduled_tokens = budget
        self.running, self.requests, self.seen_budgets = [], {}, []

    def schedule(self, throttle_prefills=False):
        # Like vLLM: serve self.running in order until the token budget is spent.
        self.seen_budgets.append(self.max_num_scheduled_tokens)
        budget, sched = self.max_num_scheduled_tokens, {}
        for r in self.running:
            if budget <= 0:
                break
            need = max(1, r.num_prompt_tokens - r.num_computed_tokens) if r.num_computed_tokens < r.num_prompt_tokens else 1
            n = min(need, budget)
            sched[r.request_id] = n
            budget -= n
        return types.SimpleNamespace(total_num_scheduled_tokens=sum(sched.values()), num_scheduled_tokens=sched)

    def update_from_output(self, scheduler_output, model_runner_output):
        return {}


def _install_stub():
    vllm = types.ModuleType('vllm')
    logger_mod = types.ModuleType('vllm.logger')
    logger_mod.init_logger = lambda name: types.SimpleNamespace(info=lambda *a, **k: None)
    sched_mod = types.ModuleType('vllm.v1.core.sched.scheduler')
    sched_mod.Scheduler = _StubScheduler
    async_mod = types.ModuleType('vllm.v1.core.sched.async_scheduler')
    async_mod.AsyncScheduler = type('AsyncScheduler', (_StubScheduler,), {})
    for name, mod in {'vllm': vllm, 'vllm.logger': logger_mod, 'vllm.v1': types.ModuleType('vllm.v1'),
                      'vllm.v1.core': types.ModuleType('vllm.v1.core'),
                      'vllm.v1.core.sched': types.ModuleType('vllm.v1.core.sched'),
                      'vllm.v1.core.sched.scheduler': sched_mod,
                      'vllm.v1.core.sched.async_scheduler': async_mod}.items():
        sys.modules.setdefault(name, mod)


class SlackSchedulerTest(unittest.TestCase):
    def setUp(self):
        _install_stub()
        sys.modules.pop('vllm_patches.slack_scheduler', None)
        from vllm_patches.slack_scheduler import SlackScheduler
        self.S = SlackScheduler

    def test_budget_full_without_decodes_and_shrinks_on_pace(self):
        s = self.S()
        s.running = [_Req('p', 4000, 0, 0, prefill_chunk=True)]
        s.schedule()
        self.assertEqual(s.seen_budgets[-1], 2048)          # nothing to protect
        # A decode exactly on pace (zero slack): the step may take 40 ms -> far fewer prefill tokens.
        d = _Req('d', 100, 101, 1)
        s.running = [d, s.running[0]]
        s.update_from_output(None, None)                     # first output observed for 'd'
        first_t, _ = s._slack.first['d']
        import vllm_patches.slack_budget as sb
        orig = sb.time.monotonic
        try:
            sb.time.monotonic = lambda: first_t + 0.5          # 0.5 s later ...
            d._out, d.num_computed_tokens = 11, 110            # ... 10 more tokens: on pace
            s.schedule()
        finally:
            sb.time.monotonic = orig
        b = s.seen_budgets[-1]
        self.assertLess(b, 2048)
        self.assertGreaterEqual(b, 1 + s._slack.min_prefill)

    def test_bases(self):
        from vllm_patches.slack_scheduler import SlackSyncScheduler
        self.assertEqual(self.S.__mro__[2].__name__, 'AsyncScheduler')     # what vLLM uses by default
        self.assertEqual(SlackSyncScheduler.__mro__[2].__name__, '_StubScheduler')
        s = SlackSyncScheduler()
        s.running = [_Req('d', 100, 101, 1)]
        s.update_from_output(None, None)
        s.schedule()
        self.assertEqual(len(s.seen_budgets), 1)

    def _hol_case(self, decode_first):
        import os
        if decode_first:
            os.environ['VLLM_DECODE_FIRST'] = '1'
        try:
            s = self.S()
        finally:
            os.environ.pop('VLLM_DECODE_FIRST', None)
        p = _Req('p', 6000, 0, 0, prefill_chunk=True)        # long prompt admitted first
        d1, d2 = _Req('d1', 100, 101, 1), _Req('d2', 100, 101, 1)
        s.running = [p, d1, d2]
        out = s.schedule()
        return s, out

    def test_head_of_line_blocking_and_decode_first(self):
        s, out = self._hol_case(decode_first=False)
        self.assertEqual(set(out.num_scheduled_tokens), {'p'})        # decodes skipped this step
        self.assertEqual(s._hol, [1, 2, 2])
        s, out = self._hol_case(decode_first=True)
        self.assertEqual(out.num_scheduled_tokens['d1'], 1)
        self.assertEqual(out.num_scheduled_tokens['d2'], 1)
        self.assertEqual(out.num_scheduled_tokens['p'], 2048 - 2)
        self.assertEqual([r.request_id for r in s.running], ['d1', 'd2', 'p'])
        self.assertEqual(s._hol, [1, 0, 2])

    def test_off_mode_keeps_static_budget(self):
        import os
        os.environ['VLLM_SLACK_OFF'] = '1'
        try:
            s = self.S()
        finally:
            del os.environ['VLLM_SLACK_OFF']
        s.running = [_Req('d', 100, 101, 1)]
        s.update_from_output(None, None)
        s.schedule()
        self.assertEqual(s.seen_budgets[-1], 2048)

    def test_step_times_feed_model(self):
        s = self.S()
        s.running = [_Req('d', 100, 101, 1)]
        for _ in range(5):
            s.schedule()
            s.update_from_output(None, None)
        self.assertEqual(s._slack.model.n_obs, 5)


if __name__ == '__main__':
    unittest.main()
