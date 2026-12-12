"""vLLM 0.34 scheduler plugin for the slack-driven prefill budget (V3-A).

  vllm serve ... --async-scheduling --scheduler-cls vllm_patches.slack_scheduler.SlackScheduler
  (the project root must be on PYTHONPATH; scripts/vllm.sh serve does that)

SlackScheduler extends vLLM's AsyncScheduler, which is what vLLM 0.34 uses by default (async
scheduling is on automatically), so the A/B against B1 changes only the budget. A custom class
subclassing the plain Scheduler would silently lose async scheduling.
SlackSyncScheduler extends the plain Scheduler, for runs with async scheduling off.

No vLLM source is modified. Before every schedule() call the plugin sets
self.max_num_scheduled_tokens (read once at the top of Scheduler.schedule()) to
    decode tokens of running requests + prefill tokens allowed by SlackBudget,
so prefill chunks shrink only while some running decode is close to its TPOT deadline, and grow
back to --max-num-batched-tokens when nobody is. Step durations are measured between consecutive
update_from_output() calls and fed to the online step-time model.

Environment:
  VLLM_SLACK_TPOT_MS     TPOT SLO in ms (default 50)
  VLLM_SLACK_FRAC        fraction of the per-request allowance a step may use (default 0.8)
  VLLM_SLACK_MIN_PREFILL prefill tokens always allowed per step, against starvation (default 64)
  VLLM_SLACK_OFF=1       keep the bookkeeping but never change the budget (overhead A/B)
  VLLM_DECODE_FIRST=1    stable-sort self.running so decoding requests come before requests still
                         prefilling. vLLM serves self.running in order until the token budget is
                         spent, so a long prefill admitted earlier can consume the budget and skip
                         every decode queued behind it for a whole step (head-of-line blocking).

Logged every 30 s: prefill allowance, step model, and "HOL skips": decodes that were not scheduled
in a step that did schedule prefill tokens (measured with or without the switches above).
"""
import collections
import os
import time

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_patches.slack_budget import SlackBudget

# vLLM only configures loggers under the "vllm" namespace; a "vllm_patches.*" logger is silent.
logger = init_logger('vllm.slack_scheduler')


class _SlackMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._slack_static = self.max_num_scheduled_tokens
        self._slack = SlackBudget(
            slo_tpot=float(os.environ.get('VLLM_SLACK_TPOT_MS', '50')) / 1000,
            frac=float(os.environ.get('VLLM_SLACK_FRAC', '0.8')),
            min_prefill=int(os.environ.get('VLLM_SLACK_MIN_PREFILL', '64')),
            max_tokens=self._slack_static)
        self._slack_off = os.environ.get('VLLM_SLACK_OFF') == '1'
        self._slack_pending = collections.deque()   # (t_scheduled, decode tokens, prefill tokens)
        self._slack_last_update = None
        self._slack_steps = 0
        self._slack_log_t = time.monotonic()
        self._slack_hist = []
        self._decode_first = os.environ.get('VLLM_DECODE_FIRST') == '1'
        self._hol = [0, 0, 0]     # steps with prefill, decodes skipped in those steps, decodes waiting
        logger.info('SlackScheduler (%s): TPOT SLO %.0f ms, frac %.2f, min prefill %d, static budget %d%s',
                    type(self).__mro__[2].__name__, self._slack.slo * 1000, self._slack.frac, self._slack.min_prefill, self._slack_static,
                    (' (OFF: bookkeeping only)' if self._slack_off else '')
                    + (', decode-first ordering' if self._decode_first else ''))

    @staticmethod
    def _is_prefilling(r):
        return r.is_prefill_chunk or r.num_computed_tokens < r.num_prompt_tokens

    def _slack_decodes(self):
        decodes, n_tok = [], 0
        for r in self.running:
            if self._is_prefilling(r):
                continue
            need = r.num_tokens_with_spec + r.num_output_placeholders - r.num_computed_tokens
            n_tok += max(1, need)
            decodes.append((r.request_id, r.num_output_tokens))
        return decodes, n_tok

    def schedule(self, *args, **kwargs):
        if self._decode_first:
            self.running.sort(key=self._is_prefilling)        # stable: keeps FCFS within each group
        decodes, n_dec = self._slack_decodes()
        budget = self._slack_static
        if decodes and n_dec < self._slack_static:
            allow = self._slack.prefill_tokens(decodes, n_dec)
            if not self._slack_off:
                budget = min(self._slack_static, n_dec + allow)
            self._slack_hist.append(allow)
        self.max_num_scheduled_tokens = budget
        out = super().schedule(*args, **kwargs)
        total = getattr(out, 'total_num_scheduled_tokens', 0) or 0
        sched = getattr(out, 'num_scheduled_tokens', None)
        if decodes and sched is not None:
            dec_ids = {rid for rid, _ in decodes}
            if any(rid not in dec_ids for rid in sched):       # this step carried prefill
                self._hol[0] += 1
                self._hol[1] += sum(rid not in sched for rid in dec_ids)
                self._hol[2] += len(dec_ids)
        if total:
            self._slack_pending.append((time.monotonic(), min(n_dec, total), max(0, total - n_dec)))
        return out

    def update_from_output(self, *args, **kwargs):
        result = super().update_from_output(*args, **kwargs)
        now = time.monotonic()
        if self._slack_pending:
            t_sched, n_dec, n_pre = self._slack_pending.popleft()
            start = t_sched if self._slack_last_update is None else max(t_sched, self._slack_last_update)
            self._slack.model.observe(n_dec, n_pre, now - start)
        self._slack_last_update = now
        self._slack.on_outputs(((r.request_id, r.num_output_tokens) for r in self.running), now)
        self._slack_steps += 1
        if self._slack_steps % 256 == 0:
            self._slack.forget(set(self.requests))
        if now - self._slack_log_t > 30 and self._slack_hist:
            h = sorted(self._slack_hist)
            m = self._slack.model
            logger.info('SlackScheduler: %d constrained steps, prefill allowance p10/p50/p90 = %d/%d/%d; '
                        'model a=%.1f ms b=%.3f ms/tok k=%.3f ms/tok (%d obs)',
                        len(h), h[len(h) // 10], h[len(h) // 2], h[9 * len(h) // 10],
                        m.a * 1e3, m.b * 1e3, m.k * 1e3, m.n_obs)
            st, sk, dw = self._hol
            logger.info('SlackScheduler: HOL skips: %d of %d waiting decodes (%.1f%%) skipped in %d prefill steps',
                        sk, dw, 100 * sk / max(1, dw), st)
            self._hol = [0, 0, 0]
            self._slack_hist.clear()
            self._slack_log_t = now
        return result


class SlackScheduler(_SlackMixin, AsyncScheduler):
    """Slack budget on top of vLLM's default AsyncScheduler (use with --async-scheduling)."""


class SlackSyncScheduler(_SlackMixin, Scheduler):
    """Slack budget on top of the plain Scheduler (async scheduling off)."""
