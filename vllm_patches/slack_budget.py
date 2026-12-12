"""Slack-driven prefill budget (V3-A): the CPU/OS idea of deadline scheduling with slack stealing.

Pure Python, no vLLM import, so it can be unit-tested anywhere. vllm_patches/slack_scheduler.py
plugs it into vLLM's scheduler.

Each running decode i has a TPOT deadline. Having emitted g_i tokens, e_i seconds after its first
token, it has banked slack s_i = SLO*(g_i - 1) - e_i. If this step takes T, its average TPOT stays
on target as long as T <= SLO + s_i. Requests that cannot be saved any more (SLO + s_i < floor)
are ignored. The step may last
    T_allow = frac * min_i(SLO + s_i)      (at least frac * SLO; unlimited with no decode running)
and the prefill tokens that fit are (T_allow - t_decode(n)) / t_token, where the step-time model
    T = a + b * n_decode_tokens + k * n_prefill_tokens
is learned online from measured step durations (EWMA), starting from A800 + W8 measurements.
"""
import math
import time


class StepModel:
    """Online step-time model T = a + b*n_decode + k*n_prefill, fitted with EWMAs."""

    def __init__(self, a=0.012, b=0.00015, k=0.00015, alpha=0.05):
        self.a, self.b, self.k, self.alpha = a, b, k, alpha
        self.n_obs = 0

    def decode_time(self, n_decode):
        return self.a + self.b * n_decode

    def observe(self, n_decode, n_prefill, dt):
        """One executed step: n_decode decode tokens, n_prefill prefill tokens, wall time dt (s)."""
        if dt <= 0 or dt > 5:
            return
        self.n_obs += 1
        al = self.alpha
        if n_prefill == 0:
            # Decode-only: move the intercept so this point fits (slope b kept; cheap and stable).
            self.a += al * (dt - self.b * n_decode - self.a)
            self.a = max(self.a, 0.001)
        elif n_prefill >= 128:
            per_tok = (dt - self.decode_time(n_decode)) / n_prefill
            if 0 < per_tok < 0.01:
                self.k += al * (per_tok - self.k)


class SlackBudget:
    def __init__(self, slo_tpot=0.05, frac=0.8, min_prefill=64, max_tokens=2048, model=None):
        self.slo, self.frac, self.min_prefill, self.max_tokens = slo_tpot, frac, min_prefill, max_tokens
        self.model = model or StepModel()
        self.first = {}            # request id -> (time of first observed output, outputs at that time)
        self.last_allow = None     # for logging

    # ---- bookkeeping
    def on_outputs(self, reqs, now=None):
        """reqs: iterable of (request_id, num_output_tokens) for running requests, after an update."""
        now = time.monotonic() if now is None else now
        for rid, n in reqs:
            if n >= 1 and rid not in self.first:
                self.first[rid] = (now, n)

    def forget(self, live_ids):
        for rid in [r for r in self.first if r not in live_ids]:
            del self.first[rid]

    # ---- policy
    def step_allow(self, decodes, now=None):
        """decodes: list of (request_id, num_output_tokens). Returns allowed step time (s) or inf."""
        now = time.monotonic() if now is None else now
        floor = self.frac * self.slo
        best = math.inf
        for rid, n in decodes:
            f = self.first.get(rid)
            if f is None:
                continue
            t0, n0 = f
            slack = self.slo * (n - n0) - (now - t0)     # tokens since first observation vs elapsed time
            allow = self.slo + slack
            if allow >= floor:
                best = min(best, allow)
        if best == math.inf:
            return math.inf
        return max(floor, self.frac * best)

    def prefill_tokens(self, decodes, n_decode_tokens, now=None):
        """How many prefill tokens this step may carry (on top of n_decode_tokens decode tokens)."""
        cap = max(0, self.max_tokens - n_decode_tokens)
        t = self.step_allow(decodes, now)
        if t == math.inf:
            self.last_allow = cap
            return cap
        room = t - self.model.decode_time(n_decode_tokens)
        n = int(room / self.model.k) if room > 0 else 0
        n = min(cap, max(self.min_prefill, n))
        self.last_allow = n
        return n
