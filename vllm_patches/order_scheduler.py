"""vLLM 0.34 scheduler plugin: admission order by uncached prompt tokens (V4-1, SJF / LPT + aging).

  VLLM_ORDER=sjf vllm serve ... --async-scheduling --scheduler-cls vllm_patches.order_scheduler.OrderScheduler

Before every schedule() call the first VLLM_ORDER_WINDOW waiting requests are reordered by
    uncached tokens = request.num_tokens - kv_cache_manager.get_num_cached_tokens(request)
(the same prefix-cache probe vLLM's own --cache-aware-admission-window uses). Like that built-in,
only requests that are plainly WAITING with nothing computed move, and only among their own slots,
so blocked or partially computed requests keep their exact position. Policy in admission_order.py.

Environment:
  VLLM_ORDER          sjf | lpt | fcfs (default sjf; fcfs = bookkeeping only, for the overhead A/B)
  VLLM_ORDER_WINDOW   look-ahead window (default 64)
  VLLM_ORDER_AGE_S    requests waiting at least this long go first in arrival order (default 1.0,
                      half the 2 s TTFT SLO)

Logged every 30 s: steps that changed the order, requests moved, aged requests, window depth.
"""
import itertools
import os
import time

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_patches.admission_order import order_slots

logger = init_logger('vllm.order_scheduler')


def _is_plain_waiting(r):
    st = getattr(r, 'status', None)
    return getattr(st, 'name', st) == 'WAITING' and not r.num_computed_tokens


class _OrderMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._order = os.environ.get('VLLM_ORDER', 'sjf')
        self._order_window = int(os.environ.get('VLLM_ORDER_WINDOW', '64'))
        self._order_age = float(os.environ.get('VLLM_ORDER_AGE_S', '1.0'))
        self._order_stats = [0, 0, 0, 0, 0]     # steps, reordered steps, moved, aged, sum of slots
        self._order_log_t = time.monotonic()
        self._order_warned = False
        logger.info('OrderScheduler (%s): policy %s, window %d, aging %.2f s',
                    type(self).__mro__[2].__name__, self._order, self._order_window, self._order_age)

    def _cached_tokens(self, r):
        try:
            return self.kv_cache_manager.get_num_cached_tokens(r)
        except Exception as e:                       # API missing: order by prompt length only
            if not self._order_warned:
                logger.warning('OrderScheduler: get_num_cached_tokens unavailable (%s); using full length', e)
                self._order_warned = True
            return 0

    def _reorder_waiting(self):
        q = self.waiting
        if len(q) < 2:
            return
        head = list(itertools.islice(q, self._order_window))
        slots = [i for i, r in enumerate(head) if _is_plain_waiting(r)]
        if len(slots) < 2:
            return
        now = time.time()
        miss, waited = {}, {}
        for i in slots:
            r = head[i]
            n = getattr(r, 'num_tokens', r.num_prompt_tokens)
            miss[i] = max(0, n - self._cached_tokens(r))
            w = now - r.arrival_time
            waited[i] = w if 0 <= w < 1e5 else 0.0   # arrival_time on another clock: no aging
        st = self._order_stats
        st[0] += 1
        st[3] += sum(waited[i] >= self._order_age for i in slots)
        st[4] += len(slots)
        if self._order == 'fcfs':
            return
        order = order_slots(slots, miss, waited, self._order, self._order_age)
        if order == slots:
            return
        st[1] += 1
        st[2] += sum(a != b for a, b in zip(slots, order))
        reordered = list(head)
        for slot, src in zip(slots, order):
            reordered[slot] = head[src]
        q.remove_requests(head)
        for r in reversed(reordered):
            q.prepend_request(r)

    def schedule(self, *args, **kwargs):
        self._reorder_waiting()
        now = time.monotonic()
        if now - self._order_log_t > 30 and self._order_stats[0]:
            s, ro, mv, aged, nslots = self._order_stats
            logger.info('OrderScheduler: %d steps with >=2 waiting, %d reordered, %d requests moved, '
                        'mean window %.1f, aged %.1f%%', s, ro, mv, nslots / s, 100 * aged / max(1, nslots))
            self._order_stats = [0, 0, 0, 0, 0]
            self._order_log_t = now
        return super().schedule(*args, **kwargs)


class OrderScheduler(_OrderMixin, AsyncScheduler):
    """Admission order on top of vLLM's default AsyncScheduler (use with --async-scheduling)."""


class OrderSyncScheduler(_OrderMixin, Scheduler):
    """Admission order on top of the plain Scheduler."""
