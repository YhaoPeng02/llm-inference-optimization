"""OrderScheduler / admission_order against a stub of vLLM (no vLLM needed).
python -m unittest tests.test_order_scheduler"""
import collections
import os
import sys
import time
import types
import unittest

from tests.test_slack_scheduler import _install_stub
from vllm_patches.admission_order import order_slots


class _Queue(collections.deque):
    """Same surface as vLLM's FCFSRequestQueue."""
    def remove_requests(self, reqs):
        drop = set(map(id, reqs))
        keep = [r for r in self if id(r) not in drop]
        self.clear(); self.extend(keep)

    def prepend_request(self, r):
        self.appendleft(r)


class _Req:
    def __init__(self, rid, n, age=0.0, status='WAITING', computed=0):
        self.request_id, self.num_tokens, self.num_prompt_tokens = rid, n, n
        self.arrival_time = time.time() - age
        self.status = types.SimpleNamespace(name=status)
        self.num_computed_tokens = computed


class OrderSlotsTest(unittest.TestCase):
    def test_policies(self):
        miss, waited = {0: 500, 1: 50, 2: 5000}, {0: 0, 1: 0, 2: 0}
        self.assertEqual(order_slots([0, 1, 2], miss, waited, 'sjf', 1.0), [1, 0, 2])
        self.assertEqual(order_slots([0, 1, 2], miss, waited, 'lpt', 1.0), [2, 0, 1])
        self.assertEqual(order_slots([0, 1, 2], miss, waited, 'fcfs', 1.0), [0, 1, 2])

    def test_aging_goes_first_in_arrival_order(self):
        miss, waited = {0: 500, 1: 50, 2: 5000, 3: 9000}, {0: 0, 1: 0, 2: 1.5, 3: 2.0}
        self.assertEqual(order_slots([0, 1, 2, 3], miss, waited, 'sjf', 1.0), [2, 3, 1, 0])

    def test_ties_keep_arrival_order(self):
        self.assertEqual(order_slots([0, 1, 2], {0: 7, 1: 7, 2: 7}, {0: 0, 1: 0, 2: 0}, 'sjf', 1.0), [0, 1, 2])


class OrderSchedulerTest(unittest.TestCase):
    def _make(self, policy, cached=None):
        _install_stub()
        sys.modules.pop('vllm_patches.order_scheduler', None)
        os.environ['VLLM_ORDER'] = policy
        try:
            from vllm_patches.order_scheduler import OrderScheduler
            s = OrderScheduler()
        finally:
            del os.environ['VLLM_ORDER']
        s.waiting = _Queue()
        cached = cached or {}
        s.kv_cache_manager = types.SimpleNamespace(get_num_cached_tokens=lambda r: cached.get(r.request_id, 0))
        return s

    def test_sjf_uses_uncached_tokens_and_keeps_blocked_slots(self):
        # 'big' has 4000 tokens but 3900 cached -> cheapest; 'blk' is blocked and must not move.
        s = self._make('sjf', cached={'big': 3900})
        s.waiting.extend([_Req('mid', 800), _Req('blk', 10, status='WAITING_FOR_REMOTE_KVS'),
                          _Req('big', 4000), _Req('small', 300)])
        s.schedule()
        self.assertEqual([r.request_id for r in s.waiting], ['big', 'blk', 'small', 'mid'])
        self.assertEqual(s._order_stats[1], 1)

    def test_lpt_and_fcfs(self):
        s = self._make('lpt')
        s.waiting.extend([_Req('a', 100), _Req('b', 3000), _Req('c', 900)])
        s.schedule()
        self.assertEqual([r.request_id for r in s.waiting], ['b', 'c', 'a'])
        s = self._make('fcfs')
        s.waiting.extend([_Req('a', 100), _Req('b', 3000)])
        s.schedule()
        self.assertEqual([r.request_id for r in s.waiting], ['a', 'b'])
        self.assertEqual(s._order_stats[0], 1)              # bookkeeping still runs

    def test_aged_request_is_not_starved(self):
        s = self._make('sjf')
        s.waiting.extend([_Req('long_old', 6000, age=1.5), _Req('s1', 50), _Req('s2', 60)])
        s.schedule()
        self.assertEqual([r.request_id for r in s.waiting], ['long_old', 's1', 's2'])

    def test_window_and_partial(self):
        s = self._make('sjf')
        s._order_window = 2
        s.waiting.extend([_Req('a', 900), _Req('b', 100), _Req('c', 1)])
        s.schedule()
        self.assertEqual([r.request_id for r in s.waiting], ['b', 'a', 'c'])   # 'c' outside window
        s = self._make('sjf')
        s.waiting.extend([_Req('pre', 900, computed=256), _Req('b', 100)])     # partially computed: fixed
        s.schedule()
        self.assertEqual([r.request_id for r in s.waiting], ['pre', 'b'])

    def test_bases(self):
        from vllm_patches.order_scheduler import OrderScheduler, OrderSyncScheduler
        self.assertEqual(OrderScheduler.__mro__[2].__name__, 'AsyncScheduler')
        self.assertEqual(OrderSyncScheduler.__mro__[2].__name__, '_StubScheduler')


if __name__ == '__main__':
    unittest.main()
