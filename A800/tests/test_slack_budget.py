"""Unit tests for the slack-driven prefill budget (no vLLM needed). python -m unittest tests.test_slack_budget"""
import math
import unittest

from vllm_patches.slack_budget import SlackBudget, StepModel


class SlackBudgetTest(unittest.TestCase):
    def test_no_decodes_means_full_budget(self):
        b = SlackBudget(max_tokens=2048)
        self.assertEqual(b.prefill_tokens([], 0, now=0), 2048)

    def test_unseen_decodes_do_not_constrain(self):
        b = SlackBudget(max_tokens=2048)
        self.assertEqual(b.step_allow([('a', 3)], now=1.0), math.inf)

    def test_on_pace_request_gets_frac_slo(self):
        b = SlackBudget(slo_tpot=0.05, frac=0.8)
        b.on_outputs([('a', 1)], now=0.0)
        # 10 tokens in exactly 0.5 s: zero slack -> step may take 0.8 * 50 ms.
        self.assertAlmostEqual(b.step_allow([('a', 11)], now=0.5), 0.04)

    def test_banked_slack_allows_longer_steps(self):
        b = SlackBudget(slo_tpot=0.05, frac=0.8)
        b.on_outputs([('a', 1)], now=0.0)
        # 21 tokens in 0.5 s (25 ms each): 0.5 s banked -> 0.8 * 0.55 s.
        self.assertAlmostEqual(b.step_allow([('a', 21)], now=0.5), 0.8 * 0.55)

    def test_tightest_request_wins_and_lost_causes_ignored(self):
        b = SlackBudget(slo_tpot=0.05, frac=0.8)
        b.on_outputs([('rich', 1), ('tight', 1), ('lost', 1)], now=0.0)
        decodes = [('rich', 21), ('tight', 11), ('lost', 2)]   # 'lost': 1 token in 0.5 s, cannot recover
        self.assertAlmostEqual(b.step_allow(decodes, now=0.5), 0.04)
        self.assertAlmostEqual(b.step_allow([('rich', 21), ('lost', 2)], now=0.5), 0.8 * 0.55)

    def test_prefill_tokens_from_step_model(self):
        m = StepModel(a=0.010, b=0.0001, k=0.0001)
        b = SlackBudget(slo_tpot=0.05, frac=0.8, min_prefill=64, max_tokens=2048, model=m)
        b.on_outputs([('a', 1)], now=0.0)
        # allow 40 ms; 100 decode tokens cost 10 + 10 = 20 ms; 20 ms / 0.1 ms = 200 prefill tokens.
        self.assertEqual(b.prefill_tokens([('a', 11)], 100, now=0.5), 200)
        # Overloaded decode part: still the min_prefill floor (no starvation).
        self.assertEqual(b.prefill_tokens([('a', 11)], 400, now=0.5), 64)
        # Capped by max_tokens - decode tokens.
        b.on_outputs([('r', 1)], now=0.0)
        self.assertEqual(b.prefill_tokens([('r', 1001)], 100, now=1.0), 2048 - 100)

    def test_step_model_learns(self):
        m = StepModel(a=0.012, b=0.0001, k=0.0002, alpha=0.2)
        for _ in range(100):
            m.observe(50, 0, 0.020 + 0.0001 * 50)      # true a = 20 ms
        self.assertAlmostEqual(m.a, 0.020, places=4)
        for _ in range(200):
            m.observe(50, 1000, m.decode_time(50) + 1000 * 0.00012)
        self.assertAlmostEqual(m.k, 0.00012, places=6)
        k = m.k
        m.observe(50, 10, 1.0)                          # tiny prefill: ignored for k
        m.observe(50, 1000, 30.0)                       # absurd duration: ignored
        self.assertEqual(m.k, k)

    def test_forget(self):
        b = SlackBudget()
        b.on_outputs([('a', 1), ('b', 1)], now=0)
        b.forget({'b'})
        self.assertEqual(set(b.first), {'b'})


if __name__ == '__main__':
    unittest.main()
