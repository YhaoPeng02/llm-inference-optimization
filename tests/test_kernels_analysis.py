"""CPU unit tests for kernels/analyze_qk.py and kernels/nsys_summary.py (skipped without torch).
python -m unittest tests.test_kernels_analysis"""
import os
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # local machine without torch
    torch = None


@unittest.skipIf(torch is None, 'torch not installed')
class QuestTest(unittest.TestCase):
    def setUp(self):
        from kernels import analyze_qk
        self.m = analyze_qk
        torch.manual_seed(0)

    def test_block_minmax_partial_block(self):
        k = torch.arange(20 * 2, dtype=torch.float32).view(20, 2)
        kmin, kmax = self.m.block_minmax(k)
        self.assertEqual(kmin.shape, (2, 2))
        self.assertEqual(kmin[1].tolist(), k[16].tolist())
        self.assertEqual(kmax[1].tolist(), k[19].tolist())

    def test_upper_bound_dominates_true_scores(self):
        k = torch.randn(64, 8)
        q = torch.randn(8)
        kmin, kmax = self.m.block_minmax(k)
        ub = torch.maximum(q * kmin, q * kmax).sum(-1)
        true = (k @ q).view(4, 16).amax(-1)
        self.assertTrue(torch.all(ub >= true - 1e-5))

    def test_full_budget_recall_is_one_and_hot_block_found(self):
        H, KVH, L, D = 4, 2, 256, 16
        k = torch.randn(KVH, L, D) * 0.1
        u = torch.randn(KVH, D)
        q = u.repeat_interleave(2, 0)[:, None, :].expand(H, 4, D).clone()   # all heads of a group look for u
        # plant a strongly matching block in the middle (block 6 of 16) for each group
        for g in range(KVH):
            k[g, 96:112] = u[g] * 5
        q_pos = torch.arange(L - 4, L)
        res = self.m.quest_layer(q, k, q_pos, group=2, fracs=[1.0, 1 / 16])
        self.assertAlmostEqual(res[1.0]['recall_mean'], 1.0, places=4)
        self.assertAlmostEqual(res[1.0]['oracle_p5'], 1.0, places=4)
        # 1/16 of 16 blocks = 1 extra block + sink + 2 recent: the planted block must be picked
        self.assertGreater(res[1 / 16]['recall_mean'], 0.8)
        self.assertLessEqual(res[1 / 16]['recall_mean'], res[1 / 16]['oracle_mean'] + 1e-6)
        self.assertLess(res[1 / 16]['read_frac'], 0.3)

    def test_causal_mask_respected(self):
        L, D = 64, 8
        k = torch.randn(1, L, D)
        q = torch.randn(1, 1, D)
        q_pos = torch.tensor([20])                      # sees blocks 0 and 1 only
        res = self.m.quest_layer(q, k, q_pos, group=1, fracs=[1.0])
        self.assertAlmostEqual(res[1.0]['recall_mean'], 1.0, places=5)
        self.assertAlmostEqual(res[1.0]['read_frac'], 1.0, places=5)


@unittest.skipIf(torch is None, 'torch not installed')
class RollbackTest(unittest.TestCase):
    def setUp(self):
        from kernels import analyze_qk
        self.m = analyze_qk

    def _run(self, scores_1d, tile, chunk, taus):
        # build q/k so that q.k / sqrt(D) reproduces the given scores: D=1, q=sqrt(1)=1
        L = len(scores_1d)
        k = torch.tensor(scores_1d, dtype=torch.float32).view(1, L, 1)
        q = torch.ones(1, 1, 1)
        return self.m.rollback_layer(q, k, torch.tensor([L - 1]), 1, [tile], [chunk], taus)

    def test_monotone_increasing_rolls_back_every_tile(self):
        r = self._run(list(range(16)), tile=4, chunk=16, taus=[0.0])
        self.assertAlmostEqual(r['t4_c16_tau0.00']['rate'], 1.0)
        self.assertEqual(r['t4_c16_tau0.00']['tiles'], 3)

    def test_sink_first_never_rolls_back(self):
        r = self._run([10.0] + [0.0] * 15, tile=4, chunk=16, taus=[0.0])
        self.assertEqual(r['t4_c16_tau0.00']['rate'], 0.0)

    def test_tau_absorbs_small_increases_and_chunks_restart(self):
        s = [0, 0, 0, 0, 1, 1, 1, 1, 9, 9, 9, 9, 10, 10, 10, 10]
        r = self._run(s, tile=4, chunk=8, taus=[0.0, 2.0])
        # chunks [0..7] and [8..15]: one non-first tile each; both increase by 1
        self.assertAlmostEqual(r['t4_c8_tau0.00']['rate'], 1.0)
        self.assertAlmostEqual(r['t4_c8_tau2.00']['rate'], 0.0)

    def test_future_tiles_excluded(self):
        L = 16
        k = torch.arange(L, dtype=torch.float32).view(1, L, 1)
        r = self.m.rollback_layer(torch.ones(1, 1, 1), k, torch.tensor([7]), 1, [4], [16], [0.0])
        self.assertEqual(r['t4_c16_tau0.00']['tiles'], 1)   # only tile [4..7] is live after the first


class NsysSummaryTest(unittest.TestCase):
    def test_categories_and_report(self):
        from kernels import nsys_summary as ns
        self.assertEqual(ns.category('BatchDecodeWithPagedKVCacheKernel<...>'), 'attention/decode')
        self.assertEqual(ns.category('Marlin<256, 1, 8>'), 'gemm/marlin')
        self.assertEqual(ns.category('vllm::rms_norm_kernel'), 'norm/rope/act')
        with tempfile.TemporaryDirectory() as d:
            pre = Path(d) / 'stats'
            Path(f'{pre}_cuda_gpu_kern_sum.csv').write_text(
                'Time (%),Total Time (ns),Instances,Avg (ns),Name\n'
                '60,6000000000,100,1,Marlin<256>\n40,4000000000,100,1,BatchDecodeWithPagedKVCacheKernel\n',
                encoding='utf-8')
            Path(f'{pre}_cuda_api_sum.csv').write_text(
                'Time (%),Total Time (ns),Num Calls,Avg (ns),Name\n1,300000000,3,1,cudaMalloc\n', encoding='utf-8')
            import subprocess
            import sys
            out = subprocess.run([sys.executable, '-m', 'kernels.nsys_summary', str(pre), '--window-s', '20'],
                                 capture_output=True, text=True, encoding='utf-8', check=True,
                                 cwd=Path(__file__).resolve().parents[1],
                                 env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}).stdout
            self.assertIn('decode attention share = 40.0%', out)
            self.assertIn('K2/K3 first', out)
            self.assertIn('GPU busy 50.0%', out)
            self.assertIn('PASS → prototype cuMemMap', out)   # 0.3 s of cudaMalloc in a 20 s window = 1.5%


if __name__ == '__main__':
    unittest.main()
