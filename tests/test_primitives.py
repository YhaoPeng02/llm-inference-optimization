"""Unit tests for the U series (docs/plan_u_primitives.md). Pure-Python parts always run; torch parts skip without torch.
python -m unittest tests.test_primitives"""
import json
import struct
import tempfile
import unittest
from pathlib import Path

from bench import load
from kernels import kv_compress

try:
    import torch
except ImportError:
    torch = None


def bf16_exp(x):
    """Exponent field of float32 x rounded toward zero to bf16 (pure Python)."""
    return (struct.unpack('<I', struct.pack('<f', x))[0] >> 23) & 0xFF


class HeaderVariantTest(unittest.TestCase):
    def test_original_workloads_unchanged_and_variants_not_default(self):
        self.assertEqual(load.NAMES, ('multiturn', 'shared_prefix', 'parallel_sampling', 'agent', 'mixed'))
        self.assertTrue(set(load.VARIANT_NAMES).isdisjoint(load.NAMES))

    def test_hdr_prepends_hdrtail_appends_same_header(self):
        base = load.make_rows('shared_prefix', 0.1, 20, seed=1)
        hdr = load.make_rows('shared_prefix.hdr', 0.1, 20, seed=1)
        tail = load.make_rows('shared_prefix.hdrtail', 0.1, 20, seed=1)
        self.assertEqual(len(base), len(hdr))
        self.assertEqual(len(base), len(tail))
        for b, h, t in zip(base, hdr, tail):
            n = len(h['prompt']) - len(b['prompt'])
            self.assertTrue(7 <= n <= 40)
            self.assertEqual(h['prompt'][n:], b['prompt'])
            self.assertEqual(t['prompt'][:len(b['prompt'])], b['prompt'])
            self.assertEqual(h['prompt'][:n], t['prompt'][len(b['prompt']):])
            self.assertTrue(all(30000 <= x < 60000 for x in h['prompt'][:n]))
            self.assertEqual(h['tag'], b['tag'] + '.hdr')
            for k in ('id', 'max_tokens', 'at', 'parent', 'after'):
                self.assertEqual(b.get(k), h.get(k))

    def test_headers_differ_per_request(self):
        rows = load.make_rows('agent.hdr', 0.5, 60, seed=0)
        heads = {tuple(load.header_tokens(0, r['id'])) for r in rows}
        self.assertEqual(len(heads), len(rows))

    def test_bad_variant_rejected(self):
        with self.assertRaises(ValueError):
            load.make_rows('mixed.hdr', 1, 10)
        with self.assertRaises(ValueError):
            load.make_rows('agent.foo', 1, 10)


class BdiAccountingTest(unittest.TestCase):
    def test_group_cost_escape_rule(self):
        # base 130; deltas 0,1,2,3,7 ; b=2 -> code 3 is the escape marker -> deltas >= 3 escape
        exps = [130, 129, 128, 127, 123]
        self.assertEqual(kv_compress.group_cost_bits(exps, 2), 5 * 2 + 2 * 8 + 8)
        self.assertEqual(kv_compress.group_cost_bits(exps, 3), 5 * 3 + 1 * 8 + 8)
        self.assertEqual(kv_compress.group_cost_bits(exps, 4), 5 * 4 + 0 + 8)

    def test_exponent_extraction_reference(self):
        self.assertEqual(bf16_exp(1.0), 127)
        self.assertEqual(bf16_exp(-3.0), 128)
        self.assertEqual(bf16_exp(0.25), 125)


@unittest.skipIf(torch is None, 'torch not installed')
class BdiTorchTest(unittest.TestCase):
    def test_torch_stats_match_reference(self):
        torch.manual_seed(0)
        x = (torch.randn(2, 32, 64) * torch.exp(torch.randn(64))).to(torch.bfloat16)
        bits = x.view(torch.int16).to(torch.int32) & 0xFFFF
        exp = ((bits >> 7) & 0xFF).tolist()
        for b in kv_compress.DELTA_BITS:
            total = 0
            n = 0
            for h in range(2):
                for blk in range(2):
                    for d in range(64):
                        g = [exp[h][blk * 16 + t][d] for t in range(16)]
                        total += kv_compress.group_cost_bits(g, b) + 8 * 16
                        n += 16
            ratio_ref = total / (n * 16)
            got = kv_compress.bdi_stats(x, 'chan16')[b]['ratio']
            self.assertAlmostEqual(got, ratio_ref, places=9)

    def test_bfp8_error_small_bfp6_larger(self):
        x = torch.randn(1, 32, 64).to(torch.bfloat16)
        e8, e6 = kv_compress.bfp_error(x, 'chan16', 8), kv_compress.bfp_error(x, 'chan16', 6)
        self.assertLess(e8, 0.03)
        self.assertLess(e8, e6)


class U4ReportTest(unittest.TestCase):
    def test_report_reads_probes(self):
        from kernels import bench_primitives as bp
        with tempfile.TemporaryDirectory() as d:
            for w, hit in (('agent', .87), ('agent.hdr', .05), ('agent.hdrtail', .86)):
                p = Path(d) / w
                p.mkdir()
                raw = {'vllm:prefix_cache_hits_total': hit * 1000, 'vllm:prefix_cache_queries_total': 1000}
                s = dict(workload=w, mult=0.4, ttft_p50=.1, ttft_p99=.5, tpot_p50=.03, tpot_p99=.04, **{'pass': True},
                         server=dict(prefix_hit_rate=hit, raw=raw))
                (p / 'probes.jsonl').write_text(json.dumps(s) + '\n', encoding='utf-8')

            class A:
                pass
            a = A()
            a.dir, a.out = d, Path(d) / 'out'
            bp.run_u4report(a)
            md = (a.out / 'u4a.md').read_text(encoding='utf-8')
            self.assertIn('82.0 pp drop → real', md)
            self.assertIn('header-last 86.0% (recovers)', md)


if __name__ == '__main__':
    unittest.main()
