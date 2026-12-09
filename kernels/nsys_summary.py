"""K0: summarize an nsys capture of the vLLM server into the categories that gate K2–K5 (docs/plan_tier1_kv.md).

Input: CSVs from
  nsys stats --report cuda_gpu_kern_sum --format csv -o <prefix> <file>.nsys-rep   -> <prefix>_cuda_gpu_kern_sum.csv
  nsys stats --report cuda_api_sum      --format csv -o <prefix> <file>.nsys-rep   -> <prefix>_cuda_api_sum.csv

  python -m kernels.nsys_summary <prefix> --window-s 20 --out kernel_summary.md
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

# first match wins; patterns are matched against the lower-cased kernel name
CATEGORIES = [
    # torch.compile (inductor) fusions are elementwise/reduction kernels even when their name lists a neighbouring op
    # such as marlin_gemm ("triton_red_fused_fused_add_rms_norm_marlin_gemm_0")
    ('norm/rope/act', r'^triton_'),
    # FlashInfer tensor-core decode (vLLM uses it for GQA group 5) runs BatchPrefill with MaskMode 0 (no mask);
    # real prefill is causal (MaskMode 1). Merge-states kernels combine split-KV decode partials.
    ('attention/decode', r'batchdecode|decode.*attention|paged_attention|single_decode|'
                         r'batchprefill.*maskmode\)0|mergestate'),
    ('attention/prefill', r'batchprefill|prefill|flash.*fwd|fmha|attention'),
    ('gemm/marlin', r'marlin'),
    ('gemm/other', r'gemm|cutlass|sm80_xmma|ampere_.*gemm|cublas|matmul'),
    ('norm/rope/act', r'rms_?norm|layernorm|rotary|rope|silu|act_and_mul|gelu'),
    ('sampling/logits', r'sampl|softmax|topk|top_k|argmax|logit'),
    ('kv-cache write', r'reshape_and_cache|append_paged|cache_kernel'),
    ('memcpy/memset', r'memcpy|memset'),
]
K5B_APIS = ('cudaMalloc', 'cudaFree', 'cudaMallocAsync', 'cudaFreeAsync', 'cuMemCreate', 'cuMemMap',
            'cudaGraphInstantiate', 'cudaGraphExecUpdate', 'cudaStreamBeginCapture')


def category(name):
    n = name.lower()
    for cat, pat in CATEGORIES:
        if re.search(pat, n):
            return cat
    return 'other'


def read_csv(path):
    with open(path, newline='', encoding='utf-8', errors='replace') as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith(('Processing', 'NOTICE', 'WARNING'))]
    return list(csv.DictReader(lines))


def col(row, *names):
    for n in names:
        for k in row:
            if k and k.strip().lower() == n.lower():
                return row[k]
    raise KeyError(names)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('prefix', help='path prefix of the nsys stats CSVs')
    p.add_argument('--window-s', type=float, required=True, help='capture window length (s)')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    kern = read_csv(f'{a.prefix}_cuda_gpu_kern_sum.csv')
    by_cat, top = defaultdict(float), []
    for r in kern:
        ns = float(col(r, 'Total Time (ns)', 'Total Time'))
        name = col(r, 'Name')
        by_cat[category(name)] += ns
        top.append((ns, int(float(col(r, 'Instances'))), name))
    gpu_ns = sum(by_cat.values())
    win_ns = a.window_s * 1e9
    lines = ['# K0 kernel summary', '',
             f'capture window {a.window_s:g} s; GPU busy {gpu_ns / win_ns:.1%} of the window '
             f'(idle / gaps between kernels ≈ {max(0.0, 1 - gpu_ns / win_ns):.1%})', '',
             '| category | GPU time share | ms per s of wall time |', '|---|---|---|']
    for cat, ns in sorted(by_cat.items(), key=lambda kv: -kv[1]):
        lines.append(f'| {cat} | {ns / gpu_ns:.1%} | {ns / win_ns * 1e3:.1f} |')
    dec = by_cat.get('attention/decode', 0) / gpu_ns if gpu_ns else 0
    lines += ['', f'**decode attention share = {dec:.1%}** → '
              + ('K2/K3 first (≥ 30%)' if dec >= 0.30 else
                 'K2/K3/K5a ceiling < 15%: restrict to agent / parallel_sampling' if dec < 0.15 else
                 'K2/K3 worthwhile, moderate ceiling'), '',
              '## Top 15 kernels', '', '| GPU time share | instances | category | kernel |', '|---|---|---|---|']
    for ns, inst, name in sorted(top, reverse=True)[:15]:
        lines.append(f'| {ns / gpu_ns:.1%} | {inst} | {category(name)} | `{name[:110]}` |')
    api_path = Path(f'{a.prefix}_cuda_api_sum.csv')
    if api_path.exists():
        lines += ['', '## K5b: allocation / graph APIs inside the window', '',
                  '| API | calls | total ms | share of window |', '|---|---|---|---|']
        hit = 0.0
        for r in read_csv(api_path):
            name = col(r, 'Name')
            if name.startswith(K5B_APIS):
                ns = float(col(r, 'Total Time (ns)', 'Total Time'))
                hit += ns
                lines.append(f"| {name} | {col(r, 'Num Calls', 'Calls')} | {ns / 1e6:.2f} | {ns / win_ns:.2%} |")
        lines.append('')
        lines.append(f'K5b gate (≥ 1% of window): {"PASS → prototype cuMemMap" if hit / win_ns >= 0.01 else "fail → close K5b"}'
                     f' ({hit / win_ns:.2%})')
    md = '\n'.join(lines) + '\n'
    print(md)
    if a.out:
        a.out.write_text(md, encoding='utf-8')


if __name__ == '__main__':
    main()
