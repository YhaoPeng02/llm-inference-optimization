"""E0-c: 用真实 Qwen3-14B 校验代价模型。

在真实模型上测 prefill 与 decode 的单步耗时，和 CostModel（用 results/ 下的实测参数校准）
的预测对比。差值主要来自 HF eager 实现的 Python/launch 开销——这本身就是
"CPU 发起开销"的直接证据（见 bench_compute 的 eager vs graph）。

需要 transformers>=4.51（Qwen3 支持）。用法:
  python -m bench.bench_real --model /data/models/Qwen3-14B --hw a800
"""
import argparse
import time

import torch

from bench.common import save, env_info, RESULTS
from kvsim.config import get_model, HW_PRESETS
from kvsim.costmodel import CostModel, load_calibration


def timed(fn, iters):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="模型目录")
    ap.add_argument("--hw", default="a800", choices=list(HW_PRESETS))
    args = ap.parse_args()

    try:
        import transformers
        from transformers import AutoModelForCausalLM, DynamicCache
    except ImportError:
        print("未安装 transformers，跳过。安装: pip install -U 'transformers>=4.51' accelerate")
        return

    spec = get_model(args.model)
    hw = load_calibration(HW_PRESETS[args.hw], RESULTS)
    cost = CostModel(spec, hw, 16)
    out = {"env": env_info(), "model": spec.name, "transformers": transformers.__version__,
           "hw_used_for_prediction": hw.__dict__}
    print(out["env"], "transformers", transformers.__version__)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="sdpa")
    model.eval()
    print(f"加载模型 {time.time() - t0:.0f}s，显存占用 {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    vocab = model.config.vocab_size

    # ---------------------------------------------------------------- prefill
    print("\n[1] prefill（单请求，无 KV 前缀）")
    print(f"  {'tokens':>7} | {'实测ms':>9} {'预测ms':>9} {'实测/预测':>9}")
    out["prefill"] = []
    with torch.inference_mode():
        for L in [128, 512, 2048, 8192]:
            ids = torch.randint(0, vocab, (1, L), device="cuda")
            timed(lambda: model(ids, use_cache=False, logits_to_keep=1), 1)      # 预热
            t, _ = timed(lambda: model(ids, use_cache=False, logits_to_keep=1), 3)
            p = cost.step_time(0, 0, [(L, 0)])
            out["prefill"].append({"tokens": L, "measured_ms": t * 1e3, "predicted_ms": p * 1e3})
            print(f"  {L:7d} | {t * 1e3:9.1f} {p * 1e3:9.1f} {t / p:9.2f}")

    # ---------------------------------------------------------------- decode
    print("\n[2] decode 单步（batch × 上下文）")
    print(f"  {'batch':>5} {'ctx':>6} | {'实测ms':>9} {'预测ms':>9} {'实测/预测':>9}")
    out["decode"] = []
    with torch.inference_mode():
        for B, ctx in [(1, 1024), (8, 1024), (32, 1024), (64, 1024), (16, 4096), (32, 4096)]:
            try:
                ids = torch.randint(0, vocab, (B, ctx), device="cuda")
                cache = DynamicCache()
                model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                nxt = torch.randint(0, vocab, (B, 1), device="cuda")
                for _ in range(2):
                    model(nxt, past_key_values=cache, use_cache=True)
                t, _ = timed(lambda: model(nxt, past_key_values=cache, use_cache=True), 5)
                p = cost.step_time(B, B * (ctx + 5), [])
                out["decode"].append({"batch": B, "ctx": ctx, "measured_ms": t * 1e3, "predicted_ms": p * 1e3})
                print(f"  {B:5d} {ctx:6d} | {t * 1e3:9.1f} {p * 1e3:9.1f} {t / p:9.2f}")
                del cache, ids
                torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError:
                print(f"  {B:5d} {ctx:6d} | OOM，跳过")
                torch.cuda.empty_cache()

    print("\n说明：decode 的 实测/预测 明显 >1 时，多出来的部分主要是 HF eager 的逐 kernel 发起开销，"
          "\n真实引擎用 CUDA Graph + 调度/计算重叠来消除它（对应 CPU 的批量提交）。")
    save("real.json", out)


if __name__ == "__main__":
    main()
