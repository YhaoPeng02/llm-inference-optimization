import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def cuda_time(fn, iters=20, warmup=3):
    """返回单次平均耗时（秒），用 CUDA event 计时。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / 1000 / iters


def save(name, data):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\n已写入 {path}")


def load(name):
    path = os.path.join(RESULTS, name)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def env_info():
    p = torch.cuda.get_device_properties(0)
    return {"gpu": p.name, "mem_GB": p.total_memory / 1e9, "torch": torch.__version__,
            "cuda": torch.version.cuda, "sm_count": p.multi_processor_count}
