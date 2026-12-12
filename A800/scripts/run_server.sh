#!/usr/bin/env bash
# 在 GPU 服务器（默认 A800 + 14B）上一键运行：实测校准 → 模拟实验 → 打包结果
# 用法: bash scripts/run_server.sh [模型 14b|7b] [硬件预设 a800|4090]
set -e
cd "$(dirname "$0")/.."
MODEL=${1:-14b}
HW=${2:-a800}
mkdir -p results
LOG=results/run_$(date +%m%d_%H%M).log
{
  echo "==== 环境 ===="
  nvidia-smi --query-gpu=name,memory.total,clocks.max.memory,pcie.link.gen.max,pcie.link.width.max --format=csv
  nvidia-smi topo -m || true
  python -c "import torch;print('torch', torch.__version__, 'cuda', torch.version.cuda)"
  nproc; free -g | head -2

  echo; echo "==== [0/3] 不变量测试 ===="
  python -m tests.test_sim "$(nproc)"

  echo; echo "==== [1/3] PCIe 实测 ===="
  python -m bench.bench_pcie --model "$MODEL"

  echo; echo "==== [2/3] 算力/带宽实测 + 重算vs搬回 ===="
  python -m bench.bench_compute --model "$MODEL"

  echo; echo "==== [3/3] 模拟实验（用实测参数校准）===="
  python -m experiments.run_experiments --calib results --model "$MODEL" --hw "$HW" --jobs "$(nproc)"
} 2>&1 | tee "$LOG"

tar czf results.tar.gz results
echo "完成：请把 results.tar.gz（或 results/ 目录）下载回本机 E:/类比学习/ 下"
