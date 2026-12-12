#!/usr/bin/env bash
# V3（CPU 技术迁移）第一批真机实验，一次跑完、统一打包（不会互相覆盖）。
#   nohup bash scripts/queue_v3.sh > queue_v3.out 2>&1 &     → vllm_v3_batch1.tar.gz
# 1. 抽取 vLLM 源码（D 级联注意力、F 默认值、A 调度器代码）
# 2. 在 B1 的边界倍率上测 E（block 32/64）、F（异步调度）、A 的粗近似（每步 256 token）
#    B1 本身在这些倍率上已有数据（W8FI_MBT2048），不重跑。
set -o pipefail
cd "$(dirname "$0")/.."
bash scripts/inspect_vllm.sh || echo "!! inspect failed"
for c in ${CONFIGS:-B1_MBT256 B1_ASYNC B1_BS32 B1_BS64}; do
  bash scripts/vllm.sh recheck "$c" shared_prefix 0.19 0.2 0.211 || echo "!! $c shared_prefix failed"
  bash scripts/vllm.sh recheck "$c" multiturn 0.794 0.835 0.879 || echo "!! $c multiturn failed"
  bash scripts/vllm.sh recheck "$c" mixed 0.118 0.131 0.145 || echo "!! $c mixed failed"
  bash scripts/vllm.sh recheck "$c" parallel_sampling 0.841 1.261 || echo "!! $c parallel_sampling failed"
done
tar czf vllm_v3_batch1.tar.gz results/vllm/inspect $(ls -d results/vllm/B1_*/recheck_* results/vllm/B1_*/server_*.log 2>/dev/null)
echo "✅ $(pwd)/vllm_v3_batch1.tar.gz"
