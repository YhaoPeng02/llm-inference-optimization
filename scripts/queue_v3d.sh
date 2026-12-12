#!/usr/bin/env bash
# V3-B：按 batch 大小调投机长度（vLLM 内置 num_speculative_tokens_per_batch_size），聊天负载同倍率扫描
# 之后接着跑队头阻塞诊断（queue_v3c.sh）。全程约 1.5–2.5 小时。
#   nohup bash scripts/queue_v3d.sh > queue_v3d.out 2>&1 &     → vllm_v3_batch4.tar.gz（+ vllm_v3_batch3.tar.gz）
set -o pipefail
cd "$(dirname "$0")/.."
for c in B1_EAGLE3_DYN B1_EAGLE3_DYN0; do
  WORKLOADS=sharegpt BENCH_MODE=sweep BENCH_ARGS="--mults 0.25 0.5 0.75 1 1.25" bash scripts/vllm.sh run $c \
    || { echo "!! $c 失败，服务日志开头的错误："; grep -h -m5 -iE "error|invalid|must|assert" $(ls -t results/vllm/$c/server_*.log | head -1) | cut -c1-300; }
done
tar czf vllm_v3_batch4.tar.gz $(ls -d results/vllm/B1_EAGLE3_DYN results/vllm/B1_EAGLE3_DYN0 2>/dev/null)
echo "✅ $(pwd)/vllm_v3_batch4.tar.gz"
bash scripts/queue_v3c.sh
