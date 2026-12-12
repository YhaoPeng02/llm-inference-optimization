#!/usr/bin/env bash
# V3-B 收尾 + 队头阻塞诊断（约 2.5–3 小时）
#   nohup bash scripts/queue_v3e.sh > queue_v3e.out 2>&1 &     → vllm_v3_batch5.tar.gz（+ vllm_v3_batch3.tar.gz）
set -o pipefail
cd "$(dirname "$0")/.."
# 0. 插件版本：必须带队头阻塞计数（"HOL skips"），否则第 3 步无意义
grep -q "HOL skips" vllm_patches/slack_scheduler.py || { echo "!! vllm_patches/slack_scheduler.py 是旧版本，请先上传新版"; exit 1; }
# 1. 新投机长度表 3/1/1，seed 0 全扫描
WORKLOADS=sharegpt BENCH_MODE=sweep BENCH_ARGS="--mults 0.25 0.5 0.75 1 1.25" bash scripts/vllm.sh run B1_EAGLE3_DYN1 || echo "!! DYN1 failed"
# 2. 换 seed 重复：B1、DYN、DYN1 在高负载段（区分真实差异和 P99 噪声）
for c in B1 B1_EAGLE3_DYN B1_EAGLE3_DYN1; do
  BENCH_ARGS="--seed 1" bash scripts/vllm.sh recheck $c sharegpt 0.75 1 1.25 || echo "!! $c seed1 failed"
done
tar czf vllm_v3_batch5.tar.gz $(ls -d results/vllm/B1_EAGLE3_DYN1 results/vllm/B1/recheck_* results/vllm/B1_EAGLE3_DYN/recheck_* 2>/dev/null)
echo "✅ $(pwd)/vllm_v3_batch5.tar.gz"
# 3. 队头阻塞诊断（新版插件）
bash scripts/queue_v3c.sh
