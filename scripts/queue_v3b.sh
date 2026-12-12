#!/usr/bin/env bash
# V3-A 真机验证：余量驱动的 prefill 预算插件（vllm_patches/slack_scheduler.py）
#   nohup bash scripts/queue_v3b.sh > queue_v3b.out 2>&1 &     → vllm_v3_batch2.tar.gz
set -o pipefail
cd "$(dirname "$0")/.."
# 0. 插件能否加载：起服务、确认日志里有 SlackScheduler，再关掉
bash scripts/vllm.sh serve B1_SLACK || { echo "!! B1_SLACK 启动失败"; exit 1; }
sleep 5
LOG=$(ls -t results/vllm/B1_SLACK/server_*.log | head -1)
echo "== 插件与异步调度相关日志（$LOG）"
grep -iE "SlackScheduler|custom scheduler|async" "$LOG" | grep -v "non-default args" | cut -c1-300 | head -20
if ! grep -q "SlackScheduler (AsyncScheduler)" "$LOG"; then
  echo "!! 日志里没有 'SlackScheduler (AsyncScheduler)'：插件没加载或没基于 AsyncScheduler"; bash scripts/vllm.sh stop; exit 1
fi
bash scripts/vllm.sh stop
# 1. 与 B1 / B1_MBT256 同倍率对比
for w in "shared_prefix 0.19 0.2 0.211" "multiturn 0.794 0.835 0.879" "mixed 0.118 0.131 0.145" "parallel_sampling 0.841 1.261"; do
  bash scripts/vllm.sh recheck B1_SLACK $w || echo "!! B1_SLACK $w failed"
done
# 2. 更高负载：B1 在这里已经不达标，看余量预算和固定 256 谁走得更远
bash scripts/vllm.sh recheck B1_SLACK shared_prefix 0.23 0.25 0.28 || true
bash scripts/vllm.sh recheck B1_MBT256 shared_prefix 0.23 0.25 0.28 || true
bash scripts/vllm.sh recheck B1_SLACK multiturn 0.92 0.97 || true
bash scripts/vllm.sh recheck B1_MBT256 multiturn 0.92 0.97 || true
# 3. 插件开销：只记账不改预算，应与 B1 一致
VLLM_SLACK_OFF=1 bash scripts/vllm.sh recheck B1_SLACKOFF shared_prefix 0.19 0.2 0.211 || true
tar czf vllm_v3_batch2.tar.gz $(ls -d results/vllm/B1_SLACK* results/vllm/B1_MBT256/recheck_12* 2>/dev/null)
echo "✅ $(pwd)/vllm_v3_batch2.tar.gz"
