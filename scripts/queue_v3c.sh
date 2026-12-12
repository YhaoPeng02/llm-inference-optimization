#!/usr/bin/env bash
# V3 诊断：vLLM 是否存在"队头阻塞"（prefill 中的请求用完预算、排在后面的 decode 整步被跳过）
#   nohup bash scripts/queue_v3c.sh > queue_v3c.out 2>&1 &     → vllm_v3_batch3.tar.gz
# 1. 原版行为（插件只记账，不改任何东西）下测跳过率；2. 跳过率 > 0.5% 才测 decode 优先排序。
set -o pipefail
cd "$(dirname "$0")/.."
VLLM_SLACK_OFF=1 bash scripts/vllm.sh recheck B1_SLACKOFF shared_prefix 0.2 0.211 || true
VLLM_SLACK_OFF=1 bash scripts/vllm.sh recheck B1_SLACKOFF multiturn 0.879 || true
LOGS=$(ls -t results/vllm/B1_SLACKOFF/server_*.log | head -2)
if ! grep -q "HOL skips" $LOGS; then
  echo "!! 日志里没有 'HOL skips'：服务器上的 vllm_patches/slack_scheduler.py 是旧版本（没有跳过计数），请上传新版后重跑"
  exit 1
fi
echo "== HOL 跳过统计（原版调度顺序）"
grep -h "HOL skips" $LOGS | sed 's/.*SlackScheduler: //'
RATE=$(grep -h "HOL skips" $LOGS | python3 -c "
import re, sys
sk = dw = 0
for l in sys.stdin:
    m = re.search(r'HOL skips: (\d+) of (\d+)', l)
    if m: sk += int(m.group(1)); dw += int(m.group(2))
print(f'{100 * sk / max(1, dw):.3f}')")
echo "总跳过率 ${RATE}%"
if python3 -c "import sys; sys.exit(0 if float('$RATE') > 0.5 else 1)"; then
  echo "== 跳过率 > 0.5%：测 decode 优先排序"
  VLLM_SLACK_OFF=1 VLLM_DECODE_FIRST=1 bash scripts/vllm.sh recheck B1_DFIRST shared_prefix 0.2 0.211 || true
  VLLM_SLACK_OFF=1 VLLM_DECODE_FIRST=1 bash scripts/vllm.sh recheck B1_DFIRST multiturn 0.879 || true
  grep -h "HOL skips" $(ls -t results/vllm/B1_DFIRST/server_*.log | head -2) | sed 's/.*SlackScheduler: //'
else
  echo "== 跳过率可忽略：不测 decode 优先排序"
fi
tar czf vllm_v3_batch3.tar.gz $(ls -d results/vllm/B1_SLACKOFF results/vllm/B1_DFIRST 2>/dev/null)
echo "✅ $(pwd)/vllm_v3_batch3.tar.gz"
