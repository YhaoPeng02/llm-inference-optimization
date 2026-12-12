#!/usr/bin/env bash
# 抽取 vLLM 源码中与 V3 候选相关的部分，供本地分析（不改任何东西）。
#   bash scripts/inspect_vllm.sh   → vllm_inspect.tar.gz（源码副本 + grep 摘要）
# 回答：D 级联注意力是否可用/默认开启；F 异步调度是否已是默认；A 每步 token 预算在调度器哪里设定；
#       B 投机长度是否已有动态调整；E FlashInfer 支持哪些 block size。
set -eo pipefail
cd "$(dirname "$0")/.."
VENV=${VENV:-/root/venvs/vllm}
# shellcheck disable=SC1091
source "$VENV/bin/activate"
OUT=results/vllm/inspect
rm -rf "$OUT"; mkdir -p "$OUT/src"
PKG=$(python -c "import vllm, os; print(os.path.dirname(vllm.__file__))")
python -c "import vllm; print('vllm', vllm.__version__)" > "$OUT/summary.txt"
echo "package: $PKG" >> "$OUT/summary.txt"

# 源码副本：调度器、调度配置、注意力后端、投机解码
for f in v1/core/sched/scheduler.py v1/core/sched/output.py v1/core/sched/request_queue.py \
         config/scheduler.py config/speculative.py config/cache.py \
         v1/attention/backends/flashinfer.py v1/attention/backends/flash_attn.py \
         v1/attention/backends/utils.py v1/worker/gpu_model_runner.py v1/spec_decode/eagle.py \
         v1/spec_decode/ngram_proposer.py v1/request.py; do
  if [ -f "$PKG/$f" ]; then mkdir -p "$OUT/src/$(dirname "$f")"; cp "$PKG/$f" "$OUT/src/$f"; else echo "missing: $f" >> "$OUT/summary.txt"; fi
done
# 文件位置可能变过：按关键字再找一遍
{
  echo; echo "== files mentioning token_budget (scheduler candidates)"
  grep -rl "token_budget" "$PKG/v1" --include=*.py | sed "s|$PKG/||" | head -20
  echo; echo "== D cascade attention"
  grep -rn -i "cascade" "$PKG/v1/attention" "$PKG/config" "$PKG/v1/worker" --include=*.py | sed "s|$PKG/||" | head -40
  echo; echo "== F async scheduling default"
  grep -rn "async_scheduling" "$PKG/config" "$PKG/engine/arg_utils.py" --include=*.py | sed "s|$PKG/||" | head -20
  echo; echo "== A per-step budget / long prefill knobs"
  grep -rn "long_prefill_token_threshold\|max_num_partial_prefills\|max_num_scheduled_tokens\|token_budget =" \
       "$PKG/v1/core/sched" "$PKG/config/scheduler.py" --include=*.py | sed "s|$PKG/||" | head -40
  echo; echo "== B dynamic speculation length"
  grep -rn -i "dynamic\|adaptive\|num_speculative_tokens" "$PKG/config/speculative.py" "$PKG/v1/spec_decode" --include=*.py \
       | sed "s|$PKG/||" | head -40
  echo; echo "== E supported block sizes"
  grep -rn -i "block_size\b.*\(16\|32\|64\)\|supported_kernel_block_size\|get_supported_block" \
       "$PKG/v1/attention/backends/flashinfer.py" "$PKG/config/cache.py" | sed "s|$PKG/||" | head -20
  echo; echo "== scheduling policies"
  grep -rn "class SchedulingPolicy\|\"priority\"\|'priority'\|fcfs" "$PKG/config/scheduler.py" "$PKG/v1/core/sched" --include=*.py \
       | sed "s|$PKG/||" | head -20
} >> "$OUT/summary.txt" 2>&1
# 把 token_budget 相关的其他文件也复制过来
grep -rl "token_budget" "$PKG/v1" --include=*.py | while read -r f; do
  rel=${f#"$PKG/"}; mkdir -p "$OUT/src/$(dirname "$rel")"; cp "$f" "$OUT/src/$rel"
done
tar czf vllm_inspect.tar.gz "$OUT"
cat "$OUT/summary.txt" | head -60
echo "✅ $(pwd)/vllm_inspect.tar.gz"
