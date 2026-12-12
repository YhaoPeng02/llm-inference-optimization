#!/usr/bin/env bash
# ============================================================================
# 第一块（非显存受限型 KV 管理）的离线分析与 kernel microbench 入口 —— 计划见 docs/plan_tier1_kv.md
# 不起 vLLM 服务；capture 需要整张卡（先 bash scripts/vllm.sh stop）。
#
#   bash scripts/kernels.sh capture      # K2a/K5a：HF 前向在真实长文本上抓 post-RoPE Q/K（4k–32k）→ results/kernels/qk/
#   bash scripts/kernels.sh analyze      # K2a 稀疏块召回 vs 预算 + K5a 回退率 → results/kernels/analysis/analysis.md
#   bash scripts/kernels.sh roofline     # decode attention 有效带宽（BS × 上下文）
#   bash scripts/kernels.sh cascade      # K3a：FlashInfer cascade vs 普通 decode（parallel_sampling 与 agent 两种形状）
#   bash scripts/kernels.sh l2           # K4a：batch 顺序（分组/交错）与块 ID（连续/随机）
#   bash scripts/kernels.sh ncu l2       # 用 ncu 读 L2 命中率 / DRAM 读量（cascade、roofline 同理）
#   bash scripts/kernels.sh all          # roofline + cascade + l2 + capture + analyze，并打包
#
# 环境变量: VENV MODEL_PATH（同 scripts/vllm.sh）、SHAREGPT（默认 data/ShareGPT_V3_unfiltered_cleaned_split.json，
#           没有就先 bash scripts/vllm.sh data）、TEXT_FILES（用长文档代替 ShareGPT）、LENGTHS、SAMPLES
# ============================================================================
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
# shellcheck disable=SC1091
[ -f ./rig.env ] && source ./rig.env
VENV=${VENV:-/root/venvs/vllm}
OUT=results/kernels
mkdir -p "$OUT"

find_model() {
  for d in "$HOME/models/Qwen3-14B" /data/models/Qwen3-14B /models/Qwen3-14B /root/models/Qwen3-14B; do
    [ -f "$d/config.json" ] && { echo "$d"; return; }
  done
  find / -maxdepth 5 -type d -name "Qwen3-14B" 2>/dev/null | head -1
}
[ -x "$VENV/bin/python" ] || { echo "❌ $VENV 不存在，先 bash scripts/vllm.sh setup"; exit 1; }
# shellcheck disable=SC1091
source "$VENV/bin/activate"

server_running() { [ -f results/vllm/server.pid ] && kill -0 "$(cat results/vllm/server.pid)" 2>/dev/null; }

stage_capture() {
  server_running && { echo "❌ vLLM 服务还在占显存，先 bash scripts/vllm.sh stop"; exit 1; }
  MODEL_PATH=${MODEL_PATH:-$(find_model)}
  [ -f "$MODEL_PATH/config.json" ] || { echo "❌ 找不到 Qwen3-14B，设置 MODEL_PATH"; exit 1; }
  local src
  if [ -n "$TEXT_FILES" ]; then
    # shellcheck disable=SC2086
    src="--text-file $TEXT_FILES"
  else
    local sg=${SHAREGPT:-data/ShareGPT_V3_unfiltered_cleaned_split.json}
    [ -s "$sg" ] || { echo "❌ 没有 $sg：先 bash scripts/vllm.sh data，或设 TEXT_FILES=长文档路径"; exit 1; }
    src="--sharegpt $sg"
  fi
  # shellcheck disable=SC2086
  python -m kernels.capture_qk --model "$MODEL_PATH" $src --lengths ${LENGTHS:-4096 8192 16384 32768} \
      --samples "${SAMPLES:-2}" --out "$OUT/qk"
}

stage_analyze() {
  ls "$OUT"/qk/*.pt >/dev/null 2>&1 || { echo "❌ $OUT/qk 里没有抓取结果，先 bash scripts/kernels.sh capture"; exit 1; }
  python -m kernels.analyze_qk "$OUT"/qk/*.pt --out "$OUT/analysis"
}

stage_roofline() { python -m kernels.bench_decode_attn roofline --out "$OUT"; }

stage_cascade() {
  # parallel_sampling 形状：8 组 × n=8，前缀 2k；agent 形状：共享系统提示 8k，16 条请求各自 1k 私有上下文
  python -m kernels.bench_decode_attn cascade --groups 8 --n 8 --prefix 2048 --suffix 512 --out "$OUT"
  python -m kernels.bench_decode_attn cascade --groups 1 --n 16 --prefix 8192 --suffix 1024 --out "$OUT"
  python -m kernels.bench_decode_attn cascade --groups 4 --n 8 --prefix 4096 --suffix 256 --out "$OUT"
}

stage_l2() { python -m kernels.bench_decode_attn l2 --groups 8 --n 8 --prefix 2048 --suffix 256 --out "$OUT"; }

stage_ncu() {
  local mode=${1:-l2}
  command -v ncu >/dev/null || { echo "❌ 没有 ncu（Nsight Compute），加进 PATH 后重试"; exit 1; }
  local args
  case "$mode" in
    l2) args="l2 --groups 8 --n 8 --prefix 2048 --suffix 256" ;;
    cascade) args="cascade --groups 8 --n 8 --prefix 2048 --suffix 512" ;;
    roofline) args="roofline --batch 16 64 --contexts 8192" ;;
    *) echo "ncu 模式: l2 | cascade | roofline"; exit 1 ;;
  esac
  # 只抓注意力 kernel；每个 kernel 采前几次即可。容器里报 ERR_NVGPUCTRPERM 说明没有性能计数器权限（需宿主开放）
  # shellcheck disable=SC2086
  ncu --target-processes all -k 'regex:Decode|Prefill|Attention|MergeState|merge_state' --launch-skip 10 --launch-count 40 \
      --metrics gpu__time_duration.sum,dram__bytes_read.sum,lts__t_sector_hit_rate.pct,lts__t_sectors_srcunit_tex_op_read.sum \
      --csv python -m kernels.bench_decode_attn $args --out "$OUT/ncu_tmp" > "$OUT/ncu_$mode.csv"
  echo "✅ $OUT/ncu_$mode.csv"
}

case "${1:-}" in
  capture)  stage_capture ;;
  analyze)  stage_analyze ;;
  roofline) stage_roofline ;;
  cascade)  stage_cascade ;;
  l2)       stage_l2 ;;
  ncu)      stage_ncu "${2:-l2}" ;;
  all)      stage_roofline; stage_cascade; stage_l2; stage_capture; stage_analyze
            tar czf kernels_results.tar.gz --exclude='qk' "$OUT"; echo "✅ 已打包 kernels_results.tar.gz（不含 qk/*.pt 原始张量）" ;;
  *) echo "用法: bash scripts/kernels.sh capture|analyze|roofline|cascade|l2|ncu [l2|cascade|roofline]|all"; exit 1 ;;
esac
