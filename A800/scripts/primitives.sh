#!/usr/bin/env bash
# ============================================================================
# U 系列（六项未探索原语）统一入口 —— 计划与过门判据见 docs/plan_u_primitives.md
#
#   bash scripts/primitives.sh premise      # U0：模型配置 + vLLM 源码事实（不占 GPU）
#   bash scripts/primitives.sh micro        # U1b bdi + U2a pax + U3b pagetax + U5a runahead + U6b launchfloor
#   bash scripts/primitives.sh bdi|pax|pagetax|runahead|launchfloor   # 单项 microbench
#   bash scripts/primitives.sh kvcomp       # U1a：真实文本 K/V 的 BDI 压缩率（HF 加载，需停服务）
#   bash scripts/primitives.sh pic          # U4b：位置无关块复用精度（HF 加载，需停服务）
#   bash scripts/primitives.sh u4serve      # U4a：起 B1 服务，<w> / <w>.hdr / <w>.hdrtail 固定倍率对照，再关服务
#   bash scripts/primitives.sh ncu pax|runahead|bdi   # Nsight Compute：DRAM 读量 / L2 命中率
#   bash scripts/primitives.sh all          # premise → micro → kvcomp → pic → u4serve → pack（约 2.5–3 h）
#   bash scripts/primitives.sh pack         # 打包 results/primitives + U4a 服务结果 → primitives_results.tar.gz
#   后台: nohup bash scripts/primitives.sh all > primitives.out 2>&1 &
#
# 环境变量: VENV MODEL_PATH（同 scripts/vllm.sh）、SHAREGPT（默认 data/ShareGPT_V3_unfiltered_cleaned_split.json）、
#           TEXT_FILES（长文档代替 ShareGPT）、U4_CONFIG（默认 B1）、U4_MULTS（默认见 u4_grid）、U4_DURATION（默认 180）
# ============================================================================
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
# shellcheck disable=SC1091
[ -f ./rig.env ] && source ./rig.env
VENV=${VENV:-/root/venvs/vllm}
PORT=${PORT:-8000}
OUT=results/primitives
mkdir -p "$OUT"

# 空的 __init__.py 常被上传工具跳过：缺了就补上
for d in kernels bench kvsim tests; do [ -d "$d" ] && [ ! -f "$d/__init__.py" ] && echo '"""package"""' > "$d/__init__.py"; done
for f in kernels/__init__.py kernels/bench_primitives.py kernels/kv_compress.py kernels/pic_reuse.py \
         kernels/bench_decode_attn.py kernels/capture_qk.py bench/load.py bench/serving.py scripts/vllm.sh; do
  [ -f "$f" ] || { echo "❌ 缺少 $f（上传不完整）"; exit 1; }
done

find_model() {
  for d in "$HOME/models/Qwen3-14B" /data/models/Qwen3-14B /models/Qwen3-14B /root/models/Qwen3-14B; do
    [ -f "$d/config.json" ] && { echo "$d"; return; }
  done
  find / -maxdepth 5 -type d -name "Qwen3-14B" 2>/dev/null | head -1
}
[ -x "$VENV/bin/python" ] || { echo "❌ $VENV 不存在，先 bash scripts/vllm.sh setup"; exit 1; }
# shellcheck disable=SC1091
source "$VENV/bin/activate"
MODEL_PATH=${MODEL_PATH:-$(find_model)}

server_running() { [ -f results/vllm/server.pid ] && kill -0 "$(cat results/vllm/server.pid)" 2>/dev/null; }
need_free_gpu() { server_running && { echo "❌ vLLM 服务还在占显存，先 bash scripts/vllm.sh stop"; exit 1; }; return 0; }
need_model() { [ -f "$MODEL_PATH/config.json" ] || { echo "❌ 找不到 Qwen3-14B，设置 MODEL_PATH"; exit 1; }; }
text_src() {
  if [ -n "$TEXT_FILES" ]; then echo "--text-file $TEXT_FILES"; return; fi
  local sg=${SHAREGPT:-data/ShareGPT_V3_unfiltered_cleaned_split.json}
  [ -s "$sg" ] || { echo "❌ 没有 $sg：先 bash scripts/vllm.sh data，或设 TEXT_FILES=长文档路径" >&2; exit 1; }
  echo "--sharegpt $sg"
}
banner() { echo; echo "==================== $* ===================="; date "+%F %T"; }

stage_premise() { banner "U0 premise"; python -m kernels.bench_primitives premise --model "$MODEL_PATH" --out "$OUT"; }
stage_one() {
  need_free_gpu; banner "microbench $1"
  python -c "import triton, flashinfer" || { echo "❌ venv 里缺 triton/flashinfer（vLLM 自带，检查 venv）"; exit 1; }
  python -m kernels.bench_primitives "$1" --out "$OUT"
}
stage_micro() { local m; for m in bdi pax pagetax runahead launchfloor; do stage_one "$m" || echo "⚠ $m 失败，继续下一项"; done; }
stage_kvcomp() {
  need_free_gpu; need_model; banner "U1a kvcomp"
  local src; src=$(text_src)
  # shellcheck disable=SC2086
  python -m kernels.kv_compress --model "$MODEL_PATH" $src --lengths ${KV_LENGTHS:-4096 8192} --samples "${SAMPLES:-2}" --out "$OUT"
}
stage_pic() {
  need_free_gpu; need_model; banner "U4b pic"
  local src; src=$(text_src)
  # shellcheck disable=SC2086
  python -m kernels.pic_reuse --model "$MODEL_PATH" $src --body ${PIC_BODY:-2048 4096} --pairs "${PIC_PAIRS:-3}" --out "$OUT"
}

# U4a 固定倍率：取各负载 B1 边界以下一档（全部应能 PASS，比较命中率与 TTFT）
u4_grid() {
  cat <<'EOF'
agent 0.4
multiturn 0.7
shared_prefix 0.17
EOF
}
stage_u4serve() {
  local cfg=${U4_CONFIG:-B1}
  banner "U4a serve $cfg"
  bash scripts/vllm.sh serve "$cfg"
  trap 'bash scripts/vllm.sh stop' EXIT
  local d; d="results/vllm/$cfg/u4_$(date +%m%d_%H%M%S)"
  local w m
  while read -r w m; do
    [ -n "$w" ] || continue
    # shellcheck disable=SC2086
    python -m bench.serving sweep --url "http://127.0.0.1:$PORT" --model qwen3-14b --out "$d" \
        --workloads "$w" "$w.hdr" "$w.hdrtail" --mults ${U4_MULTS:-$m} --duration "${U4_DURATION:-180}" --warmup 45
  done < <(u4_grid)
  bash scripts/vllm.sh stop; trap - EXIT
  python -m kernels.bench_primitives u4report "$d" --out "$OUT"
  echo "$d" > "$OUT/u4a_dir.txt"
}

stage_ncu() {
  local mode=${1:-pax}
  command -v ncu >/dev/null || { echo "❌ 没有 ncu（Nsight Compute），加进 PATH 后重试"; exit 1; }
  need_free_gpu
  local args kre
  case "$mode" in
    pax)      args="pax --shapes 64x8192 --channels 16 128 --iters 3"; kre='regex:gather' ;;
    bdi)      args="bdi --sizes-mb 1024 --iters 3"; kre='regex:dot_' ;;
    runahead) args="runahead --batch 4 32 --contexts 4096 --iters 3"; kre='regex:Decode|Prefill|Attention|touch_l2' ;;
    *) echo "ncu 模式: pax | bdi | runahead"; exit 1 ;;
  esac
  # shellcheck disable=SC2086
  ncu --target-processes all -k "$kre" --launch-skip 5 --launch-count 40 \
      --metrics gpu__time_duration.sum,dram__bytes_read.sum,lts__t_sector_hit_rate.pct,lts__t_sectors_srcunit_tex_op_read.sum \
      --csv python -m kernels.bench_primitives $args --out "$OUT/ncu_tmp" > "$OUT/ncu_$mode.csv"
  echo "✅ $OUT/ncu_$mode.csv"
}

stage_pack() {
  local extra=""
  [ -f "$OUT/u4a_dir.txt" ] && extra=$(cat "$OUT/u4a_dir.txt")
  {
    echo "# U-series results  $(date '+%F %T')  $(hostname)"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    python -c 'import torch,triton;print("torch",torch.__version__,"triton",triton.__version__)' 2>/dev/null || true
    python -c 'import flashinfer;print("flashinfer",flashinfer.__version__)' 2>/dev/null || true
    python -c 'import vllm;print("vllm",vllm.__version__)' 2>/dev/null || true
  } > "$OUT/env.txt"
  # shellcheck disable=SC2086
  tar czf primitives_results.tar.gz --exclude='ncu_tmp' "$OUT" $extra
  echo "✅ 已打包 $(pwd)/primitives_results.tar.gz"
}

case "${1:-}" in
  premise) stage_premise ;;
  micro)   stage_micro ;;
  bdi|pax|pagetax|runahead|launchfloor) stage_one "$1" ;;
  kvcomp)  stage_kvcomp ;;
  pic)     stage_pic ;;
  u4serve) stage_u4serve ;;
  ncu)     stage_ncu "${2:-pax}" ;;
  pack)    stage_pack ;;
  all)     stage_premise || echo "⚠ premise 失败"; stage_micro
           stage_kvcomp || echo "⚠ kvcomp 失败，继续"; stage_pic || echo "⚠ pic 失败，继续"
           stage_u4serve || echo "⚠ u4serve 失败"; stage_pack ;;
  *) echo "用法: bash scripts/primitives.sh premise|micro|bdi|pax|pagetax|runahead|launchfloor|kvcomp|pic|u4serve|ncu <mode>|pack|all"; exit 1 ;;
esac
