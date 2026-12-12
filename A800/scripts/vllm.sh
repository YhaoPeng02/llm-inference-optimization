#!/usr/bin/env bash
# ============================================================================
# vLLM + Qwen3-14B 在线服务基准（计划见 docs/plan_vllm.md）
#
#   bash scripts/vllm.sh setup               # V0：建独立 venv、装 vLLM、记录版本 → results/vllm/env.txt
#   bash scripts/vllm.sh data                # 下载 ShareGPT（真实文本负载）和 EAGLE-3 草稿模型（投机解码）
#     可选: HF_ENDPOINT（默认 https://hf-mirror.com）、EAGLE_REPO（默认 AngelSlim/Qwen3-14B_eagle3）
#   真实文本负载: WORKLOADS=sharegpt bash scripts/vllm.sh run B1_EAGLE3
#   bash scripts/vllm.sh smoke               # 启动 B0，发一条请求 + 一次短探测，再关掉
#   bash scripts/vllm.sh serve B0            # 后台启动配置 B0（configs/vllm/B0.args），等到 /health 就绪
#   bash scripts/vllm.sh bench B0            # 对已启动的服务做 λ* 搜索 → results/vllm/B0/summary.md
#   bash scripts/vllm.sh stop                # 关掉服务
#   bash scripts/vllm.sh run B0              # serve + bench + stop + 打包（V1 基线就是这条）
#   bash scripts/vllm.sh acc W8              # 精度检查：起服务跑 GSM8K（lm-eval，默认 500 题）→ results/vllm/W8/acc_*/
#   bash scripts/vllm.sh recheck B0 shared_prefix 0.172 0.19 0.2   # 在固定倍率上补测（不搜索）
#   bash scripts/vllm.sh profile B1 multiturn 0.97   # K0：nsys 抓稳态 → kernel 类别占比（第一块实验的门控，见 docs/plan_tier1_kv.md）
#   bash scripts/vllm.sh compare B0          # 固定倍率对照网格：5 个负载 × 各 3 个倍率（见 compare_grid），不搜索
#   SEEDS="0 1 2" bash scripts/vllm.sh compare B0   # 同一网格换 3 个 seed 重复，用来估噪声
#   bash scripts/vllm.sh accall              # 对 B0 W8 KV8 W8KV8 依次做精度检查（逐个重启服务）
#   bash scripts/vllm.sh compareall          # 对 B0 B0FI W8 KV8 依次跑 compare（同一网格，可直接横向比）
#   后台运行: nohup bash scripts/vllm.sh run B0 > vllm_B0.out 2>&1 &
#
# 环境变量:
#   MODEL_PATH   模型目录（默认自动在数据盘找 Qwen3-14B）
#   VENV         vLLM 虚拟环境（默认 /root/venvs/vllm；RTX4090 用 /root/venvs/vllm-4090）
#   rig.env      本实验台的默认值（A800，无显存约束）；ALLOW_CAP=1 才允许容量限制类参数
#   VLLM_VERSION 安装的版本（默认 rig.env 里的 0.34.0，与 RTX4090 一致；写进 env.txt）
#   PORT         服务端口（默认 8000）
#   WORKLOADS    只跑部分负载，如 "mixed agent"（默认全部 5 个）
#   BENCH_MODE   search（默认，λ* 搜索）或 sweep（固定倍率，配合 BENCH_ARGS="--mults ..."）
#   BENCH_ARGS   透传给 bench.serving，如 "--duration 120 --warmup 30 --ttft 1.5"
#   PIP_INDEX_URL 等 pip 环境变量照常生效（国内镜像）
# ============================================================================
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
# 实验台参数（RIG/VENV/PORT/VLLM_VERSION/ALLOW_CAP），环境变量可覆盖；RTX4090 目录有自己的一份
# shellcheck disable=SC1091
[ -f ./rig.env ] && source ./rig.env

STAGE=${1:-}
CONFIG=${2:-B0}
RIG=${RIG:-A800}
VENV=${VENV:-/root/venvs/vllm}
PORT=${PORT:-8000}
URL="http://127.0.0.1:$PORT"
SERVED=qwen3-14b
OUT=results/vllm
PIDFILE=$OUT/server.pid
mkdir -p "$OUT"

find_model() {
  for d in "$HOME/models/Qwen3-14B" /data/models/Qwen3-14B /models/Qwen3-14B /root/models/Qwen3-14B; do
    [ -f "$d/config.json" ] && { echo "$d"; return; }
  done
  find / -maxdepth 5 -type d -name "Qwen3-14B" 2>/dev/null | head -1
}
need_model() {
  MODEL_PATH=${MODEL_PATH:-$(find_model)}
  [ -f "$MODEL_PATH/config.json" ] || { echo "❌ 找不到 Qwen3-14B，请设置 MODEL_PATH=/路径/Qwen3-14B"; exit 1; }
}
need_venv() {
  [ -x "$VENV/bin/vllm" ] || { echo "❌ $VENV 里没有 vLLM，先运行: bash scripts/vllm.sh setup"; exit 1; }
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
}
config_args() {
  local f="configs/vllm/$1.args"
  [ -f "$f" ] || { echo "❌ 没有配置文件 $f" >&2; exit 1; }
  # 每行一个或多个参数，# 后为注释；${MODELS} 替换为模型所在目录；JSON 参数用单引号包住且不含空格
  sed -e 's/#.*//' -e "s|\${MODELS}|$(dirname "$MODEL_PATH")|g" "$f" | xargs
}

stage_data() {
  need_model; need_venv
  export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
  local eagle_repo=${EAGLE_REPO:-AngelSlim/Qwen3-14B_eagle3}
  local eagle_dir; eagle_dir="$(dirname "$MODEL_PATH")/Qwen3-14B_eagle3"
  mkdir -p data
  python - "$eagle_repo" "$eagle_dir" <<'PY'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
repo, eagle_dir = sys.argv[1:]
f = hf_hub_download('anon8231489123/ShareGPT_Vicuna_unfiltered', 'ShareGPT_V3_unfiltered_cleaned_split.json',
                    repo_type='dataset', local_dir='data')
print('ShareGPT ->', f)
try:
    print('EAGLE-3 ->', snapshot_download(repo, local_dir=eagle_dir))
except Exception as e:
    print(f'!! EAGLE-3 download failed ({repo}): {e}\n   set EAGLE_REPO to another Qwen3-14B EAGLE-3 repo and rerun')
PY
  python -m bench.chatload data/ShareGPT_V3_unfiltered_cleaned_split.json --mult 1
  ls -la "$eagle_dir" 2>/dev/null || true
}

stage_setup() {
  if [ ! -x "$VENV/bin/python" ]; then
    if command -v uv >/dev/null; then uv venv --python 3.12 "$VENV"; else python3 -m venv "$VENV"; fi
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  local pkg="vllm${VLLM_VERSION:+==$VLLM_VERSION}"
  if command -v uv >/dev/null; then uv pip install -U "$pkg" httpx; else pip install -U pip && pip install -U "$pkg" httpx; fi
  {
    echo "# $(date '+%F %T')  $(hostname)  rig=$RIG"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    nvidia-smi | grep -o 'CUDA Version: [0-9.]*' || true
    python - <<'EOF'
import platform, torch, vllm
print('python', platform.python_version())
print('vllm', vllm.__version__)
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())
for m in ('flash_attn', 'flashinfer', 'xformers', 'transformers'):
    try:
        mod = __import__(m); print(m, getattr(mod, '__version__', '?'))
    except Exception as e:
        print(m, 'not installed')
EOF
  } | tee "$OUT/env.txt"
  python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "❌ venv 里的 torch 看不到 GPU（驱动与 vLLM 自带的 CUDA 版本不兼容？）"; exit 1; }
  echo "✅ vLLM 环境就绪: $VENV"
}

stage_serve() {
  need_model; need_venv
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "❌ 已有服务在运行 (pid $(cat "$PIDFILE"))，先 bash scripts/vllm.sh stop"; exit 1
  fi
  local args; args=$(config_args "$CONFIG")
  # 本目录是无显存约束的实验台：容量限制类参数属于 ../RTX4090
  if [ "${ALLOW_CAP:-0}" != 1 ] && echo "$args" | grep -qE -- '--gpu-memory-utilization|--kv-cache-memory-bytes|--kv-offloading'; then
    echo "❌ [$RIG] 配置 $CONFIG 含显存/卸载约束参数；A800 实验台不加约束（确需对照请 ALLOW_CAP=1）"; exit 1
  fi
  local gpu; gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)
  case "$gpu" in *A800*|*A100*|*H800*|*H100*) ;; *) echo "⚠ 当前 GPU 是 $gpu，不是 $RIG；结果会被标成 $RIG，确认没有拿错目录" ;; esac
  mkdir -p "$OUT/$CONFIG"
  local log="$OUT/$CONFIG/server_$(date +%m%d_%H%M%S).log"
  echo "▶ [$RIG] vllm serve [$CONFIG] $args  (日志 $log)"
  echo "$args" > "$OUT/$CONFIG/args.txt"
  printf 'rig=%s\ngpu=%s\nconfig=%s\nkv_tokens_target=none\nvllm=%s\n' "$RIG" "$gpu" "$CONFIG" \
      "$(python -c 'import vllm;print(vllm.__version__)' 2>/dev/null)" > "$OUT/$CONFIG/rig.txt"
  # VLLM_SERVER_DEV_MODE=1 打开 /reset_prefix_cache，每次探测前清空前缀缓存
  # 项目根目录加入 PYTHONPATH：--scheduler-cls vllm_patches.* 插件要能被 EngineCore 子进程导入
  PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}" VLLM_SERVER_DEV_MODE=1 nohup $LAUNCH_PREFIX vllm serve "$MODEL_PATH" --served-model-name "$SERVED" \
      --port "$PORT" --seed 0 $args > "$log" 2>&1 &
  echo $! > "$PIDFILE"
  for _ in $(seq 1 180); do
    if curl -sf "$URL/health" >/dev/null; then
      echo "✅ 服务就绪 $URL"
      # 记录实际 KV 容量（无约束时 ~312k–370k token）
      local kv; kv=$(grep -o "GPU KV cache size: [0-9,]* tokens" "$log" | tail -1 | grep -o '[0-9,]*' | tr -d ',' | head -1)
      echo "kv_tokens_actual=${kv:-unknown}" | tee -a "$OUT/$CONFIG/rig.txt"
      return
    fi
    kill -0 "$(cat "$PIDFILE")" 2>/dev/null || { echo "❌ 服务启动失败，日志末尾:"; tail -40 "$log"; exit 1; }
    sleep 5
  done
  echo "❌ 15 分钟内未就绪"; tail -40 "$log"; exit 1
}

stage_stop() {
  [ -f "$PIDFILE" ] || { echo "没有记录的服务"; return; }
  local pid; pid=$(cat "$PIDFILE")
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid"
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
  fi
  rm -f "$PIDFILE"; echo "✅ 服务已停止"
}

stage_bench() {
  need_venv
  local stamp; stamp=$(date +%m%d_%H%M%S)
  # shellcheck disable=SC2086
  python -m bench.serving "${BENCH_MODE:-search}" --url "$URL" --model "$SERVED" --out "$OUT/$CONFIG/bench_$stamp" \
      ${WORKLOADS:+--workloads $WORKLOADS} $BENCH_ARGS
}

stage_acc() {
  stage_serve
  trap stage_stop EXIT
  python -c "import lm_eval" 2>/dev/null || pip install -q "lm-eval[api]"
  local d="$OUT/$CONFIG/acc_$(date +%m%d_%H%M%S)"
  # 5-shot GSM8K，贪心；/v1/completions 上用 base 格式（与思考模式无关），只用于配置间相对比较
  lm_eval --model local-completions     --model_args "model=$SERVED,base_url=$URL/v1/completions,tokenizer=$MODEL_PATH,num_concurrent=32,max_retries=3,tokenized_requests=False"     --tasks gsm8k --num_fewshot 5 --limit "${ACC_LIMIT:-500}" --gen_kwargs temperature=0     --output_path "$d" --log_samples 2>&1 | tee "$d.log"
  tar czf "vllm_${CONFIG}_acc.tar.gz" "$d" "$d.log"
  echo "✅ 精度结果已打包: $(pwd)/vllm_${CONFIG}_acc.tar.gz"
}

stage_recheck() {
  local w=$1; shift
  stage_serve
  trap stage_stop EXIT
  local d="$OUT/$CONFIG/recheck_$(date +%m%d_%H%M%S)"
  # shellcheck disable=SC2086
  python -m bench.serving sweep --url "$URL" --model "$SERVED" --out "$d" --workloads "$w" --mults "$@" $BENCH_ARGS
  local tgz="vllm_${CONFIG}_recheck_${w}_$(basename "$d").tar.gz"; tar czf "$tgz" "$d"
  echo "✅ 已打包: $(pwd)/$tgz"
}

# 固定倍率网格：取自已有配置共同测过的倍率，方便 B0/B0FI/W8/KV8 逐点对比 TPOT/TTFT 分位
compare_grid() {
  cat <<'EOF'
multiturn 0.7071 0.7941 0.9726
shared_prefix 0.1719 0.1903 0.2002
parallel_sampling 0.8409 0.9306 0.979
agent 0.4267 0.4489 0.5783
mixed 0.1181 0.1242 0.1446
EOF
}

stage_compare() {
  stage_serve
  trap stage_stop EXIT
  local d="$OUT/$CONFIG/compare_$(date +%m%d_%H%M%S)"
  local seed w mults
  for seed in ${SEEDS:-0}; do
    while read -r w mults; do
      [ -n "$w" ] || continue
      # shellcheck disable=SC2086
      python -m bench.serving sweep --url "$URL" --model "$SERVED" --out "$d/seed$seed/$w" \
          --workloads "$w" --mults $mults --seed "$seed" $BENCH_ARGS
    done < <(compare_grid)
  done
  tar czf "vllm_${CONFIG}_compare.tar.gz" "$d"
  echo "✅ 已打包: $(pwd)/vllm_${CONFIG}_compare.tar.gz"
}

# 每个配置单独起一个子进程（stage_* 用 EXIT trap 关服务，不能在同一进程里连续调用）
stage_each() {
  local stage=$1; shift
  local c
  for c in "$@"; do bash "$(pwd)/scripts/vllm.sh" "$stage" "$c"; done
}

# K0（docs/plan_tier1_kv.md）：在固定倍率负载的稳态里用 nsys 抓一段，按 kernel 类别汇总
#   bash scripts/vllm.sh profile B1 multiturn 0.97
#   PROFILE_WARMUP（默认 60 s，负载开始后多久开始抓）PROFILE_WINDOW（默认 20 s）PROFILE_NSYS_ARGS（覆盖 nsys launch 参数）
stage_profile() {
  local w=${1:?用法: profile CONFIG WORKLOAD MULT} m=${2:?缺少倍率}
  command -v nsys >/dev/null || { echo "❌ 没有 nsys（Nsight Systems）。CUDA devel 镜像一般在 /usr/local/cuda/bin 或 /opt/nvidia/nsight-systems/*/bin；加进 PATH 后重试"; exit 1; }
  local warm=${PROFILE_WARMUP:-60} win=${PROFILE_WINDOW:-20} sess="vllmprof_$$"
  local d; d="$(pwd)/$OUT/$CONFIG/profile_$(date +%m%d_%H%M%S)_${w}_m${m}"
  mkdir -p "$d"
  # --cuda-graph-trace=node：vLLM 用 CUDA Graph，不展开就只能看到 graph launch，看不到里面的 kernel
  LAUNCH_PREFIX="nsys launch --session-new=$sess ${PROFILE_NSYS_ARGS:---trace=cuda,nvtx,osrt --cuda-graph-trace=node --trace-fork-before-exec=true}"
  stage_serve
  trap "nsys shutdown --session=$sess --kill sigterm >/dev/null 2>&1 || true; stage_stop" EXIT
  python -m bench.serving sweep --url "$URL" --model "$SERVED" --out "$d/load" --workloads "$w" --mults "$m"       --duration $((warm + win + 30)) --warmup 10 --drain 60 > "$d/load.log" 2>&1 &
  local lp=$!
  echo "▶ 负载已启动（$w × $m），${warm}s 后抓 ${win}s"
  sleep "$warm"
  nsys start --session="$sess" -o "$d/trace"
  sleep "$win"
  nsys stop --session="$sess"
  wait "$lp" || echo "⚠ 负载进程退出码非 0，见 $d/load.log"
  nsys stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv -o "$d/stats" "$d/trace.nsys-rep" > "$d/stats.log" 2>&1 || true
  python -m kernels.nsys_summary "$d/stats" --window-s "$win" --out "$d/kernel_summary.md"
  tar czf "vllm_${CONFIG}_profile_${w}.tar.gz" --exclude='*.sqlite' -C "$(dirname "$d")" "$(basename "$d")"
  echo "✅ $d/kernel_summary.md（已打包 vllm_${CONFIG}_profile_${w}.tar.gz）"
}

stage_smoke() {
  stage_serve
  trap stage_stop EXIT
  curl -sf "$URL/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"The capital of France is\",\"max_tokens\":16,\"temperature\":0}"
  echo
  python -m bench.serving sweep --url "$URL" --model "$SERVED" --out "$OUT/$CONFIG/smoke_$(date +%m%d_%H%M%S)" \
      --workloads shared_prefix --mults 0.25 --duration 30 --warmup 5 --drain 60
}

case "$STAGE" in
  setup) stage_setup ;;
  data)  stage_data ;;
  serve) stage_serve ;;
  stop)  stage_stop ;;
  bench) stage_bench ;;
  smoke) stage_smoke ;;
  acc)   stage_acc ;;
  recheck) shift 2; stage_recheck "$@" ;;
  profile) shift 2; stage_profile "$@" ;;
  compare) stage_compare ;;
  accall)  stage_each acc B0 W8 KV8 W8KV8 ;;
  compareall) stage_each compare B0 B0FI W8 KV8 ;;
  run)   stage_serve; trap stage_stop EXIT; stage_bench
         tar czf "vllm_$CONFIG.tar.gz" "$OUT/$CONFIG" "$OUT/env.txt" 2>/dev/null || tar czf "vllm_$CONFIG.tar.gz" "$OUT/$CONFIG"
         echo "✅ 结果已打包: $(pwd)/vllm_$CONFIG.tar.gz" ;;
  *) echo "用法: bash scripts/vllm.sh setup|smoke|serve CONFIG|bench CONFIG|stop|run CONFIG|acc CONFIG|recheck CONFIG WORKLOAD MULT...|profile CONFIG WORKLOAD MULT|compare CONFIG|accall|compareall"; exit 1 ;;
esac
