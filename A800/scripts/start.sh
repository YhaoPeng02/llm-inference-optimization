#!/usr/bin/env bash
# ============================================================================
# 启动实验（A800 + 数据盘上的 Qwen3-14B）
#
# 用法:
#   bash scripts/start.sh                 # 全部阶段
#   bash scripts/start.sh bench           # 只跑某一阶段: test | bench | real | sim | sim2 | pack
#   bash scripts/start.sh sim2            # 第二轮实验 F0–F7（需要第一轮的 results/pcie.json、compute.json）
#   ONLY="F0 F5" bash scripts/start.sh sim2   # 第二轮只跑部分实验（F2/F3/F5/F6 需要先有 F0）
#   bash scripts/start.sh sim3            # 第三轮 A×B 实验（A2s/A4s 用第二轮的 results/sim_v2/capacity.json）
#   ONLY="B1 A2" bash scripts/start.sh sim3
#   MODEL_PATH=/xx/Qwen3-14B bash scripts/start.sh
#   后台运行(断开 SSH 也不停):
#     nohup bash scripts/start.sh > start.out 2>&1 &   然后  tail -f start.out
#
# 可用环境变量: MODEL_PATH  HW(默认 a800)  JOBS(默认 CPU 核数)  SEEDS(默认 "0 1 2")
# ============================================================================
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

STAGE=${1:-all}
HW=${HW:-a800}
# 容器里 nproc 可能显示宿主机核数(如 256)，按 cgroup 配额取实际可用核数
detect_jobs() {
  local n=$(nproc)
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r q p < /sys/fs/cgroup/cpu.max
    [ "$q" != "max" ] && n=$(( q / p ))
  elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    local q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    [ "$q" -gt 0 ] && n=$(( q / p ))
  fi
  [ "$n" -lt 1 ] && n=1
  [ "$n" -gt 32 ] && n=32
  echo "$n"
}
JOBS=${JOBS:-$(detect_jobs)}
SEEDS=${SEEDS:-"0 1 2"}

# ---------------------------------------------------------------- 检查上传是否完整
for f in kvsim/__init__.py kvsim/sim.py tests/__init__.py tests/test_sim.py bench/__init__.py          bench/common.py bench/bench_pcie.py bench/bench_compute.py bench/bench_real.py          experiments/__init__.py experiments/run_experiments.py experiments/run_v2.py experiments/run_v3.py; do
  [ -f "$f" ] || { echo "❌ 缺少文件 $f（上传不完整？请重新上传整个项目目录）"; exit 1; }
done

# ---------------------------------------------------------------- 定位模型
find_model() {
  for d in "$HOME/models/Qwen3-14B" /data/models/Qwen3-14B /models/Qwen3-14B /root/models/Qwen3-14B; do
    [ -f "$d/config.json" ] && { echo "$d"; return; }
  done
  find / -maxdepth 5 -type d -name "Qwen3-14B" 2>/dev/null | head -1
}
MODEL_PATH=${MODEL_PATH:-$(find_model)}
if [ ! -f "$MODEL_PATH/config.json" ]; then
  echo "❌ 找不到 Qwen3-14B（需要含 config.json 的目录）。请指定: MODEL_PATH=/路径/Qwen3-14B bash scripts/start.sh"
  exit 1
fi

mkdir -p results
LOG=results/start_$(date +%m%d_%H%M).log
exec > >(tee -a "$LOG") 2>&1

banner() { echo; echo "==================== $* ===================="; date "+%F %T"; }

env_check() {
  banner "环境"
  echo "模型: $MODEL_PATH"
  du -sh "$MODEL_PATH" 2>/dev/null || true
  nvidia-smi --query-gpu=name,memory.total,memory.used,pcie.link.gen.max,pcie.link.width.max --format=csv
  python - <<'EOF'
import torch, os
print("torch", torch.__version__, "cuda", torch.version.cuda, "GPU", torch.cuda.get_device_name(0))
try:
    import transformers; print("transformers", transformers.__version__)
except ImportError:
    print("transformers 未安装（real 阶段会跳过；安装: pip install -U 'transformers>=4.51' accelerate）")
EOF
  echo "CPU: nproc=$(nproc), 实际使用并行度 JOBS=$JOBS"; free -g | head -2
  python -c "from kvsim.config import get_model; m=get_model('$MODEL_PATH'); print('模型结构:', m, '\nKV/token = %.0f KB, 权重 = %.1f GB' % (m.kv_bytes_per_token/1024, m.weight_bytes/1e9))"
}

stage_test()  { banner "[1/4] 不变量测试";  python -m tests.test_sim "$JOBS"; }
stage_bench() {
  banner "[2/4] 硬件实测：PCIe";            python -m bench.bench_pcie    --model "$MODEL_PATH"
  banner "[2/4] 硬件实测：算力/带宽/重算vs搬回"; python -m bench.bench_compute --model "$MODEL_PATH"
}
stage_real()  { banner "[3/4] 真实模型校验代价模型"; python -m bench.bench_real --model "$MODEL_PATH" --hw "$HW"; }
stage_sim()   {
  banner "[4/4] 模拟实验 E1–E6（实测校准）"
  python -m experiments.run_experiments --calib results --hw "$HW" --model "$MODEL_PATH" \
         --jobs "$JOBS" --seeds $SEEDS
}
calib_files() {
  for n in pcie.json compute.json; do
    if [ ! -f "results/$n" ] && [ -f "measurements/sim_round1/results/$n" ]; then
      cp "measurements/sim_round1/results/$n" "results/$n"
      echo "results/$n 不存在，已从 measurements/sim_round1/results/ 复制（第一轮实测）"
    fi
    [ -f "results/$n" ] || { echo "❌ 缺少 results/$n：先运行 bash scripts/start.sh bench（约 5 分钟）"; exit 1; }
  done
}
stage_sim2()  {
  banner "第二轮模拟实验 F0–F7（实测校准；设计见 docs/experiment_plan_v2.md）"
  calib_files
  python -m experiments.run_v2 --calib results --hw "$HW" --model "$MODEL_PATH"          --jobs "$JOBS" --seeds $SEEDS ${ONLY:+--only $ONLY}
}
stage_sim3()  {
  banner "第三轮模拟实验：A 指令调度 × B KV 管理（设计见 docs/roadmap_v3.md）"
  calib_files
  if [ ! -f results/sim_v2/capacity.json ] && [ -f measurements/sim_round2/results/sim_v2/capacity.json ]; then
    mkdir -p results/sim_v2 && cp measurements/sim_round2/results/sim_v2/capacity.json results/sim_v2/
    echo "results/sim_v2/capacity.json 不存在，已从 measurements/sim_round2/ 复制（第二轮容量）"
  fi
  python -m experiments.run_v3 --calib results --hw "$HW" --model "$MODEL_PATH"          --jobs "$JOBS" --seeds $SEEDS ${ONLY:+--only $ONLY}
}
stage_pack()  { tar czf results.tar.gz results; echo "✅ 结果已打包: $(pwd)/results.tar.gz"; }

env_check
case "$STAGE" in
  all)   stage_test; stage_bench; stage_real; stage_sim; stage_pack ;;
  test)  stage_test ;;
  bench) stage_bench ;;
  real)  stage_real ;;
  sim)   stage_sim; stage_pack ;;
  sim2)  stage_test; stage_sim2; stage_pack ;;
  sim3)  stage_test; stage_sim3; stage_pack ;;
  engine-test)
    # 已归档的自研引擎（archive/engine_v5），在其目录内运行
    ROOT=$(pwd)
    ( cd archive/engine_v5       && python -m unittest tests.test_engine_pages tests.test_engine_batching tests.test_engine_server tests.test_engine_model       && python -m experiments.run_v5 --only R0 --model "$MODEL_PATH" --prompts "${PROMPTS:-$ROOT/bench/r0_prompts.json}" --output "$ROOT/results/v5/r0_$(date +%Y%m%d_%H%M%S).json" ) ;;
  pack)  stage_pack ;;
  *) echo "未知阶段 $STAGE（可选 all|test|bench|real|sim|sim2|sim3|pack）"; exit 1 ;;
esac
echo; echo "日志: $LOG"
