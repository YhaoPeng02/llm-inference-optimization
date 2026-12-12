#!/usr/bin/env bash
# V4：待跑的 queue_v3e（DYN1 + seed 1 复测 + 队头阻塞诊断）+ 文档 cpu-to-gpu-inference-optimization.md 的四个方向
#   nohup bash scripts/queue_v4.sh > queue_v4.out 2>&1 &
#   → vllm_v3_batch5.tar.gz、vllm_v3_batch3.tar.gz（v3e 部分）+ vllm_v4_batch1.tar.gz（新实验）
#   约 8–9 小时（v3e 约 3 小时 + 新实验 45 个点约 5–6 小时）。SKIP_V3E=1 只跑新实验。
#
# 文档方向 → vLLM 0.34 上可测的形式（单卡 A800，无 TP/EP，KV 从不紧张）：
#   §2.1 LPT / 均匀微任务  → B1_LP512、B1_LP256A（单请求每步 prefill 上限）；B1_SJF、B1_LPT（准入顺序插件）
#   §2.2 缓存亲和 / 分组    → B1_CAA（vLLM 内置缓存感知准入）。冷热分层 KV 不测：KV 不紧张，无可淘汰/压缩的压力
#   §2.3 io_uring 式重叠    → B1_SYNC（关异步调度的消融）。单卡无通信可重叠
#   §2.4 树形并行验证       → B1_SUFFIX（后缀树投机）；EAGLE 草稿树在 0.34 不可用
set -o pipefail
cd "$(dirname "$0")/.."
MARK=$(mktemp); touch "$MARK"

# ---------- 0. 待跑：queue_v3e ----------
if [ "${SKIP_V3E:-0}" != 1 ]; then
  bash scripts/queue_v3e.sh || echo "!! queue_v3e 失败（继续跑 V4）"
fi
touch "$MARK"     # 只打包这之后的 B1 复测

# ---------- 1. 参数检查：vLLM 不认识的参数直接跳过该配置（省掉起服务失败的时间） ----------
# shellcheck disable=SC1091
source "${VENV:-/root/venvs/vllm}/bin/activate"
HELP=$(vllm serve --help=all 2>/dev/null || true)
grep -q -- "--max-num-batched-tokens" <<<"$HELP" || { echo "!! 拿不到 vllm serve --help=all，跳过参数检查"; HELP=""; }
declare -A BAD
for c in B1_LP512 B1_LP256A B1_CAA B1_SJF B1_LPT B1_ORDEROFF B1_SYNC B1_SUFFIX; do
  [ -n "$HELP" ] || break
  for f in $(sed -e 's/#.*//' "configs/vllm/$c.args" | grep -o -- '--[a-z0-9-]*'); do
    grep -q -- "$f\b" <<<"$HELP" || { echo "!! $c: vLLM 不认识 $f，跳过"; BAD[$c]=1; }
  done
done

rc() {   # rc CONFIG WORKLOAD MULT...（环境变量照常传给 vllm serve）
  [ -z "${BAD[$1]:-}" ] || return 0
  bash scripts/vllm.sh recheck "$@" || echo "!! $1 $2 失败"
}
plugin_ok() {   # 插件配置：确认日志里策略正确，否则后续点不跑
  local log; log=$(ls -t "results/vllm/$1/server_"*.log 2>/dev/null | head -1)
  if grep -q "OrderScheduler (AsyncScheduler): policy $2" "$log" 2>/dev/null; then
    grep -h "OrderScheduler:" "$log" | sed 's/.*OrderScheduler: //' | tail -3; return 0
  fi
  echo "!! $1：日志里没有 'OrderScheduler (AsyncScheduler): policy $2'，插件没加载，跳过其余点"; BAD[$1]=1; return 1
}

# ---------- 2. 同日 B1 锚点（隔天 P99 有漂移，见 V3 第一批） ----------
rc B1 shared_prefix 0.2 0.211
rc B1 multiturn 0.879
rc B1 mixed 0.118 0.145

# ---------- 3. §2.1 单请求 prefill 上限（均匀微任务） ----------
for c in B1_LP512 B1_LP256A; do
  rc $c shared_prefix 0.2 0.211 0.23
  rc $c multiturn 0.835 0.879
  rc $c mixed 0.118 0.145
  rc $c parallel_sampling 1.261
done

# ---------- 4. §2.2 缓存感知准入 ----------
rc B1_CAA shared_prefix 0.2 0.211 0.23
rc B1_CAA multiturn 0.879
rc B1_CAA mixed 0.131
rc B1_CAA parallel_sampling 0.841 1.261

# ---------- 5. §2.1 准入顺序：SJF（在线正确方向）、LPT（文档原样，反向对照）、fcfs（插件开销） ----------
VLLM_ORDER=fcfs rc B1_ORDEROFF shared_prefix 0.2
plugin_ok B1_ORDEROFF fcfs || true
VLLM_ORDER=sjf rc B1_SJF shared_prefix 0.2 0.211 0.23
plugin_ok B1_SJF sjf && {
  VLLM_ORDER=sjf rc B1_SJF multiturn 0.879 0.92
  VLLM_ORDER=sjf rc B1_SJF mixed 0.118 0.145
}
VLLM_ORDER=lpt rc B1_LPT shared_prefix 0.2 0.211
plugin_ok B1_LPT lpt && VLLM_ORDER=lpt rc B1_LPT mixed 0.131

# ---------- 6. §2.3 异步调度消融 ----------
rc B1_SYNC multiturn 0.879
rc B1_SYNC sharegpt 0.25 1

# ---------- 7. §2.4 后缀树投机（聊天负载，摘要里有 spec accept len） ----------
if [ -z "${BAD[B1_SUFFIX]:-}" ]; then
  WORKLOADS=sharegpt BENCH_MODE=sweep BENCH_ARGS="--mults 0.25 0.5 1" bash scripts/vllm.sh run B1_SUFFIX \
    || { echo "!! B1_SUFFIX 失败，服务日志里的错误："; grep -h -m5 -iE "error|invalid|must|assert" $(ls -t results/vllm/B1_SUFFIX/server_*.log | head -1) | cut -c1-300; }
fi

# ---------- 打包 ----------
tar czf vllm_v4_batch1.tar.gz \
  $(ls -d results/vllm/B1_{LP512,LP256A,CAA,SJF,LPT,ORDEROFF,SYNC,SUFFIX} 2>/dev/null) \
  $(find results/vllm/B1 -maxdepth 1 \( -name 'recheck_*' -o -name 'server_*.log' \) -newer "$MARK" 2>/dev/null)
rm -f "$MARK"
echo "✅ $(pwd)/vllm_v4_batch1.tar.gz"
