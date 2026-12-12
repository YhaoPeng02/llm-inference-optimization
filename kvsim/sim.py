"""离散事件模拟主循环与指标汇总。"""
import heapq
import math
import time
from collections import defaultdict

from .costmodel import CostModel
from .kvcache import KVManager
from .scheduler import Scheduler


def _pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


class Simulator:
    def __init__(self, cfg, workload):
        self.cfg = cfg
        self.wl = workload
        self.st = defaultdict(float)
        self.cost = CostModel(cfg.model, cfg.hw, cfg.kv.block_size,
                              overlap=cfg.sched.overlap, kv_layout=cfg.kv.kv_layout)
        self.kv = KVManager(cfg.kv, self.cost, self.st)
        self.sched = Scheduler(cfg, self.kv, self.cost, self.st, self._on_finish)
        self.dag_lat = []
        self.arrivals = []
        self.notices = []      # 提前通知：(到达时间 - lead, rid, req)
        self.lead = cfg.kv.prefetch_lead
        self.done = []
        self.gangs = []
        for r in workload.initial():
            self._push_arrival(r)

    def _push_arrival(self, r):
        heapq.heappush(self.arrivals, (r.arrival, r.rid, r))
        if self.lead > 0:
            heapq.heappush(self.notices, (r.arrival - self.lead, r.rid, r))

    def _on_finish(self, req, t):
        self.done.append(req)
        sess = req.session
        if sess is not None and sess.get("join") is req:
            self.dag_lat.append(t - sess["root"])
        self._continue(req, t)

    def _continue(self, req, t):
        g = req.gang
        if g is not None:
            g.n_done += 1
            if g.n_done == len(g.members):
                g.finish_time = t
                self.gangs.append(g)
        for nr in self.wl.on_finish(req, t):
            self._push_arrival(nr)

    def _miss_classes(self, pinned):
        """OPT 对照用两个容量：乐观 = GPU + CPU 全部槽位；保守 = 扣除平均被占住的 GPU 槽位，
        包含式分层（写穿一类）下 GPU 内容在 CPU 上也有副本，可存放的不同 block 数 ≈ max(GPU 可用, CPU)。"""
        kv = self.kv
        g = max(int(kv.gpu_total - pinned), 1)
        inclusive = kv.base_tier in ("writethrough", "flush_on_release", "selective_wt", "adaptive")
        lo = max(g, kv.cpu_total) if inclusive else g + kv.cpu_total
        return kv.mt.classify(kv.gpu_total + kv.cpu_total, lo)

    def run(self):
        now, kv, sched = 0.0, self.kv, self.sched
        self.last_arrival = 0.0
        wall0, it = time.time(), 0
        while True:
            while self.notices and self.notices[0][0] <= now:
                r = heapq.heappop(self.notices)[2]
                if r.state == "WAITING" and r.first_admit is None and r.arrival > now:
                    sched.upcoming[r.rid] = r
            while self.arrivals and self.arrivals[0][0] <= now:
                r = heapq.heappop(self.arrivals)[2]
                sched.upcoming.pop(r.rid, None)
                self.st["arrived"] += 1
                self.last_arrival = r.arrival
                sched.add(r)
            if not self.arrivals and not sched.waiting and not sched.running:
                break
            if now > self.cfg.max_time:
                self.st["timeout"] = 1
                break
            it += 1
            if self.cfg.max_wall and it % 2000 == 0 and time.time() - wall0 > self.cfg.max_wall:
                self.st["timeout"] = 1
                break
            dt = sched.step(now)
            if dt > 0:
                now += dt
                continue
            t_arr = self.arrivals[0][0] if self.arrivals else math.inf
            if self.notices:
                t_arr = min(t_arr, self.notices[0][0])
            t = min(t_arr, now + kv.copy.time_to_next_load())
            if t == math.inf:
                raise RuntimeError("deadlock: 等待队列头部请求所需 KV 超过 GPU 总容量")
            t = max(t, now + 1e-6)
            kv.observe(t - now, 0.0, kv.copy.advance(t - now))
            kv.now = now = t
        return self.metrics(now)

    def metrics(self, now):
        st, done = self.st, self.done
        ttft = [r.first_token_time - r.arrival for r in done]
        e2e = [r.finish_time - r.arrival for r in done]
        tbt = [x for r in done for x in r.tbt]
        queue = [r.first_admit - r.arrival for r in done if r.first_admit is not None]
        lw = [r.load_wait for r in done]
        tpot = [(r.finish_time - r.first_token_time) / (r.generated - 1) if r.generated > 1 else 0.0
                for r in done]
        slo, cfg = 0, self.cfg
        for x, y in zip(ttft, tpot):
            if x <= cfg.slo_ttft and y <= cfg.slo_tpot:
                slo += 1
        arrived = max(st["arrived"], len(done))
        glat = [g.finish_time - g.arrival for g in self.gangs]
        hit_g, hit_c, comp = st["hit_gpu_tokens"], st["hit_cpu_tokens"], st["prefill_tokens"]
        tot = hit_g + hit_c + comp
        steps = max(st["steps"], 1)
        out = {
            "sim_time": now,
            "reqs_done": len(done),
            "throughput_tok_s": st["output_tokens"] / now if now else 0,
            "ttft_mean": _mean(ttft), "ttft_p50": _pct(ttft, 50), "ttft_p90": _pct(ttft, 90),
            "ttft_p99": _pct(ttft, 99),
            # TTFT 拆解：排队 + 加载等待 + 其余（prefill 计算、与其他请求共享 step）
            "queue_mean": _mean(queue), "queue_p99": _pct(queue, 99), "queue_max": max(queue) if queue else 0.0,
            "compute_mean": _mean(ttft) - _mean(queue) - _mean(lw) if done else float("nan"),
            "tpot_mean": _mean(tpot), "tpot_p99": _pct(tpot, 99),
            # SLO：TTFT ≤ slo_ttft 且 TPOT ≤ slo_tpot；未完成(超时)的请求算不达标
            "slo_attain": slo / arrived if arrived else 0.0,
            "goodput_rps": slo / now if now else 0.0,
            "offered_rps": st["arrived"] / self.last_arrival if self.last_arrival else 0.0,
            "recompute_load_ratio": self.cost.recompute_block_time(64) / self.cost.h2d_block_time(),
            "tbt_p50": _pct(tbt, 50), "tbt_p99": _pct(tbt, 99),
            "e2e_mean": _mean(e2e), "e2e_p99": _pct(e2e, 99),
            "gang_lat_mean": _mean(glat), "gang_lat_p99": _pct(glat, 99),
            "hit_rate": (hit_g + hit_c) / tot if tot else 0,
            "hit_gpu_frac": hit_g / tot if tot else 0,
            "hit_cpu_frac": hit_c / tot if tot else 0,
            "prefill_tokens": comp,
            "redundant_tokens": st["redundant_tokens"],
            "preempted_reqs": st["preempted_reqs"],
            "evicted_blocks": st["evicted_blocks"],
            "wb_sync_blocks": st["wb_sync_blocks"],
            "stall_time": st["stall_time"],
            "load_wait_mean": _mean([r.load_wait for r in done]),
            "h2d_demand_GB": st["h2d_demand_bytes"] / 1e9,
            "h2d_prefetch_GB": st["h2d_prefetch_bytes"] / 1e9,
            "d2h_GB": st["d2h_bytes"] / 1e9,
            "prefetch_issued": st["prefetch_issued"],
            "prefetch_used": st["prefetch_used"],
            "prefetch_late": st["prefetch_late"],
            "prefetch_wasted": st["prefetch_wasted"],
            "avg_batch_tokens": st["batch_tokens_sum"] / steps,
            "avg_kv_util": st["kv_util_sum"] / steps,
            "timeout": st["timeout"],
            "adaptive_sel_frac": st["adaptive_sel_windows"] / st["adaptive_windows"] if st["adaptive_windows"] else float("nan"),
            "prefetch_throttle_final_depth": st["pf_depth_final"],
            # 第三轮
            "demoted_frac": st["demoted_reqs"] / arrived if arrived else 0.0,   # 过载降级的请求比例（仍被服务）
            **(self._miss_classes(st["kv_pinned_sum"] / steps) if self.kv.mt is not None else {}),
            "dag_lat_mean": _mean(self.dag_lat), "dag_lat_p99": _pct(self.dag_lat, 99),
            "dags_done": len(self.dag_lat),
            "overhead_frac": st["exposed_overhead"] / now if now else 0.0,   # GPU 等 CPU 的时间占比（前端气泡）
            "gpu_busy_frac": st["gpu_time"] / now if now else 0.0,
            "graph_step_frac": st["graph_steps"] / steps,
            "pad_frac": st["padded_tokens"] / max(st["batch_tokens_sum"], 1),
            "bg_write_blocks": st["bg_write_blocks"],
            "swap_out_blocks": st["swap_out_blocks"],
            "reload_skipped_blocks": st["reload_skipped_blocks"],
            "excl_dropped_blocks": st["excl_dropped_blocks"],
            "auto_inclusive": st["auto_inclusive"] if "auto_inclusive" in st else float("nan"),
        }
        tags = defaultdict(list)
        for r in done:
            tags[r.tag].append(r.first_token_time - r.arrival)
        for tag, xs in tags.items():
            out[f"ttft_mean[{tag}]"] = _mean(xs)
        return out
