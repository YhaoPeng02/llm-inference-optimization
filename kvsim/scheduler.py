"""批次管理：continuous batching + chunked prefill + 抢占 + 组调度 + 预取/提示。

OS 对照：
  每个 step          ≈ 一个时间片；token 预算 ≈ 时间片长度
  抢占最晚到达者      ≈ 牺牲最低优先级进程
  组调度             ≈ Ousterhout 协同调度：成组准入、成组抢占
  fork + COW         ≈ fork() 共享页、写时复制
  queue=srpt          ≈ SJF / SRPT；queue=affinity ≈ cache-affinity 调度；victim=cheapest ≈ 换出代价最小的进程
第三轮（高并发指令调度）：
  一个 step ≈ 一条宏指令；CPU 调度器 ≈ 前端（取指/发射）
  multi_step          ≈ 循环展开 / trace：一次调度 N 步 decode，摊薄前端开销
  graph_bucket        ≈ micro-op cache：decode 步用预捕获的 CUDA Graph，按桶补齐
  budget=knee/slo     ≈ 发射宽度按 roofline 拐点 / 时延约束自适应
  aging / demote      ≈ 多级反馈队列的老化 / 降级（超时未准入者降到队尾，不丢弃）
  queue=critical      ≈ 按依赖图关键路径（组的起始时间）发射
"""
import math

from .request import WAITING, LOADING, PREFILL, DECODE, FORK_WAIT, PREFIX_WAIT, DONE


class Scheduler:
    def __init__(self, cfg, kv, cost, stats, on_finish):
        self.cfg = cfg.sched
        self.hw = cfg.hw
        self.slo_tpot = cfg.slo_tpot
        self._ms_left = 0          # 多步调度：本轮还剩几步只做 decode
        self.knee = cost.knee_tokens()
        self.kvcfg = cfg.kv
        self.kv = kv
        self.cost = cost
        self.st = stats
        self.bs = kv.bs
        self.waiting = []      # 按优先级(到达时间)排序的调度单位：Request 或 Gang
        self.running = []      # 活跃请求
        self.on_finish = on_finish
        self.check = cfg.check_invariants
        self.upcoming = {}     # 已收到提前通知、尚未到达的请求（prefetch_lead > 0）
        if self.cfg.queue not in ("fcfs", "skip", "srpt", "affinity", "critical"):
            raise ValueError(self.cfg.queue)
        if self.cfg.victim not in ("latest", "cheapest", "most_remaining"):
            raise ValueError(self.cfg.victim)
        if self.cfg.budget not in ("fixed", "knee", "slo", "slack"):
            raise ValueError(self.cfg.budget)
        if self.cfg.preempt_mode not in ("recompute", "swap"):
            raise ValueError(self.cfg.preempt_mode)
        # 预取节流状态
        self.pf_depth = self.kvcfg.prefetch_depth
        self.pf_pause = 0
        self._pf_seen = (0.0, 0.0)

    # ------------------------------------------------------------------ 单位工具
    def _unit_of(self, req):
        return req.gang if (self.cfg.gang and req.gang is not None) else req

    @staticmethod
    def _members(unit):
        return [m for m in unit.members if m.state != DONE] if hasattr(unit, "members") else [unit]

    def add(self, req):
        unit = self._unit_of(req)
        if unit is req or unit not in self.waiting:
            self._insert_waiting(unit)

    def _key_time(self, unit):
        """排队优先时间：降级单位用降级时刻（排到当时的队尾）；critical 模式下用依赖图的起始时间（join 请求继承整组的到达时间）。"""
        if unit.demoted is not None:
            return unit.demoted
        if self.cfg.queue == "critical":
            pr = getattr(unit, "prio", None)
            if pr is not None:
                return pr
        return unit.arrival

    def _insert_waiting(self, unit):
        # 按到达时间保持有序（被抢占者因到达更早而自然排在前面）
        k = self._key_time(unit)
        i = len(self.waiting)
        while i > 0 and self._key_time(self.waiting[i - 1]) > k:
            i -= 1
        self.waiting.insert(i, unit)

    # ------------------------------------------------------------------ 抢占
    def _preempt_unit(self, unit):
        for r in self._members(unit):
            if r.state in (WAITING, DONE):
                continue
            if self.cfg.preempt_mode == "swap":     # 换出：被抢占者的 block 写到 CPU，恢复时搬回而非重算
                for h in r.blocks:
                    self.kv.swap_out(self.kv.blocks[h])
            self.kv.release(r)
            r.state = WAITING
            r.num_computed = 0
            r.n_preempt += 1
            self.running.remove(r)
            self.st["preempted_reqs"] += 1
        self._insert_waiting(unit)

    def _ensure_decode_slots(self):
        for req in sorted(self.running, key=lambda r: r.arrival):
            if req.state != DECODE or req.num_computed % self.bs != 0:
                continue
            while not self.kv.allocate(1):
                self._preempt_unit(self._pick_victim_unit())
                if req.state == WAITING:
                    break
            else:
                req.private += 1

    def _pick_victim_unit(self):
        if self.cfg.victim == "latest":
            return self._unit_of(max(self.running, key=lambda r: r.arrival))
        if self.cfg.victim == "most_remaining":   # 剩余工作最多者（最晚才能释放显存的）
            units, seen = [], set()
            for r in self.running:
                u = self._unit_of(r)
                if id(u) not in seen:
                    seen.add(id(u))
                    units.append(u)
            return max(units, key=lambda u: (sum(r.max_new - r.generated for r in self._members(u)), u.arrival))
        # cheapest：每释放一个 GPU block 的恢复代价最低者（GreedyDual 思想用在调度上）
        kv, units, seen = self.kv, [], set()
        for r in self.running:
            u = self._unit_of(r)
            if id(u) not in seen:
                seen.add(id(u))
                units.append(u)
        best, best_key = None, None
        for u in units:
            cost, freed = 0.0, 0
            for r in self._members(u):
                freed += r.private
                cost += r.private * kv.cost.recompute_block_time(len(r.blocks))
                for h in r.blocks:
                    b = kv.blocks[h]
                    if b.ref > 1:          # 别人也在用，释放后仍驻留
                        continue
                    freed += 1
                    cost += kv._evict_cost(b)
            key = (cost / freed if freed else math.inf, -u.arrival)
            if best_key is None or key < best_key:
                best, best_key = u, key
        return best

    # ------------------------------------------------------------------ 准入
    def _admit_req(self, r, m, n, now):
        pending = self.kv.admit(r, m, n)
        if pending < 0:
            return False
        r.mark_admit(now)
        r.state = LOADING if pending else PREFILL
        self.running.append(r)
        return True

    def _try_admit(self, unit, now):
        members = [m for m in self._members(unit) if m.state == WAITING]
        if len(self.running) + len(members) > self.cfg.max_running:
            return False
        kv = self.kv
        if not (hasattr(unit, "members") and len(members) > 1):
            r = members[0]
            m, n, c = kv.plan_need(r)
            if kv.reclaimable() - len(c) - kv.wm < n:
                return False
            return self._admit_req(r, m, n, now)

        # 组调度：leader 先算共享 prompt，其余成员
        #   首次准入 → FORK_WAIT：leader prefill 完成后 fork（COW，共享 logits）
        #   被抢占后再准入 → PREFIX_WAIT：leader 登记完 prompt block 后，按缓存命中准入
        fresh = all(x.generated == 0 for x in members)
        leader = min(members, key=lambda x: x.known_len)
        followers = [x for x in members if x is not leader]
        m, n, c = kv.plan_need(leader)
        pb = leader.prompt_len // self.bs
        per_f = 1 if leader.prompt_len % self.bs else 0
        need_f = per_f * len(followers) if fresh else \
            sum(-(-f.known_len // self.bs) - pb for f in followers)
        if kv.reclaimable() - len(c) - kv.wm < n + need_f:
            return False
        if not self._admit_req(leader, m, n, now):
            return False
        unit.leader = leader
        done = []
        for f in followers:
            if fresh:
                if not kv.allocate(per_f):
                    for x in done:
                        kv.free += x.private
                        x.private = 0
                        x.state = WAITING
                        self.running.remove(x)
                    kv.unadmit(leader)
                    leader.state = WAITING
                    self.running.remove(leader)
                    return False
                f.private = per_f
                f.state = FORK_WAIT
            else:
                f.state = PREFIX_WAIT
            f.mark_admit(now)
            self.running.append(f)
            done.append(f)
        self.st["forked_reqs" if fresh else "staged_readmits"] += len(followers)
        return True

    def _admit_prefix_waiters(self, now):
        bs = self.bs
        for f in list(self.running):
            if f.state != PREFIX_WAIT:
                continue
            L = f.gang.leader
            if L.state in (DECODE, DONE) or (L.state == PREFILL and L.num_computed >= L.prompt_len // bs * bs):
                m, n, _ = self.kv.plan_need(f)
                pending = self.kv.admit(f, m, n)
                if pending >= 0:
                    f.state = LOADING if pending else PREFILL
                    f.mark_admit(now)

    def _fork(self, leader, now):
        for f in leader.gang.members:
            if f.state != FORK_WAIT:
                continue
            for h in leader.blocks:
                b = self.kv.blocks[h]
                b.ref += 1
                f.blocks.append(h)
            f.num_computed = leader.num_computed
            self.st["fork_shared_tokens"] += len(leader.blocks) * self.bs
            f.state = DECODE
            self._emit(f, now)

    # ------------------------------------------------------------------ 输出
    def _emit(self, req, t):
        req.generated += 1
        if req.first_token_time is None:
            req.first_token_time = t
        elif req.last_token_time is not None:
            req.tbt.append(t - req.last_token_time)
        req.last_token_time = t
        self.st["output_tokens"] += 1
        if req.generated >= req.max_new:
            self._finish(req, t)

    def _finish(self, req, t):
        self.kv.release(req)
        req.state = DONE
        req.finish_time = t
        self.running.remove(req)
        self.on_finish(req, t)

    def _prefill_need(self, unit):
        """剩余需要计算的 prefill token（组调度下只有 leader 算共享 prompt）。"""
        ms = [m for m in self._members(unit) if m.state == WAITING]
        if hasattr(unit, "members") and len(ms) > 1:
            ms = [min(ms, key=lambda x: x.known_len)]
        return sum(r.known_len - len(self.kv.match(r)) * self.bs for r in ms)

    def _gpu_hit(self, unit):
        n = 0
        for r in self._members(unit):
            if r.state == WAITING:
                n += sum(1 for b in self.kv.match(r) if b.on_gpu)
        return n

    def _admit_policy(self, now):
        W = self.waiting
        # 饥饿保护：等太久的单位（在队首，因按到达排序）严格 FCFS；放不下就不再准入其他单位（为它攒空间）
        while W and now - W[0].arrival > self.cfg.starve_s:
            if not self._try_admit(W[0], now):
                self.st["starve_blocks"] += 1
                return
            W.pop(0)
        win = W[: self.cfg.window]
        q = self.cfg.queue
        if q == "srpt":
            ag = self.cfg.aging           # 老化：每等 1 秒，等效剩余 prefill 减少 aging 个 token
            order = sorted(win, key=lambda u: (self._prefill_need(u) - ag * (now - u.arrival), u.arrival))
        elif q == "affinity":
            order = sorted(win, key=lambda u: (-self._gpu_hit(u), u.arrival))
        else:
            order = list(win)
        for u in order:
            if len(self.running) >= self.cfg.max_running:
                break
            bypass = u is not W[0]
            if self._try_admit(u, now):
                W.remove(u)
                if bypass:
                    self.st["admit_bypass"] += 1

    def _demote_expired(self, now):
        """过载降级：从未被准入、且已等待超过 demote_after 秒的单位不再丢弃，而是以当前时刻重新排到队尾。
        反正已满足不了 SLO，让位给还能达标的新请求；但每个单位只降一次，之后按 FIFO 位置前进，保证最终一定得到响应。"""
        da = self.cfg.demote_after
        if da <= 0:
            return
        W, i, moved = self.waiting, 0, []
        while i < len(W):
            u = W[i]
            if u.demoted is not None:          # 已降过级：不再处理（队列按 key 排序，降级者散落其中）
                i += 1
                continue
            if now - u.arrival <= da:
                if self.cfg.queue != "critical":
                    break                      # 未降级者按到达时间有序：后面的都没超时
                i += 1
                continue
            ms = self._members(u)
            if any(r.first_admit is not None for r in ms):
                i += 1
                continue
            W.pop(i)
            u.demoted = now
            for r in ms:
                r.demoted = now
                self.st["demoted_reqs"] += 1
            moved.append(u)
        for u in moved:
            self._insert_waiting(u)

    def _build_chunks(self, decodes):
        """组批：decode 每个 1 token，剩余预算给 prefill。
        fixed：固定 token 预算；knee：预算 = roofline 拐点 × knee_mult（拐点内多放 token 几乎免费）；
        slo：在预测步时间 ≤ slo_frac × TPOT_SLO 的前提下尽量多放 prefill。"""
        cfg = self.cfg
        pre = [r for r in self.running if r.state == PREFILL]
        if not pre:
            return []
        nd = len(decodes)
        cap = cfg.max_batch_tokens - nd
        if cfg.budget == "knee":
            cap = min(cap, max(int(self.knee * cfg.knee_mult), nd + cfg.min_prefill) - nd)
        chunks = []
        if cfg.budget not in ("slo", "slack"):
            for r in pre:
                if cap <= 0:
                    break
                c = min(r.known_len - r.num_computed, cap)
                chunks.append((r, c))
                cap -= c
            return chunks
        target = cfg.slo_frac * self.slo_tpot
        if cfg.budget == "slack":
            target = self._slack_target(decodes)
        ctx = sum(r.num_computed + 1 for r in decodes)
        done_tok, done_pre = 0, []

        def t(c, r):
            g = self.cost.gpu_time(nd + done_tok + c, ctx, done_pre + [(c, r.num_computed)])
            ov = self.hw.step_overhead + self.hw.sched_overhead + self.hw.per_req_overhead * len(self.running)
            return max(ov, g) if cfg.overlap else ov + g

        for r in pre:
            rem = min(r.known_len - r.num_computed, cap)
            if rem <= 0:
                break
            if t(rem, r) <= target:
                c = rem
            else:
                lo, hi = 0, rem            # 最大的 c 使 t(c) ≤ target
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if t(mid, r) <= target:
                        lo = mid
                    else:
                        hi = mid - 1
                c = lo
            if c == 0:
                if not chunks:             # 保证 prefill 不被饿死
                    c = min(rem, cfg.min_prefill)
                else:
                    break
            chunks.append((r, c))
            done_tok += c
            done_pre.append((c, r.num_computed))
            cap -= c
            if c < rem:
                break
        return chunks

    def _slack_target(self, decodes):
        """第六轮：本步允许的最长时间 = slo_frac × min_i(SLO + 余量_i)，只看还能达标的 decode。

        请求 i 已出 g 个 token、首 token 后已过 e 秒：已攒余量 s = SLO·(g−1) − e。本步耗时 T 之后，
        若剩余 rem 个 token 每步约 t_ref（纯 decode 步时间），最终平均 TPOT 达标 ⇔
            T ≤ SLO + s + (SLO − t_ref)·(rem − 1)
        banked（slack_oracle=False）：不知道 rem，按 rem = 1 只用已攒余量；oracle：用真实 rem（上界）。
        已经救不回来的请求（右边 < 下限）不参与；没有 decode 时不限。"""
        cfg, slo = self.cfg, self.slo_tpot
        floor = cfg.slo_frac * slo
        now = self.kv.now
        nd = len(decodes)
        ctx = sum(r.num_computed + 1 for r in decodes)
        ov = self.hw.step_overhead + self.hw.sched_overhead + self.hw.per_req_overhead * len(self.running)
        g = self.cost.gpu_time(nd, ctx, [])
        t_ref = max(ov, g) if cfg.overlap else ov + g
        best = math.inf
        for r in decodes:
            if r.first_token_time is None:
                continue
            s = slo * (r.generated - 1) - (now - r.first_token_time)
            rem = max(1, r.max_new - r.generated) if cfg.slack_oracle else 1
            allow = slo + s + (slo - t_ref) * (rem - 1)
            if allow >= floor:
                best = min(best, allow)
        return max(floor, cfg.slo_frac * best)     # 没有可约束的 decode → inf（只受 max_batch_tokens 限制）

    def _throttle(self):
        """反馈式预取节流：准确率低 → 深度减半（到 1 后暂停一段时间）；准确率高 → 深度加倍。"""
        if self.pf_pause > 0:
            self.pf_pause -= 1
            if self.pf_pause == 0:
                self.pf_depth = 1
            return
        used, wasted = self.st["prefetch_used"], self.st["prefetch_wasted"]
        du, dw = used - self._pf_seen[0], wasted - self._pf_seen[1]
        if du + dw < 32:
            return
        self._pf_seen = (used, wasted)
        acc = du / (du + dw)
        if acc < 0.5:
            if self.pf_depth <= 1:
                self.pf_pause = 500
                self.st["pf_pauses"] += 1
            self.pf_depth = max(1, self.pf_depth // 2)
        elif acc > 0.8:
            self.pf_depth = min(self.kvcfg.prefetch_depth, self.pf_depth * 2)
        self.st["pf_depth_final"] = self.pf_depth

    # ------------------------------------------------------------------ 一步
    def step(self, now):
        kv = self.kv
        kv.now = now
        kv.stall = 0.0
        cfg, hw = self.cfg, self.hw
        inner = cfg.multi_step > 1 and self._ms_left > 0   # 多步调度的内部步：不调度，只跑 decode
        if inner and not any(r.state == DECODE for r in self.running):
            inner, self._ms_left = False, 0                 # 窗口内 decode 全部结束：提前回到调度边界
        self._ensure_decode_slots()
        if not inner:
            dt = self._schedule(now)
            if dt is not None:
                return dt
        kv.bg_writeback()
        return self._execute(now, inner)

    def _schedule(self, now):
        kv = self.kv
        if self.cfg.gang:
            self._admit_prefix_waiters(now)

        self._demote_expired(now)
        if self.cfg.queue in ("fcfs", "critical"):
            # 准入：严格按队列顺序，队头放不下就停（避免饿死大请求）
            while self.waiting:
                if not self._try_admit(self.waiting[0], now):
                    break
                self.waiting.pop(0)
        else:
            self._admit_policy(now)

        # 未来信息：提前通知的请求 + 等待队列前 K 个请求要用的 block → 淘汰保护 + 预取
        if self.kvcfg.future_hint or self.kvcfg.prefetch:
            if self.kvcfg.prefetch and self.kvcfg.prefetch_throttle:
                self._throttle()
            pf_n = self.pf_depth if self.pf_pause == 0 else 0
            cands = sorted(self.upcoming.values(), key=lambda r: r.arrival) if self.upcoming else []
            cands = cands + self.waiting
            hinted = set()
            for i, unit in enumerate(cands[: self.kvcfg.prefetch_depth]):
                for r in self._members(unit):
                    m = kv.match(r)
                    hinted.update(b.h for b in m)
                    if self.kvcfg.prefetch and i < pf_n:
                        kv.prefetch(m)
            kv.hinted = hinted
        return None

    def _plan_batch(self, inner):
        """Select decode requests and prefill chunks before executing the batch."""
        decodes = [r for r in self.running if r.state == DECODE]
        return decodes, [] if inner else self._build_chunks(decodes)

    def _execute(self, now, inner):
        kv, cfg, hw = self.kv, self.cfg, self.hw
        decodes, chunks = self._plan_batch(inner)
        if not decodes and not chunks:
            self._ms_left = 0
            if self.check:
                kv.check(self.running)
            return 0.0

        nd = len(decodes)
        decode_only = not chunks
        g = cfg.graph_bucket
        graph = g > 0 and decode_only and nd <= cfg.graph_max
        n_lin = (-(-nd // g) * g if graph else nd) + sum(c for _, c in chunks)   # CUDA Graph 按桶补齐
        gpu = self.cost.gpu_time(n_lin, sum(r.num_computed + 1 for r in decodes),
                                 [(c, r.num_computed) for r, c in chunks])
        launch = hw.graph_overhead if graph else hw.step_overhead
        sched = 0.0 if inner else hw.sched_overhead + hw.per_req_overhead * len(self.running)
        ov = launch + sched
        dt = max(ov, gpu) if cfg.overlap else ov + gpu
        st = self.st
        st["gpu_time"] += gpu
        st["exposed_overhead"] += dt - gpu
        if graph:
            st["graph_steps"] += 1
            st["padded_tokens"] += n_lin - nd
        if inner:
            self._ms_left -= 1
            st["inner_steps"] += 1
        else:
            self._ms_left = cfg.multi_step - 1 if (cfg.multi_step > 1 and decode_only) else 0
        dt += kv.stall
        self.st["stall_time"] += kv.stall
        self.st["steps"] += 1
        self.st["batch_tokens_sum"] += len(decodes) + sum(c for _, c in chunks)
        self.st["kv_util_sum"] += 1 - kv.free / kv.gpu_total
        self.st["kv_pinned_sum"] += kv.gpu_total - kv.free - kv.n_cached   # 运行中请求占住的槽位（不可回收）
        t_end = now + dt
        kv.now = t_end

        for r in decodes:
            r.num_computed += 1
            if r.num_computed % self.bs == 0:
                kv.register(r, r.num_computed // self.bs - 1)
            self._emit(r, t_end)
        for r, c in chunks:
            old = r.num_computed
            r.num_computed += c
            for i in range(old // self.bs, r.num_computed // self.bs):
                kv.register(r, i)
            if r.num_computed == r.known_len:
                r.state = DECODE
                is_leader = (self.cfg.gang and r.gang is not None
                             and any(m.state == FORK_WAIT for m in r.gang.members))
                if is_leader:
                    self._fork(r, t_end)   # 先 fork 再输出，防止 leader 立即结束释放 block
                self._emit(r, t_end)

        busy = kv.copy.advance(dt)
        kv.observe(dt, gpu, busy)
        if self.check:
            kv.check(self.running)
        return dt
