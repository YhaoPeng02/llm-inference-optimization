"""KV 管理：前缀缓存(链式哈希) + 引用计数 + GPU/CPU 两级 + 淘汰/写/预取策略。

OS 对照：
  block            ≈ 物理页框          hashes 链       ≈ 页表/文件偏移
  ref              ≈ 页引用计数        ref=0 仍保留     ≈ page cache / inactive list
  on_cpu           ≈ 页有 swap 副本(干净)               loading ≈ 正在 page-in
  GPU 叶子才可淘汰  ≈ 前缀闭包（父页没了，子页无用）
"""
import heapq
import math
from collections import OrderedDict, deque

from .misstrace import MissTrace
from .request import LOADING, PREFILL


class Block:
    __slots__ = ("h", "parent", "depth", "ref", "on_gpu", "on_cpu", "loading", "wt_pending",
                 "gpu_children", "last_access", "hits", "version", "prefetched", "waiters")

    def __init__(self, h, parent, depth, now):
        self.h = h
        self.parent = parent
        self.depth = depth
        self.ref = 0
        self.on_gpu = False
        self.on_cpu = False
        self.loading = False
        self.wt_pending = False
        self.gpu_children = 0   # 在 GPU 上或正在加载的子 block 数
        self.last_access = now
        self.hits = 0
        self.version = 0
        self.prefetched = False
        self.waiters = []       # [(req, epoch)]


class CopyEngine:
    """模拟 PCIe DMA：H2D(按需优先、预取其次) 与 D2H(写穿/刷写)。duplex=False 时共用一条总线。"""

    def __init__(self, kv, cost, duplex, prio="demand"):
        self.kv = kv
        self.prio = prio
        self._last_w = False   # fair 模式：上一次在总线上传的是不是写
        self.cost = cost
        self.qd = deque()   # H2D 按需
        self.qp = deque()   # H2D 预取
        self.qw = deque()   # D2H 后台写
        self.duplex = duplex
        # 每个通道: [当前条目(kind, block) 或 None, 剩余时间]
        self.ch = {"h2d": [None, 0.0], "d2h": [None, 0.0]} if duplex else {"bus": [None, 0.0]}

    def _valid(self, kind, b):
        if self.kv.blocks.get(b.h) is not b:
            return False
        if kind == "w":
            return b.wt_pending and b.on_gpu
        return b.loading

    def _sources(self, name):
        if name == "h2d":
            return (("d", self.qd), ("p", self.qp))
        if name == "d2h":
            return (("w", self.qw),)
        if self.prio == "fair":   # 读写交替（两条 stream 各自排队、硬件轮流服务）
            if self._last_w:
                return (("d", self.qd), ("p", self.qp), ("w", self.qw))
            return (("w", self.qw), ("d", self.qd), ("p", self.qp))
        if self.prio != "demand":
            raise ValueError(self.prio)
        return (("d", self.qd), ("w", self.qw), ("p", self.qp))

    def _pop_next(self, name):
        for kind, q in self._sources(name):
            while q:
                b = q.popleft()
                if self._valid(kind, b):
                    if name == "bus":
                        self._last_w = kind == "w"
                    return kind, b
        return None

    def _dur(self, kind):
        return self.cost.d2h_block_time() if kind == "w" else self.cost.h2d_block_time()

    def advance(self, dt):
        """推进 dt 秒，返回各通道中最大的忙碌时间（用于 PCIe 利用率统计）。"""
        busy = 0.0
        for name, slot in self.ch.items():
            budget = dt
            while True:
                if slot[0] is None:
                    nxt = self._pop_next(name)
                    if nxt is None:
                        break
                    slot[0], slot[1] = nxt, self._dur(nxt[0])
                if slot[1] <= budget:
                    budget -= slot[1]
                    kind, b = slot[0]
                    slot[0] = None
                    if self._valid(kind, b):
                        self.kv._on_copy_done(kind, b)
                else:
                    slot[1] -= budget
                    budget = 0.0
                    break
            busy = max(busy, dt - budget)
        return busy

    def time_to_next_load(self):
        slot = self.ch["h2d"] if self.duplex else self.ch["bus"]
        if slot[0] is not None:
            return slot[1]
        if any(self._valid("d", b) for b in self.qd) or any(self._valid("p", b) for b in self.qp):
            return self.cost.h2d_block_time()
        return math.inf

    def busy(self):
        return any(s[0] is not None for s in self.ch.values()) or bool(self.qd or self.qp or self.qw)


class KVManager:
    def __init__(self, cfg, cost, stats):
        self.cfg = cfg
        self.cost = cost
        self.bs = cfg.block_size
        self.st = stats
        self.gpu_total = (cfg.gpu_kv_tokens // self.bs if cfg.gpu_kv_tokens
                          else int(cfg.gpu_kv_gb * 1e9 // cost.block_bytes))
        cpu = (cfg.cpu_kv_tokens // self.bs if cfg.cpu_kv_tokens
               else int(cfg.cpu_kv_gb * 1e9 // cost.block_bytes))
        self.cpu_total = 0 if cfg.tier == "none" else cpu
        self.wm = int(self.gpu_total * cfg.watermark)
        self.free = self.gpu_total
        self.blocks = {}
        self.n_cached = 0          # GPU 上 ref=0 且不在加载中的 block 数（可回收量）
        self.heap = []
        self.L = 0.0               # GreedyDual 通胀值
        self.cpu_lru = OrderedDict()
        self.hinted = set()
        self.ever_computed = set()
        self.now = 0.0
        self.stall = 0.0           # 当前 step 内的同步停顿
        self.copy = CopyEngine(self, cost, cost.hw.duplex, cfg.copy_prio)
        self.mt = MissTrace(self.bs) if cfg.miss_trace else None
        if cfg.tier not in ("none", "writeback", "writethrough", "flush_on_release", "selective_wt", "adaptive",
                            "exclusive", "auto"):
            raise ValueError(cfg.tier)
        if cfg.evict not in ("lru", "gds", "gdsf", "bottleneck"):
            raise ValueError(cfg.evict)
        if cfg.reload not in ("always", "dynamic"):
            raise ValueError(cfg.reload)
        # auto：按 CPU/GPU 容量比选包含式(写穿)或排他式（第二轮 F2：交叉点在 1–2 倍）
        self.base_tier = cfg.tier
        if cfg.tier == "auto":
            self.base_tier = "writethrough" if self.cpu_total >= cfg.auto_ratio * self.gpu_total else "exclusive"
            stats["auto_inclusive"] = 1.0 if self.base_tier == "writethrough" else 0.0
        # 后台回写（kswapd）：精确维护"GPU 上可回收的干净/脏 block"集合
        self.track = cfg.bg_writeback and self.cpu_total > 0
        self.clean_cached = set()
        self.dirty_cached = OrderedDict()   # 按变为可回收的先后（≈ LRU）排列
        self.n_wtp = 0                      # 在途的后台写
        self._bg_on = False
        # 资源利用率（滑动平均）：瓶颈资源计价用
        self.gpu_util = 0.5
        self.pcie_util = 0.0
        self.ad_mode = "wt"        # adaptive 当前模式：wt | sel
        self._ad_ins = 0
        self._ad_ev = 0

    # ------------------------------------------------------------------ 优先级
    def _evict_cost(self, b):
        if b.on_cpu:
            return self.cost.h2d_block_time()
        if self.cfg.tier == "none":
            return self.cost.recompute_block_time(b.depth)
        return self.cost.d2h_block_time() + self.cost.h2d_block_time()

    def _bn_cost(self, b):
        """瓶颈资源计价：资源时间 × 该资源的繁忙度（同步写回直接卡住 GPU，按 GPU 繁忙度计）。"""
        gu, pu = max(self.gpu_util, 0.05), max(self.pcie_util, 0.05)
        c = self.cost
        if b.on_cpu:
            return c.h2d_block_time() * pu
        if self.cfg.tier == "none":
            return c.recompute_block_time(b.depth) * gu
        return c.d2h_block_time() * gu + c.h2d_block_time() * pu

    def _key(self, b):
        p = self.cfg.evict
        if p == "lru":
            return b.last_access
        if p == "gds":
            return self.L + self._evict_cost(b)
        if p == "gdsf":
            return self.L + (b.hits + 1) * self._evict_cost(b)
        return self.L + (b.hits + 1) * self._bn_cost(b)

    def observe(self, dt, gpu_busy, pcie_busy):
        """更新 GPU / PCIe 利用率的指数滑动平均（时间常数 util_tau 秒）。"""
        if dt <= 0:
            return
        a = 1.0 - math.exp(-dt / self.cfg.util_tau)
        self.gpu_util += a * (min(gpu_busy / dt, 1.0) - self.gpu_util)
        self.pcie_util += a * (min(pcie_busy / dt, 1.0) - self.pcie_util)

    # ------------------------------------------------------------------ 后台回写（kswapd）
    def _refresh(self, b):
        if not self.track:
            return
        h = b.h
        alive = self.blocks.get(h) is b
        cached = alive and b.on_gpu and b.ref == 0 and not b.loading
        if cached and b.on_cpu:
            self.clean_cached.add(h)
        else:
            self.clean_cached.discard(h)
        if cached and not b.on_cpu and not b.wt_pending:
            if h not in self.dirty_cached:
                self.dirty_cached[h] = None
        else:
            self.dirty_cached.pop(h, None)

    def bg_writeback(self):
        """空闲 + 干净可回收 + 在途写 < 低水位时，从最早可回收的脏 block 开始后台写到 CPU，直到高水位。
        这样淘汰时 LRU 尾部已是干净的，直接丢弃，不产生同步停顿。"""
        if not self.track:
            return
        have = self.free + len(self.clean_cached) + self.n_wtp
        if have < self.cfg.bg_low * self.gpu_total:
            self._bg_on = True
        if not self._bg_on:
            return
        target = self.cfg.bg_high * self.gpu_total
        while have < target and self.dirty_cached and self.n_wtp < self.cfg.bg_inflight:
            h = next(iter(self.dirty_cached))
            self._enqueue_wt(self.blocks[h])
            self.st["bg_write_blocks"] += 1
            have += 1
        if have >= target:
            self._bg_on = False

    def _evictable(self, b):
        return b.on_gpu and b.ref == 0 and b.gpu_children == 0 and not b.loading

    def _push(self, b):
        if self._evictable(b):
            b.version += 1
            heapq.heappush(self.heap, (self._key(b), b.version, b.h))

    def _pick_victim(self, clean_only=False):
        for protect in ((True, False) if self.cfg.future_hint and self.hinted else (False,)):
            skipped, victim, vkey = [], None, None
            while self.heap:
                e = heapq.heappop(self.heap)
                b = self.blocks.get(e[2])
                if b is None or e[1] != b.version or not self._evictable(b):
                    continue
                if (clean_only and not b.on_cpu) or (protect and b.h in self.hinted):
                    skipped.append(e)
                    continue
                victim, vkey = b, e[0]
                break
            for e in skipped:
                heapq.heappush(self.heap, e)
            if victim is not None:
                if self.cfg.evict != "lru":
                    self.L = max(self.L, vkey)
                return victim
            if clean_only:
                return None
        return None

    # ------------------------------------------------------------------ GPU 槽位
    def reclaimable(self):
        return self.free + self.n_cached

    def can_allocate(self, n, use_wm=True):
        return self.reclaimable() - (self.wm if use_wm else 0) >= n

    def allocate(self, n):
        if self.reclaimable() < n:
            return False
        while self.free < n:
            v = self._pick_victim()
            if v is None:
                return False
            self._evict(v)
        self.free -= n
        return True

    def _parent(self, b):
        return self.blocks.get(b.parent) if b.parent is not None else None

    def _gpu_enter(self, b):
        p = self._parent(b)
        if p is not None:
            p.gpu_children += 1

    def _gpu_leave(self, b):
        p = self._parent(b)
        if p is not None:
            p.gpu_children -= 1
            self._push(p)

    def _evict(self, b):
        st = self.st
        if b.prefetched:
            st["prefetch_wasted"] += 1
            b.prefetched = False
        if not b.on_cpu:
            if self.cfg.tier != "none":
                # 脏 block：同步写回，停顿计入当前 step
                self.stall += self.cost.d2h_block_time()
                st["wb_sync_blocks"] += 1
                st["d2h_bytes"] += self.cost.block_bytes
                if b.wt_pending:
                    b.wt_pending = False
                    self.n_wtp -= 1
                self._cpu_insert(b)
            else:
                st["dropped_blocks"] += 1
        b.on_gpu = False
        self.free += 1
        self.n_cached -= 1
        st["evicted_blocks"] += 1
        self._gpu_leave(b)
        if not b.on_cpu:
            self._delete(b)
        self._refresh(b)

    def _delete(self, b):
        del self.blocks[b.h]
        self.cpu_lru.pop(b.h, None)

    # ------------------------------------------------------------------ CPU 层
    def _cpu_insert(self, b):
        if b.on_cpu:
            self.cpu_lru.move_to_end(b.h)
            return True
        if self.cpu_total == 0:
            return False
        tries = 0
        while len(self.cpu_lru) >= self.cpu_total:
            vh, _ = self.cpu_lru.popitem(last=False)
            v = self.blocks[vh]
            if v.loading or (v.ref > 0 and not v.on_gpu):
                self.cpu_lru[vh] = None   # 正在使用，放回队尾
                tries += 1
                if tries > len(self.cpu_lru):
                    return False
                continue
            v.on_cpu = False
            self.st["cpu_evicted_blocks"] += 1
            self._ad_ev += 1
            if v.on_gpu:
                self._push(v)              # 变脏，淘汰代价上升
            else:
                self._delete(v)
            self._refresh(v)
        b.on_cpu = True
        self.cpu_lru[b.h] = None
        self._refresh(b)
        if self.cfg.tier == "adaptive":
            self._ad_ins += 1
            if self._ad_ins >= 1000:
                self._adapt()
        return True

    def _adapt(self):
        """CPU 层压力 = 窗口内 CPU 淘汰数 / 写入数。压力大 → 下一层装不下 → 不要什么都往下写。"""
        frac = self._ad_ev / self._ad_ins
        if frac > self.cfg.adaptive_hi:
            new = "sel"
        elif frac < self.cfg.adaptive_lo:
            new = "wt"
        else:
            new = self.ad_mode
        if new != self.ad_mode:
            self.st["adaptive_switches"] += 1
            self.ad_mode = new
        self.st["adaptive_windows"] += 1
        if self.ad_mode == "sel":
            self.st["adaptive_sel_windows"] += 1
        self._ad_ins = self._ad_ev = 0

    # ------------------------------------------------------------------ 写策略
    def _mode(self):
        t = self.base_tier
        if t == "adaptive":
            return "writethrough" if self.ad_mode == "wt" else "selective_wt"
        return t

    def _likely_reused(self, req, i):
        """选择性写穿：写满时就能判断会被复用的 block。
        多轮对话且会话未结束（下一轮会带上全部历史）；或并行采样组的共享 prompt（被抢占后要整组找回）。"""
        sess = req.session
        if sess is not None and sess.get("left", 0) > 0:
            return True
        return req.gang is not None and (i + 1) * self.bs <= req.prompt_len

    def _on_copy_done(self, kind, b):
        st = self.st
        if kind == "w":
            b.wt_pending = False
            self.n_wtp -= 1
            st["d2h_bytes"] += self.cost.block_bytes
            if self._cpu_insert(b):
                self._push(b)              # 变干净，GDS 下淘汰代价下降
            self._refresh(b)
            return
        st["h2d_prefetch_bytes" if kind == "p" else "h2d_demand_bytes"] += self.cost.block_bytes
        b.loading = False
        b.on_gpu = True
        if b.h in self.cpu_lru:
            if self._mode() == "exclusive":
                self._drop_cpu(b)          # 排他式：取回后 CPU 副本作废，CPU 层只放 GPU 上没有的数据
            else:
                self.cpu_lru.move_to_end(b.h)
        if b.ref == 0:
            self.n_cached += 1
            self._push(b)
        self._refresh(b)
        for req, epoch in b.waiters:
            if req.load_epoch == epoch and req.state == LOADING:
                req.pending_loads -= 1
                if req.pending_loads == 0:
                    req.state = PREFILL
                    req.load_wait += self.now - req.admit_time
        b.waiters = []

    def _enqueue_wt(self, b):
        if not b.on_cpu and not b.wt_pending and self.cpu_total > 0:
            b.wt_pending = True
            self.n_wtp += 1
            self.copy.qw.append(b)
            self._refresh(b)

    def _drop_cpu(self, b):
        b.on_cpu = False
        self.cpu_lru.pop(b.h, None)
        self.st["excl_dropped_blocks"] += 1

    def swap_out(self, b):
        """抢占时把请求的 block 写到 CPU（换出），以后搬回而不是重算。"""
        if self.cpu_total > 0 and b.on_gpu and not b.on_cpu and not b.wt_pending:
            self._enqueue_wt(b)
            self.st["swap_out_blocks"] += 1

    # ------------------------------------------------------------------ 请求接口
    def match(self, req):
        """沿哈希链找最长已缓存前缀（至少留 1 个 token 需要计算以产出 logits）。"""
        out = []
        for i in range((req.known_len - 1) // self.bs):
            b = self.blocks.get(req.hashes[i])
            if b is None or not (b.on_gpu or b.loading or b.on_cpu):
                break
            out.append(b)
        return out

    def plan_need(self, req, matched=None):
        m = self.match(req) if matched is None else matched
        if self.cfg.reload == "dynamic" and self.cpu_total > 0:
            m = self._decide_reload(m)
        n_total = -(-req.known_len // self.bs)
        n_cpu = sum(1 for b in m if not b.on_gpu and not b.loading)
        cached_hits = {b.h for b in m if b.on_gpu and b.ref == 0}
        return m, n_cpu + n_total - len(m), cached_hits

    def _decide_reload(self, m):
        """前缀里第一个仅在 CPU 上的 block 之后全是 CPU-only（前缀闭包）。
        比较：搬回 = (PCIe 积压 + n) × 单块搬运 × PCIe 繁忙度；重算 = Σ 边际重算 × GPU 繁忙度。重算更便宜就截断命中。"""
        i = next((k for k, b in enumerate(m) if not b.on_gpu and not b.loading), None)
        if i is None:
            return m
        n = len(m) - i
        c = self.cost
        backlog = len(self.copy.qd) + len(self.copy.qp)
        load = (backlog + n) * c.h2d_block_time() * max(self.pcie_util, 0.05)
        rec = sum(c.recompute_block_time(b.depth) for b in m[i:]) * max(self.gpu_util, 0.05)
        if rec < load:
            self.st["reload_skipped_blocks"] += n
            return m[:i]
        return m

    def admit(self, req, m, n_alloc):
        """获取命中 block 的引用、分配槽位、为 CPU 命中发起按需加载。
        返回待加载数；槽位不足时回滚并返回 -1（n_cached 只是可回收量的上界：
        正在预取的子 block 会暂时钉住 ref=0 的父 block）。"""
        st, bs = self.st, self.bs
        for b in m:                       # 先加引用，防止分配时把命中 block 淘汰掉
            if b.on_gpu and b.ref == 0:
                self.n_cached -= 1
            b.ref += 1
            self._refresh(b)
        if not self.allocate(n_alloc):
            for b in m:
                b.ref -= 1
                if b.on_gpu and b.ref == 0:
                    self.n_cached += 1
                    self._push(b)
                self._refresh(b)
            return -1
        req.load_epoch += 1
        if self.mt is not None:
            self.mt.on_admit(req, len(m), self.ever_computed)
        hit_g = hit_c = n_started = 0
        for b in m:
            if b.on_gpu:
                hit_g += bs
            else:
                if b.loading:
                    b.waiters.append((req, req.load_epoch))
                    self.copy.qd.append(b)   # 预取中的 block 提升为按需
                    if b.prefetched:
                        st["prefetch_late"] += 1
                else:
                    b.loading = True         # 占用刚分配的槽位
                    self._refresh(b)
                    n_started += 1
                    self._gpu_enter(b)
                    b.waiters.append((req, req.load_epoch))
                    self.copy.qd.append(b)
                hit_c += bs
            if b.prefetched:
                st["prefetch_used"] += 1
                b.prefetched = False
            b.hits += 1
            b.last_access = self.now
        req.blocks = [b.h for b in m]
        req.num_computed = len(m) * bs
        req.pending_loads = sum(1 for b in m if b.loading)
        req.private = n_alloc - n_started
        comp = req.known_len - req.num_computed
        st["hit_gpu_tokens"] += hit_g
        st["hit_cpu_tokens"] += hit_c
        st["prefill_tokens"] += comp
        req.admit_stats = (hit_g, hit_c, comp)
        return req.pending_loads

    def unadmit(self, req):
        """整组准入失败时回滚已准入的成员。"""
        self.release(req)
        if self.mt is not None:
            self.mt.on_unadmit(req)
        hit_g, hit_c, comp = req.admit_stats
        self.st["hit_gpu_tokens"] -= hit_g
        self.st["hit_cpu_tokens"] -= hit_c
        self.st["prefill_tokens"] -= comp
        req.num_computed = 0

    def register(self, req, i):
        """请求算完第 i 个满 block：登记到前缀缓存（若已存在则去重）。"""
        st = self.st
        h = req.hashes[i]
        if h in self.ever_computed:
            st["redundant_tokens"] += self.bs
        else:
            self.ever_computed.add(h)
        req.private -= 1
        if self.mt is not None and i >= req.acc_n:
            self.mt.on_create(h, i)
        b = self.blocks.get(h)
        if b is None:
            b = Block(h, req.hashes[i - 1] if i > 0 else None, i, self.now)
            self.blocks[h] = b
            b.on_gpu = True
            self._gpu_enter(b)
            mode = self._mode()
            if mode == "writethrough" or (mode == "selective_wt" and self._likely_reused(req, i)):
                self._enqueue_wt(b)
        elif b.on_gpu or b.loading:
            if b.on_gpu and b.ref == 0:
                self.n_cached -= 1
            self.free += 1                 # 重复计算：丢掉自己的副本
            st["dup_blocks"] += 1
        else:                              # 仅在 CPU 上：采用自己算出的槽位，直接是干净的
            b.on_gpu = True
            self._gpu_enter(b)
            if self._mode() == "exclusive":
                self._drop_cpu(b)
            else:
                self.cpu_lru.move_to_end(h)
        b.ref += 1
        b.last_access = self.now
        req.blocks.append(h)
        self._refresh(b)

    def release(self, req):
        for h in req.blocks:
            b = self.blocks[h]
            b.ref -= 1
            b.last_access = self.now
            if b.ref == 0:
                if b.on_gpu:
                    self.n_cached += 1
                    self._push(b)
                    mode = self._mode()
                    # 选择性写穿的第二条路：释放时已被复用过（命中 ≥1 次）的 block 才往下写
                    if mode == "flush_on_release" or (mode == "selective_wt" and b.hits > 0):
                        self._enqueue_wt(b)
                elif not b.loading and not b.on_cpu:
                    self._delete(b)
            self._refresh(b)
        self.free += req.private
        req.private = 0
        req.blocks = []
        req.pending_loads = 0
        req.load_epoch += 1               # 作废尚未完成的加载等待

    # ------------------------------------------------------------------ 预取
    def prefetch(self, m):
        for b in m:
            if b.on_gpu or b.loading:
                continue
            # 前缀闭包：父 block 必须已在 GPU（或加载中）
            p = self._parent(b)
            if p is not None and not (p.on_gpu or p.loading):
                return
            b.loading = True
            self._gpu_enter(b)          # 先占住父 block，防止下面挤干净块时把父 block 挤掉
            if self.free - self.wm <= 0:
                v = self._pick_victim(clean_only=True) if self.cfg.prefetch_evict_clean else None
                if v is None:
                    b.loading = False
                    self._gpu_leave(b)
                    self._refresh(b)
                    return
                self._evict(v)
            self.free -= 1
            b.prefetched = True
            self.copy.qp.append(b)
            self.st["prefetch_issued"] += 1

    # ------------------------------------------------------------------ 校验
    def check(self, active_reqs):
        on_gpu = sum(1 for b in self.blocks.values() if b.on_gpu or b.loading)
        priv = sum(r.private for r in active_reqs)
        assert self.free + on_gpu + priv == self.gpu_total, (self.free, on_gpu, priv, self.gpu_total)
        assert self.free >= 0
        refs = {}
        for r in active_reqs:
            for h in r.blocks:
                refs[h] = refs.get(h, 0) + 1
        cached = 0
        children = {}
        for h, b in self.blocks.items():
            assert b.ref == refs.get(h, 0), ("ref", h, b.ref, refs.get(h, 0))
            assert b.on_gpu or b.loading or b.on_cpu, "zombie block"
            assert not (b.on_gpu and b.loading)
            assert b.on_cpu == (h in self.cpu_lru)
            if b.on_gpu and b.ref == 0:
                cached += 1
            if b.ref > 0:
                assert b.on_gpu or b.loading, "referenced block not resident"
            if (b.on_gpu or b.loading) and b.parent is not None:
                p = self.blocks.get(b.parent)
                assert p is not None and (p.on_gpu or p.loading), "prefix closure broken"
                children[b.parent] = children.get(b.parent, 0) + 1
        assert cached == self.n_cached, (cached, self.n_cached)
        for h, b in self.blocks.items():
            assert b.gpu_children == children.get(h, 0), ("children", b.gpu_children, children.get(h, 0))
        assert len(self.cpu_lru) <= max(self.cpu_total, 0)
        if self.track:
            clean = {h for h, b in self.blocks.items() if b.on_gpu and b.ref == 0 and not b.loading and b.on_cpu}
            dirty = {h for h, b in self.blocks.items()
                     if b.on_gpu and b.ref == 0 and not b.loading and not b.on_cpu and not b.wt_pending}
            assert clean == self.clean_cached, ("clean", len(clean), len(self.clean_cached))
            assert dirty == set(self.dirty_cached), ("dirty", len(dirty), len(self.dirty_cached))
        assert self.n_wtp == sum(1 for b in self.blocks.values() if b.wt_pending), "n_wtp"
