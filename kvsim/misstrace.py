"""KV 前缀缓存的缺失分类（CPU 缓存 3C 模型的类比）。

每次准入时，请求可匹配前缀范围内的 block 被"访问"一次；命中 = 实际匹配到的最长前缀。
未命中的 block 按原因分四类：
  compulsory  首次：这个 block 以前从未被访问或算出过 —— 缓存再大也没用
  concurrent  并发重复：以前被别的请求准入过，但那边还没算完（尚未登记），只好再算一遍
  capacity    容量：以前算出过；即使用最优离线替换（Belady/OPT）也会缺失
  policy      策略/放置：以前算出过，OPT 在同样容量下能命中 —— 理论上可由更好的淘汰/分层/写策略消除

OPT 用两个容量各回放一次：
  * 乐观 cap_hi = GPU + CPU 全部槽位 → miss_policy 是"可由策略消除部分"的上界；
  * 保守 cap_lo = 扣除运行中请求平均占住的 GPU 槽位，包含式分层按重复存储折算 → miss_policy_lo 是下界。
  miss_capacity 按乐观容量计（= 真正只能靠扩容/压缩解决的部分的下界）。
  * 允许旁路（新 block 的下次使用最远时不放入缓存），这是有旁路时的最优替换。
  * 前缀闭包自动满足：子 block 的下次使用不早于父 block，同时以深度打破平局（先淘汰更深的）。
"""
import heapq

INF = 1 << 62


class MissTrace:
    def __init__(self, bs):
        self.bs = bs
        self.events = []        # ("A", hashes, n, n_hit, reuse_idx) | ("C", hash, depth)
        self.accessed = set()   # 曾在准入时被访问过的 block
        self.n = {"compulsory": 0, "concurrent": 0, "acc": 0, "hit": 0}

    # ------------------------------------------------------------------ 记录
    def on_admit(self, req, n_hit, ever_computed):
        hs = req.hashes
        n = max(n_hit, (req.known_len - 1) // self.bs)
        added, reuse, comp, conc = [], [], 0, 0
        for i in range(n_hit, n):
            h = hs[i]
            if h in ever_computed:
                reuse.append(i)
            elif h in self.accessed:
                conc += 1
            else:
                comp += 1
        self.n["compulsory"] += comp
        self.n["concurrent"] += conc
        for i in range(n):
            h = hs[i]
            if h not in self.accessed:
                self.accessed.add(h)
                added.append(h)
        self.n["acc"] += n
        self.n["hit"] += n_hit
        ev = ("A", hs, n, n_hit, reuse, added, req.rid, comp, conc)
        self.events.append(ev)
        req.acc_n = n

    def on_unadmit(self, req):
        """整组准入失败回滚：撤销该请求最近一次的访问记录。"""
        for k in range(len(self.events) - 1, -1, -1):
            ev = self.events[k]
            if ev[0] == "A" and ev[6] == req.rid:
                _, hs, n, n_hit, reuse, added, _, comp, conc = ev
                del self.events[k]
                self.accessed.difference_update(added)
                self.n["acc"] -= n
                self.n["hit"] -= n_hit
                self.n["compulsory"] -= comp
                self.n["concurrent"] -= conc
                req.acc_n = 0
                return

    def on_create(self, h, depth):
        """请求在可匹配范围之外算出的新 block（decode 输出、prompt 尾部）：OPT 里也要放入缓存。"""
        self.events.append(("C", h, depth))

    # ------------------------------------------------------------------ OPT 回放 + 分类
    def classify(self, cap_hi, cap_lo=None):
        acc = max(self.n["acc"], 1)
        pol_hi, opt_hi = self._opt(cap_hi)
        pol_lo, opt_lo = self._opt(cap_lo) if cap_lo is not None and cap_lo != cap_hi else (pol_hi, opt_hi)
        n_reuse = sum(len(ev[4]) for ev in self.events if ev[0] == "A")
        return {
            "acc_blocks": self.n["acc"],
            "blk_hit_frac": self.n["hit"] / acc,
            "miss_compulsory": self.n["compulsory"] / acc,
            "miss_concurrent": self.n["concurrent"] / acc,
            "miss_capacity": (n_reuse - pol_hi) / acc,
            "miss_policy": pol_hi / acc,
            "miss_policy_lo": pol_lo / acc,
            "opt_hit_frac": opt_hi / acc,
            "opt_hit_frac_lo": opt_lo / acc,
            "inf_hit_frac": 1.0 - (self.n["compulsory"] + self.n["concurrent"]) / acc,
            "opt_cap_lo_frac": (cap_lo if cap_lo is not None else cap_hi) / max(cap_hi, 1),
        }

    def _opt(self, cap_blocks):
        """Belady 回放：返回（实际"复用缺失"中 OPT 能命中的 block 数，OPT 总命中 block 数）。"""
        evs = self.events
        flat = []
        for ev in evs:
            if ev[0] == "A":
                flat.extend(ev[1][:ev[2]])
            else:
                flat.append(ev[1])
        nxt = [INF] * len(flat)
        last = {}
        for j in range(len(flat) - 1, -1, -1):
            h = flat[j]
            nxt[j] = last.get(h, INF)
            last[h] = j
        cache = {}          # h -> (next_use, depth)
        heap = []           # (-next_use, -depth, h)：堆顶 = 最远再用者（惰性删除）

        def put(h, nu, d):
            if h in cache:
                cache[h] = (nu, d)
                heapq.heappush(heap, (-nu, -d, h))
                return
            if len(cache) >= cap_blocks:
                while heap:
                    a, b, vh = heap[0]
                    if cache.get(vh) == (-a, -b):
                        break
                    heapq.heappop(heap)
                if not heap or (-heap[0][0], -heap[0][1]) <= (nu, d):
                    return              # 旁路：新 block 才是最远再用者
                vh = heapq.heappop(heap)[2]
                del cache[vh]
            cache[h] = (nu, d)
            heapq.heappush(heap, (-nu, -d, h))

        j = 0
        pol = opt_hit = 0
        for ev in evs:
            if ev[0] == "C":
                put(ev[1], nxt[j], ev[2])
                j += 1
                continue
            n, reuse = ev[2], ev[4]
            k, prefix = 0, True
            for i in range(n):
                h = flat[j + i]
                if prefix and h in cache:
                    k += 1
                else:
                    prefix = False
                put(h, nxt[j + i], i)
            j += n
            # OPT 回放里 block 在访问时就算"已存在"（计算瞬间完成），会命中并发重复的 block；
            # 只把"当时已算出过"的 block（实际命中 + 复用缺失）计入 OPT 命中，保证 OPT ≤ 无限缓存。
            p = sum(1 for i in reuse if i < k)
            pol += p
            opt_hit += min(k, ev[3]) + p
        return pol, opt_hit
