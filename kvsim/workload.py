"""负载生成：多轮对话 / 共享前缀(含一次性长文档) / 并行采样组 / 混合。

token 只用于生成链式哈希；同一会话各轮共享一个只追加的哈希 list，节省内存。
"""
import random

from .request import Gang, Request


class SeqBuilder:
    __slots__ = ("bs", "hashes", "tail", "length")

    def __init__(self, bs, hashes=None, tail=None, length=0):
        self.bs = bs
        self.hashes = hashes if hashes is not None else []
        self.tail = tail if tail is not None else []
        self.length = length

    def copy(self):
        return SeqBuilder(self.bs, list(self.hashes), list(self.tail), self.length)

    def extend(self, rng, n):
        self.length += n
        tail, bs, hs = self.tail, self.bs, self.hashes
        tail.extend(rng.getrandbits(31) for _ in range(n))
        while len(tail) >= bs:
            hs.append(hash((hs[-1] if hs else 0, tuple(tail[:bs]))))
            del tail[:bs]


class _Counter:
    def __init__(self):
        self.v = 0

    def next(self):
        self.v += 1
        return self.v


class Workload:
    name = "base"

    def __init__(self, bs, seed=0, counter=None):
        self.bs = bs
        self.rng = random.Random(seed)
        self.ids = counter or _Counter()

    def _rand(self, lo_hi):
        lo, hi = lo_hi
        return self.rng.randint(lo, hi)

    def _poisson_times(self, n, rate, t0=0.0):
        t, out = t0, []
        for _ in range(n):
            t += self.rng.expovariate(rate)
            out.append(t)
        return out

    def initial(self):
        raise NotImplementedError

    def on_finish(self, req, t):
        return []


class MultiTurn(Workload):
    """多轮对话：每轮 prompt = 全部历史 + 新输入；轮间有思考时间。考验 CPU 层 / 写策略 / 预取。"""
    name = "multiturn"

    def __init__(self, bs, seed=0, counter=None, n_sessions=300, rate=1.0, turns=(3, 10),
                 sys_len=300, user_len=(50, 400), out_len=(50, 400), think=10.0):
        super().__init__(bs, seed, counter)
        self.kw = dict(n_sessions=n_sessions, rate=rate, turns=turns, sys_len=sys_len,
                       user_len=user_len, out_len=out_len, think=think)
        self.sys = SeqBuilder(bs)
        self.sys.extend(self.rng, sys_len)

    def _turn(self, sess, arrival):
        b = sess["b"]
        b.extend(self.rng, self._rand(self.kw["user_len"]))
        prompt = b.length
        out = self._rand(self.kw["out_len"])
        b.extend(self.rng, out)
        sess["left"] -= 1
        return Request(self.ids.next(), arrival, prompt, out, b.hashes, tag=self.name, session=sess)

    def initial(self):
        reqs = []
        for t in self._poisson_times(self.kw["n_sessions"], self.kw["rate"]):
            sess = {"b": self.sys.copy(), "left": self._rand(self.kw["turns"])}
            reqs.append(self._turn(sess, t))
        return reqs

    def on_finish(self, req, t):
        if req.session["left"] > 0:
            return [self._turn(req.session, t + self.rng.expovariate(1 / self.kw["think"]))]
        return []


class SharedPrefix(Workload):
    """少量热点长系统提示(Zipf) + 一次性长文档(扫描流量)。考验淘汰策略。"""
    name = "shared"

    def __init__(self, bs, seed=0, counter=None, n_reqs=2000, rate=8.0, n_prefix=20,
                 prefix_len=(1000, 4000), zipf=1.1, q_len=(30, 200), out_len=(30, 200),
                 scan_frac=0.2, scan_len=(2000, 6000)):
        super().__init__(bs, seed, counter)
        self.kw = dict(n_reqs=n_reqs, rate=rate, q_len=q_len, out_len=out_len,
                       scan_frac=scan_frac, scan_len=scan_len)
        self.prefixes = []
        for _ in range(n_prefix):
            b = SeqBuilder(bs)
            b.extend(self.rng, self._rand(prefix_len))
            self.prefixes.append(b)
        self.weights = [1 / (i + 1) ** zipf for i in range(n_prefix)]

    def initial(self):
        reqs = []
        for t in self._poisson_times(self.kw["n_reqs"], self.kw["rate"]):
            if self.rng.random() < self.kw["scan_frac"]:
                b, tag = SeqBuilder(self.bs), "scan"
                b.extend(self.rng, self._rand(self.kw["scan_len"]))
            else:
                b = self.rng.choices(self.prefixes, self.weights)[0].copy()
                b.extend(self.rng, self._rand(self.kw["q_len"]))
                tag = "hot"
            prompt = b.length
            out = self._rand(self.kw["out_len"])
            b.extend(self.rng, out)
            reqs.append(Request(self.ids.next(), t, prompt, out, b.hashes, tag=self.name + ":" + tag))
        return reqs


class ParallelSampling(Workload):
    """并行采样组：n 个成员共享 prompt，输出长度差异大；组完成 = 最后一个成员完成。考验组调度。"""
    name = "gang"

    def __init__(self, bs, seed=0, counter=None, n_groups=150, rate=0.5, n=8,
                 prompt_len=(500, 3000), out_len=(50, 1000)):
        super().__init__(bs, seed, counter)
        self.kw = dict(n_groups=n_groups, rate=rate, n=n, prompt_len=prompt_len, out_len=out_len)

    def initial(self):
        reqs = []
        for gi, t in enumerate(self._poisson_times(self.kw["n_groups"], self.kw["rate"])):
            g = Gang(gi, t)
            base = SeqBuilder(self.bs)
            base.extend(self.rng, self._rand(self.kw["prompt_len"]))
            for _ in range(self.kw["n"]):
                b = base.copy()
                out = max(2, self._rand(self.kw["out_len"]))
                b.extend(self.rng, out)
                r = Request(self.ids.next(), t, base.length, out, b.hashes, tag=self.name, gang=g)
                g.members.append(r)
                reqs.append(r)
        return reqs


class Mixed(Workload):
    name = "mixed"

    def __init__(self, bs, seed=0, scale=0.5, rate_mult=1.0, count_mult=1.0):
        """scale：请求数量与速率同时缩放；rate_mult：只缩放到达速率；count_mult：只缩放请求数量。
        负载扫描时 rate_mult = count_mult = m → 到达窗口长度不变、并发量随 m 增长（开放系统）。"""
        super().__init__(bs, seed)
        c = self.ids
        r, n = scale * rate_mult, scale * count_mult
        self.parts = {
            "multiturn": MultiTurn(bs, seed + 1, c, n_sessions=max(1, int(300 * n)), rate=1.0 * r),
            "shared": SharedPrefix(bs, seed + 2, c, n_reqs=max(1, int(2000 * n)), rate=8.0 * r),
            "gang": ParallelSampling(bs, seed + 3, c, n_groups=max(1, int(150 * n)), rate=0.5 * r),
        }

    def initial(self):
        return [r for w in self.parts.values() for r in w.initial()]

    def on_finish(self, req, t):
        return self.parts[req.tag.split(":")[0]].on_finish(req, t)


class LongContext(MultiTurn):
    """长上下文多轮对话（文档问答 / 代码助手）：历史长、每轮新增少 → 每轮"搬回"量大、计算量小。
    用于构造加载等待处在关键路径上的场景（F4 预取）。"""
    name = "longctx"

    def __init__(self, bs, seed=0, counter=None, n_sessions=150, rate=0.2, turns=(3, 8),
                 sys_len=2000, user_len=(500, 4000), out_len=(50, 300), think=10.0):
        super().__init__(bs, seed, counter, n_sessions=n_sessions, rate=rate, turns=turns,
                         sys_len=sys_len, user_len=user_len, out_len=out_len, think=think)


class TreeOfThought(Workload):
    """依赖图负载（tree-of-thought / map-reduce）：k 个分支共享 prompt 并行生成（fork），
    全部完成后发出一个 join 请求，其 prompt = prompt + 全部分支输出 + 汇总指令（join）。
    join 与第 1 个分支共享前缀。整组完成时间 = join 完成 − 组到达（关键路径）。"""
    name = "tot"

    def __init__(self, bs, seed=0, counter=None, n_groups=150, rate=0.5, k=4,
                 prompt_len=(500, 2000), branch_out=(100, 600), join_extra=(50, 200), join_out=(100, 400)):
        super().__init__(bs, seed, counter)
        self.kw = dict(n_groups=n_groups, rate=rate, k=k, prompt_len=prompt_len, branch_out=branch_out,
                       join_extra=join_extra, join_out=join_out)

    def initial(self):
        reqs = []
        for gi, t in enumerate(self._poisson_times(self.kw["n_groups"], self.kw["rate"])):
            g = Gang(gi, t)
            base = SeqBuilder(self.bs)
            base.extend(self.rng, self._rand(self.kw["prompt_len"]))
            sess = {"root": t, "left_branches": self.kw["k"], "first": None, "outs": [], "join": None}
            for j in range(self.kw["k"]):
                b = base.copy()
                out = max(2, self._rand(self.kw["branch_out"]))
                b.extend(self.rng, out)
                if j == 0:
                    sess["first"] = b
                sess["outs"].append(out)
                r = Request(self.ids.next(), t, base.length, out, b.hashes, tag=self.name + ":branch",
                            session=sess, gang=g)
                g.members.append(r)
                reqs.append(r)
        return reqs

    def on_finish(self, req, t):
        sess = req.session
        if sess["join"] is not None or req.tag != self.name + ":branch":
            return []
        sess["left_branches"] -= 1
        if sess["left_branches"] > 0:
            return []
        b = sess["first"].copy()                      # 共享 prompt + 分支 1 的输出
        b.extend(self.rng, sum(sess["outs"][1:]) + self._rand(self.kw["join_extra"]))
        prompt = b.length
        out = self._rand(self.kw["join_out"])
        b.extend(self.rng, out)
        r = Request(self.ids.next(), t, prompt, out, b.hashes, tag=self.name + ":join", session=sess)
        r.prio = sess["root"]
        sess["join"] = r
        return [r]


class Agent(MultiTurn):
    """agent / 工具调用负载（第四轮 D 线，KV 是瓶颈的场景）：
    少数几种 agent 的长系统提示 + 工具说明（Zipf 共享）；每个会话多轮，每轮 = 工具返回的长观察 + 短输出（工具调用），
    轮间间隔主要是工具执行时间（短），偶尔等用户（长）。上下文一路增长到 max_ctx 为止 →
    单个会话的 KV 就有几万 token，GPU 只装得下少数几个会话的历史。"""
    name = "agent"

    def __init__(self, bs, seed=0, counter=None, n_sessions=200, rate=0.2, turns=(5, 20), n_agents=4,
                 sys_len=(4000, 8000), zipf=1.0, user_len=(300, 3000), out_len=(30, 200),
                 tool_think=3.0, user_think=30.0, user_frac=0.2, max_ctx=32000):
        Workload.__init__(self, bs, seed, counter)
        self.kw = dict(n_sessions=n_sessions, rate=rate, turns=turns, user_len=user_len, out_len=out_len,
                       tool_think=tool_think, user_think=user_think, user_frac=user_frac, max_ctx=max_ctx)
        self.sys = []
        for _ in range(n_agents):
            b = SeqBuilder(bs)
            b.extend(self.rng, self._rand(sys_len))
            self.sys.append(b)
        self.weights = [1 / (i + 1) ** zipf for i in range(n_agents)]

    def initial(self):
        reqs = []
        for t in self._poisson_times(self.kw["n_sessions"], self.kw["rate"]):
            sess = {"b": self.rng.choices(self.sys, self.weights)[0].copy(), "left": self._rand(self.kw["turns"])}
            reqs.append(self._turn(sess, t))
        return reqs

    def _turn(self, sess, arrival):
        r = super()._turn(sess, arrival)
        lo = self.kw["user_len"][1] + self.kw["out_len"][1]
        if sess["b"].length + lo > self.kw["max_ctx"]:
            sess["left"] = 0                      # 再来一轮会超过上下文上限：本轮是最后一轮
        return r

    def on_finish(self, req, t):
        if req.session["left"] <= 0:
            return []
        k = self.kw
        think = k["user_think"] if self.rng.random() < k["user_frac"] else k["tool_think"]
        return [self._turn(req.session, t + self.rng.expovariate(1 / think))]


WORKLOADS = {"multiturn": MultiTurn, "shared": SharedPrefix, "gang": ParallelSampling, "mixed": Mixed,
             "longctx": LongContext, "tot": TreeOfThought,
             "agent": Agent}
