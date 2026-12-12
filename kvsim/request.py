"""请求与请求组。"""

WAITING, LOADING, PREFILL, DECODE, FORK_WAIT, PREFIX_WAIT, DONE = (
    "WAITING", "LOADING", "PREFILL", "DECODE", "FORK_WAIT", "PREFIX_WAIT", "DONE")


class Gang:
    __slots__ = ("gid", "members", "arrival", "finish_time", "n_done", "leader", "demoted")

    def __init__(self, gid, arrival):
        self.gid = gid
        self.members = []
        self.arrival = arrival
        self.finish_time = None
        self.n_done = 0
        self.leader = None
        self.demoted = None   # 过载降级的时间（降级后按此时间重新排队）；None = 未降级


class Request:
    __slots__ = (
        "rid", "arrival", "prompt_len", "max_new", "hashes", "tag", "session", "gang",
        "state", "num_computed", "generated", "private", "blocks", "pending_loads",
        "load_epoch", "first_token_time", "last_token_time", "finish_time",
        "admit_time", "load_wait", "n_preempt", "tbt", "admit_stats", "first_admit", "demoted", "prio", "acc_n",
    )

    def __init__(self, rid, arrival, prompt_len, max_new, hashes, tag="", session=None, gang=None):
        self.rid = rid
        self.arrival = arrival
        self.prompt_len = prompt_len
        self.max_new = max_new
        # hashes: 整条序列(prompt+全部输出)的满 block 链式哈希；可能与同会话的后续轮次共享同一个 list
        self.hashes = hashes
        self.tag = tag
        self.session = session
        self.gang = gang
        self.state = WAITING
        self.num_computed = 0   # 已有 KV 的 token 数
        self.generated = 0      # 已输出 token 数
        self.private = 0        # 持有但未注册为共享 block 的 GPU 槽位数
        self.blocks = []        # 已引用的共享 block 哈希（按序）
        self.pending_loads = 0
        self.load_epoch = 0
        self.first_token_time = None
        self.last_token_time = None
        self.finish_time = None
        self.admit_time = None
        self.load_wait = 0.0
        self.n_preempt = 0
        self.tbt = []
        self.admit_stats = (0, 0, 0)
        self.first_admit = None   # 第一次被准入的时间（排队时间 = first_admit - arrival）
        self.demoted = None       # 过载降级：从未准入且等待超时 → 以降级时刻重新排到队尾（只降一次，保证最终被服务）
        self.acc_n = 0            # 缺失分类：最近一次准入时访问的 block 数（之后登记的 block 记为"新建"）
        self.prio = None          # 依赖图请求（join）继承整组的起始时间，用于关键路径优先

    def mark_admit(self, t):
        self.admit_time = t
        if self.first_admit is None:
            self.first_admit = t

    @property
    def known_len(self) -> int:
        """当前已知(需要有 KV)的 token 数：prompt + 已生成。"""
        return self.prompt_len + self.generated
