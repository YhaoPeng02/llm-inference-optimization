"""Admission order for waiting requests (V4-1, doc §2.1 "LPT / work stealing"), no vLLM imports.

The doc's CPU archetype is LPT (longest processing time first): it minimises *makespan* of a fixed
batch of jobs. Online serving is judged on per-request tail latency (P99 TTFT), where the classic
answer is the opposite, SJF/SRPT. Both are tested, on the cost the GPU actually pays for a new
request: its *uncached* prompt tokens (prompt minus the prefix already in the KV cache).

order_slots() returns the new order of the reorderable slots:
  policy 'fcfs' : unchanged
  policy 'sjf'  : fewest uncached tokens first
  policy 'lpt'  : most uncached tokens first
Requests that have waited longer than age_s go first, in arrival order (anti-starvation, the
"aging" half of SRPT+aging); ties keep arrival order.
"""


def order_slots(slots, miss_tokens, waited_s, policy, age_s):
    """slots: indices in arrival order; miss_tokens/waited_s: dicts slot -> value."""
    if policy not in ('sjf', 'lpt'):
        return list(slots)
    sign = 1 if policy == 'sjf' else -1

    def key(i):
        if waited_s[i] >= age_s:
            return (0, 0, i)
        return (1, sign * miss_tokens[i], i)
    return sorted(slots, key=key)
