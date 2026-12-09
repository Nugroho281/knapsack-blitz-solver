"""0/1 Knapsack Blitz -- exact solver, optimized for least CPU time.

Reads the batch from /input/<id>.in (the only file in /input), writes one
answer per case to /output/<id>.out. Pure stdlib, Python 3.13.

Method selection per case (every case meets >=1 of the four bounds):
  * all usable items fit            -> sum of values (O(n))
  * tiny capacity (W <= 4096)       -> drop to the top floor(W/w) values per
                                       weight first (exact: at most floor(W/w)
                                       items of one weight can ever fit)
  * n <= 12                         -> meet-in-the-middle (packed ints)
  * n <= 30                         -> Pareto frontier (cap 800), else MITM
  * n*W <= 2,000,000                -> Pareto frontier (cap 2000), else DP
                                       over capacities
  * n*total-value <= 2,000,000      -> DP over values, grouped by value with
                                       a divide-and-conquer min-plus
                                       transition (exact; monotone opt)
  * otherwise                       -> Pareto frontier (cap 2000)

Pareto frontier: dominance-pruned (weight, value) pairs, one pair per weight
(max value only), values strictly increasing with weight. Per item the old
frontier and the shifted pairs are both weight-sorted, so sorted() merges
them in C (Timsort detects the two sorted runs); a single Python pass then
prunes dominated pairs. For small capacities (W <= 4096) items are processed
heaviest-first (then highest value): a heavy item can only extend the few
light frontier pairs, so the frontier stays small through the expensive
early steps and total merge work nearly halves on practice data. The
ordering is NOT used for large W: there the intermediate frontier can
overshoot the cap (even though the final frontier fits) and force the slow
DP fallback. Processing order never affects exactness -- every order yields
the same Pareto frontier and optimum.
"""
import os
from bisect import bisect_right
from operator import itemgetter

_BIG = 1 << 62
_IG0 = itemgetter(0)
_IG1 = itemgetter(1)


def solve_frontier(items, W, cap):
    """Pareto-frontier solver. Returns the optimum, or None if the frontier
    grows past cap (caller falls back to another exact method).

    Items are processed heaviest-first (ties: highest value first) via one
    C-level tuple sort, but only for W <= 4096: for large W the intermediate
    frontier can overshoot the cap and force the slow DP fallback, so input
    order is kept there. The frontier itself is built with sorted() (C merge
    of the two sorted runs) plus a single pruning pass seeded with the first
    merged pair, so the per-iteration overhead stays minimal.
    """
    # Heaviest first (small W only): only the lightest frontier pairs can
    # still take a heavy item, so the frontier stays small while the most
    # work happens. See module docstring for why large W keeps input order.
    if W <= 4096:
        items = sorted(items, reverse=True)
    fr = [(0, 0)]
    for w, v in items:
        if w > W or v == 0:
            continue
        # only frontier pairs light enough to still take this item
        k = bisect_right(fr, (W - w, _BIG))
        if k == 0:
            continue
        new = [(pw + w, pv + v) for pw, pv in fr[:k]]
        fr += new
        merged = sorted(fr)
        # prune: per weight keep only the max value; keep a pair only if its
        # value beats every value at a strictly smaller weight
        it = iter(merged)
        cur_w, cur_v = next(it)
        best = -1
        pr = []
        ap = pr.append
        for pw, pv in it:
            if pw != cur_w:
                if cur_v > best:
                    best = cur_v
                    ap((cur_w, cur_v))
                cur_w = pw
                cur_v = pv
            elif pv > cur_v:
                cur_v = pv
        if cur_v > best:
            ap((cur_w, cur_v))
        fr = pr
        if len(fr) > cap:
            return None
    return fr[-1][1] if fr else 0


def solve_dpcap(items, W):
    """DP over capacities, one descending pass per item."""
    dp = [0] * (W + 1)
    for w, v in items:
        if w > W or v == 0:
            continue
        for c in range(W, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return dp[W]


def _group_transition_dc(dp, V, v, pref, k):
    """newdp[c] = min over t=0..min(k, c//v) of dp[c-t*v] + pref[t],
    where pref[t] is the weight of the t lightest items of value v.
    Min-plus convolution with a convex pref: the argmin is monotone, so a
    divide-and-conquer scan over the previous-state index is exact.
    Split by remainder mod v; per class the states are c = r + m*v."""
    newdp = [_BIG] * (V + 1)
    for r in range(v):
        M = (V - r) // v + 1
        if M <= 0:
            continue
        A = [dp[r + j * v] for j in range(M)]
        B = [_BIG] * M
        stack = [(0, M - 1, 0, M - 1)]
        while stack:
            lo, hi, jlo, jhi = stack.pop()
            if lo > hi:
                continue
            mid = (lo + hi) // 2
            best = 1 << 63
            bj = jlo
            a = mid - k
            if a < jlo:
                a = jlo
            b = mid
            if b > jhi:
                b = jhi
            for j in range(a, b + 1):
                val = A[j] + pref[mid - j]
                if val < best:
                    best = val
                    bj = j
            B[mid] = best
            stack.append((mid + 1, hi, bj, jhi))
            stack.append((lo, mid - 1, jlo, bj))
        for m in range(M):
            newdp[r + m * v] = B[m]
    return newdp


def solve_dpval(items, W, V):
    """DP over values: dp[x] = min weight achieving total value x.
    Items sharing one value are handled as a group (the t lightest of the
    group are always the best way to gain t*v value); groups of >=32 items
    use the divide-and-conquer transition, small groups the plain loop."""
    INF = _BIG
    dp = [INF] * (V + 1)
    dp[0] = 0
    groups = {}
    for w, v in items:
        if w > W or v == 0:
            continue
        g = groups.get(v)
        if g is None:
            groups[v] = [w]
        else:
            g.append(w)
    for v, ws in groups.items():
        if len(ws) < 32:
            for w in ws:
                for c in range(V, v - 1, -1):
                    nw = dp[c - v] + w
                    if nw < dp[c]:
                        dp[c] = nw
        else:
            ws.sort()
            pref = [0]
            for w in ws:
                pref.append(pref[-1] + w)
            dp = _group_transition_dc(dp, V, v, pref, len(ws))
    best = 0
    for val, wmin in enumerate(dp):
        if wmin <= W:
            best = val
    return best


def solve_mitm_pruned(items, W):
    """Meet-in-the-middle for n <= 30. Subsets packed into one int
    (weight << 36 | value; total value < 2**36 for n <= 30). Subsets that
    already exceed W are dropped while enumerating."""
    n = len(items)
    h = n // 2
    SH = 36
    MASK = (1 << SH) - 1

    def enum(part):
        subs = [0]
        for w, v in part:
            add = (w << SH) | v
            subs += [s + add for s in subs if (s >> SH) + w <= W]
        return subs

    L = enum(items[:h])
    R = sorted(enum(items[h:]))
    rw = []
    rv = []
    best = -1
    for s in R:
        v = s & MASK
        if v > best:
            rw.append(s >> SH)
            rv.append(v)
            best = v
    ans = 0
    for s in L:
        j = bisect_right(rw, W - (s >> SH)) - 1
        if j >= 0:
            t = (s & MASK) + rv[j]
            if t > ans:
                ans = t
    return ans


def bucket_reduce(items, W):
    """Exact reduction for small W: for each weight w keep only the
    floor(W/w) highest-value items (at most that many of weight w fit)."""
    buckets = {}
    for w, v in items:
        b = buckets.get(w)
        if b is None:
            buckets[w] = [v]
        else:
            b.append(v)
    out = []
    for w, vs in buckets.items():
        k = W // w
        if len(vs) > k:
            vs.sort(reverse=True)
            vs = vs[:k]
        for v in vs:
            out.append((w, v))
    return out


def solve_case(items, W, tw, tv):
    n = len(items)
    if n == 0 or W == 0:
        return 0
    if tw <= W:
        return tv
    if W <= 4096:
        items = bucket_reduce(items, W)
        n = len(items)
        tv = sum(map(_IG1, items))
    if n <= 12:
        return solve_mitm_pruned(items, W)
    if n <= 30:
        r = solve_frontier(items, W, 800)
        if r is not None:
            return r
        return solve_mitm_pruned(items, W)
    if n * W <= 2000000:
        r = solve_frontier(items, W, 2000)
        if r is not None:
            return r
        return solve_dpcap(items, W)
    if n * tv <= 2000000:
        return solve_dpval(items, W, tv)
    r = solve_frontier(items, W, 2000)
    if r is not None:
        return r
    return solve_dpcap(items, W)


def main():
    names = os.listdir("/input")
    name = None
    for n in names:
        if n.endswith(".in"):
            name = n
            break
    if name is None:
        name = names[0]
    oid = name[:-3] if name.endswith(".in") else name
    with open(os.path.join("/input", name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    i = 0
    T = nums[0]
    i = 1
    out = []
    for _ in range(T):
        N = nums[i]
        W = nums[i + 1]
        i += 2
        base = i
        items = [(nums[j], nums[j + 1]) for j in range(base, base + 2 * N, 2)
                 if nums[j] <= W and nums[j + 1] != 0]
        i = base + 2 * N
        tw = sum(map(_IG0, items))
        tv = sum(map(_IG1, items))
        out.append(str(solve_case(items, W, tw, tv)))
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", oid + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
