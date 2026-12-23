"""The one-pass engine.

A rule (a, b) opens when the signal goes above a and closes when it falls below b, with b <= a.
At any moment the rules that are holding form a staircase: for each exit b, all entries below some
height H(b) are holding, and H never rises as b grows. A new signal value u closes every rule with
b > u and opens every rule with a < u. Both changes are a few rectangles, and each rectangle is
four additions to a table. Summing the table at the end gives every rule's result.

The staircase is stored as a stack of steps (start, height), widest exits last.
Table entries hold [profit, sum of squared bar profits, trades, bars held].
"""
import numpy as np
from numba import njit, prange

OUT = 1 << 40        # height of a step whose rules were stopped out and wait for the signal to fall below their exit


@njit(cache=True, inline="always")
def _rect(d, b0, b1, a0, a1, w0, w1, w2, w3):
    if b0 >= b1 or a0 >= a1:
        return
    p = d[b0, a0]; q = d[b1, a0]; r = d[b0, a1]; s = d[b1, a1]
    p[0] += w0; p[1] += w1; p[2] += w2; p[3] += w3
    q[0] -= w0; q[1] -= w1; q[2] -= w2; q[3] -= w3
    r[0] -= w0; r[1] -= w1; r[2] -= w2; r[3] -= w3
    s[0] += w0; s[1] += w1; s[2] += w2; s[3] += w3


@njit(cache=True)
def _close(st, n, ib, nb, out):
    """Close every rule with exit index >= ib. Returns (steps left, rectangles closed)."""
    k = 0
    end = nb
    while n and st[n - 1, 0] >= ib:
        if 0 < st[n - 1, 1] < OUT:
            out[k, 0] = st[n - 1, 0]; out[k, 1] = end; out[k, 2] = 0; out[k, 3] = st[n - 1, 1]
            k += 1
        end = st[n - 1, 0]
        n -= 1
    if n and ib < end and 0 < st[n - 1, 1] < OUT:
        out[k, 0] = ib; out[k, 1] = end; out[k, 2] = 0; out[k, 3] = st[n - 1, 1]
        k += 1
    if ib < nb and (n == 0 or st[n - 1, 1] > 0):
        st[n, 0] = ib; st[n, 1] = 0
        n += 1
    return n, k


@njit(cache=True)
def _open(st, n, ib, ia, out):
    """Open every rule with exit index < ib and entry index < ia. Returns (steps, rectangles opened)."""
    k = 0
    if ib <= 0 or ia <= 0:
        return n, k
    tail = n > 0 and st[n - 1, 0] >= ib          # the closed step on the right stays as it is
    if tail:
        t0 = st[n - 1, 0]
        n -= 1
    end = ib
    first = -1
    while n and st[n - 1, 1] < ia:
        first = st[n - 1, 0]
        out[k, 0] = first; out[k, 1] = end; out[k, 2] = st[n - 1, 1]; out[k, 3] = ia
        k += 1
        end = first
        n -= 1
    if first >= 0:
        st[n, 0] = first; st[n, 1] = ia
        n += 1
    if tail:
        st[n, 0] = t0; st[n, 1] = 0
        n += 1
    return n, k


@njit(cache=True)
def _stop(st, n, ib, out, k):
    """The signal is past the stop: close every rule with exit index < ib and keep it out until its exit is reached."""
    if ib <= 0:
        return n, k
    tail = n > 0 and st[n - 1, 0] >= ib
    if tail:
        t0 = st[n - 1, 0]
        n -= 1
    end = ib
    while n:
        if 0 < st[n - 1, 1] < OUT:
            out[k, 0] = st[n - 1, 0]; out[k, 1] = end; out[k, 2] = 0; out[k, 3] = st[n - 1, 1]
            k += 1
        end = st[n - 1, 0]
        n -= 1
    st[0, 0] = 0; st[0, 1] = OUT
    n = 1
    if tail:
        st[n, 0] = t0; st[n, 1] = 0
        n += 1
    return n, k


@njit(cache=True, inline="always")
def _below(g, i, x):
    """Number of grid values < x. Looks near the last answer first, then by halving."""
    m = g.shape[0]
    for _ in range(6):
        if i < m and g[i] < x:
            i += 1
        elif i > 0 and g[i - 1] >= x:
            i -= 1
        else:
            return i
    return np.searchsorted(g, x, "left")


@njit(cache=True, inline="always")
def _upto(g, i, x):
    """Number of grid values <= x."""
    m = g.shape[0]
    for _ in range(6):
        if i < m and g[i] <= x:
            i += 1
        elif i > 0 and g[i - 1] > x:
            i -= 1
        else:
            return i
    return np.searchsorted(g, x, "right")


@njit(cache=True)
def grid_pass(s, p, c, A, B, upper, lower, stop, edges, d):
    """One pass over the bars. upper/lower: position of each leg (+1, -1, or 0 for off).
    edges: first bar of each fold plus n. d: zeros, shape (folds, len(B)+1, len(A)+1, 4)."""
    n = s.shape[0]; na = A.shape[0]; nb = B.shape[0]
    st = np.zeros((2, nb + 3, 2), np.int64); m = np.array([1, 1])       # one flat step per leg
    ro = np.empty((2, nb + 3, 4), np.int64); rc = np.empty((2, nb + 3, 4), np.int64)
    ia = np.zeros(2, np.int64); ib = np.zeros(2, np.int64); fresh = np.array([True, True])
    ko = np.zeros(2, np.int64); kc = np.zeros(2, np.int64)
    sign = np.array([upper, lower], np.float64)
    r2 = 0.0; fold = 0
    for t in range(n):
        if t:
            r2 += (p[t] - p[t - 1]) ** 2
        if t == edges[fold + 1]:                       # hand open positions to the next fold at today's price
            for g in range(2):
                end = nb
                for j in range(m[g] - 1, -1, -1):
                    b0 = st[g, j, 0]; h = st[g, j, 1] % OUT
                    _rect(d[fold], b0, end, 0, h, sign[g] * p[t], r2, 0.0, t)
                    _rect(d[fold + 1], b0, end, 0, h, -sign[g] * p[t], -r2, 0.0, -t)
                    end = b0
            fold += 1
        if s[t] != s[t]:
            continue
        D = d[fold]; ct = c[t]
        ret = p[t + 1] - p[t] if t + 1 < n else 0.0
        for g in range(2):
            ko[g] = kc[g] = 0
            if sign[g] == 0:
                continue
            u = s[t] if g == 0 else -s[t]
            i = _below(A, ia[g], u); j = _upto(B, ib[g], u)
            if u <= stop and i == ia[g] and j == ib[g] and not fresh[g]:
                continue
            ia[g] = i; ib[g] = j; fresh[g] = u > stop
            m[g], kc[g] = _close(st[g], m[g], j, nb, rc[g])
            if u > stop:
                m[g], kc[g] = _stop(st[g], m[g], j, rc[g], kc[g])
            else:
                m[g], ko[g] = _open(st[g], m[g], j, i, ro[g])
            for k in range(kc[g]):
                q = rc[g, k]
                _rect(D, q[0], q[1], q[2], q[3], sign[g] * p[t] - ct, r2 + ct * ct, 0.0, t)
            for k in range(ko[g]):
                q = ro[g, k]
                _rect(D, q[0], q[1], q[2], q[3], -sign[g] * p[t] - ct, -r2 + ct * ct - 2 * sign[g] * ct * ret, 1.0, -t)
        if ct != 0:                                    # rules that turn straight from one side to the other pay both costs in one bar
            for g in range(2):
                h = 1 - g
                if kc[g] and ko[h]:
                    w = 2 * ct * ct - 2 * ct * sign[h] * ret
                    x = y = 0
                    while x < kc[g] and y < ko[h]:
                        q = rc[g, x]; r = ro[h, y]
                        _rect(D, max(q[0], r[0]), min(q[1], r[1]), max(q[2], r[2]), min(q[3], r[3]), 0.0, w, 0.0, 0.0)
                        if q[0] > r[0]:
                            x += 1
                        elif r[0] > q[0]:
                            y += 1
                        else:
                            x += 1; y += 1
    for g in range(2):                                 # whatever is still open is valued at the last price
        end = nb
        for j in range(m[g] - 1, -1, -1):
            _rect(d[fold], st[g, j, 0], end, 0, st[g, j, 1] % OUT, sign[g] * p[n - 1], r2, 0.0, n - 1)
            end = st[g, j, 0]
    for f in range(d.shape[0]):
        for b in range(nb + 1):
            for a in range(1, na + 1):
                for k in range(4):
                    d[f, b, a, k] += d[f, b, a - 1, k]
        for b in range(1, nb + 1):
            for a in range(na + 1):
                for k in range(4):
                    d[f, b, a, k] += d[f, b - 1, a, k]


@njit(cache=True)
def one_rule(s, p, c, a, b, upper, lower, stop, pos, bar):
    """The ordinary backtest of a single rule. Fills pos (position after each bar) and bar (profit of each bar)."""
    n = s.shape[0]; up = lo = upout = loout = False; last = 0; trades = 0
    for t in range(n):
        u = s[t]
        if u == u:
            if upper:
                if u < b:
                    up = upout = False
                elif u > stop:
                    up = False; upout = True               # stopped: stay out until the exit is reached
                elif not up and not upout and u > a:
                    up = True; trades += 1
            if lower:
                if -u < b:
                    lo = loout = False
                elif -u > stop:
                    lo = False; loout = True
                elif not lo and not loout and -u > a:
                    lo = True; trades += 1
        now = (upper if up else 0) + (lower if lo else 0)
        pos[t] = now
        bar[t] = now * (p[t + 1] - p[t] if t + 1 < n else 0.0) - c[t] * abs(now - last)
        last = now
    return trades


@njit(cache=True)
def rank_pass(rank, m, p, c, upper, lower, stop):
    """Rectangles for every distinct threshold pair, in units of the signal's rank.
    rank: 0..m-1, or -1 where the signal is missing. The lower leg sees rank m-1-rank.
    stop: highest rank that is not past the stop."""
    n = rank.shape[0]
    legs = (upper != 0) + (lower != 0)
    R = np.empty((legs * (4 * n + 8), 4), np.int64); W = np.empty(R.shape[0]); k = 0
    st = np.empty((m + 4, 2), np.int64); out = np.empty((st.shape[0], 4), np.int64)
    for g in range(2):
        sign = float(upper if g == 0 else lower)
        if sign == 0:
            continue
        st[0, 0] = 0; st[0, 1] = 0; top = 1; prev = -1
        for t in range(n):
            if rank[t] < 0:
                continue
            i = (rank[t] if g == 0 else m - 1 - rank[t]) + 1
            if i == prev:
                continue
            prev = i
            top, kk = _close(st, top, i, m + 1, out)
            for q in range(kk):
                R[k] = out[q]; W[k] = sign * p[t] - c[t]; k += 1
            if i - 1 > stop:
                top, kk = _stop(st, top, i, out, 0)
                for q in range(kk):
                    R[k] = out[q]; W[k] = sign * p[t] - c[t]; k += 1
                continue
            top, kk = _open(st, top, i, i, out)
            for q in range(kk):
                R[k] = out[q]; W[k] = -sign * p[t] - c[t]; k += 1
        end = m + 1
        for j in range(top - 1, -1, -1):
            if 0 < st[j, 1] < OUT:
                R[k, 0] = st[j, 0]; R[k, 1] = end; R[k, 2] = 0; R[k, 3] = st[j, 1]; W[k] = sign * p[n - 1]; k += 1
            end = st[j, 0]
    return R[:k], W[:k]


@njit(cache=True)
def best_pair(R, W, m, both, a_lo, a_hi, b_lo, b_hi):
    """Largest total weight over all index pairs (entry i, exit j) with j <= i, and j >= m - i when both legs are on.
    Sweeps j upward and keeps the total for every i in a tree with range add and range maximum."""
    size = 1
    while size < m + 1:
        size *= 2
    mx = np.zeros(2 * size); add = np.zeros(2 * size)
    K = R.shape[0]
    head = np.zeros(m + 3, np.int64)                   # rectangles bucketed by first and last exit
    for k in range(K):
        head[R[k, 0] + 1] += 1; head[R[k, 1] + 1] += 1
    for j in range(m + 2):
        head[j + 1] += head[j]
    ev = np.empty(2 * K, np.int64); at = head.copy()
    for k in range(K):
        ev[at[R[k, 0]]] = k + 1; at[R[k, 0]] += 1
        ev[at[R[k, 1]]] = -(k + 1); at[R[k, 1]] += 1
    best = -np.inf; bi = bj = -1
    for j in range(m + 1):
        for e in range(head[j], head[j + 1]):
            k = abs(ev[e]) - 1; w = W[k] if ev[e] > 0 else -W[k]
            l = R[k, 2] + size; r = R[k, 3] + size; l0 = l; r0 = r - 1
            while l < r:
                if l & 1:
                    mx[l] += w; add[l] += w; l += 1
                if r & 1:
                    r -= 1; mx[r] += w; add[r] += w
                l >>= 1; r >>= 1
            l0 >>= 1; r0 >>= 1
            while l0:
                mx[l0] = max(mx[2 * l0], mx[2 * l0 + 1]) + add[l0]
                if r0 != l0:
                    mx[r0] = max(mx[2 * r0], mx[2 * r0 + 1]) + add[r0]
                l0 >>= 1; r0 >>= 1
        if j < b_lo or j > b_hi:
            continue
        lo = max(j, a_lo)
        if both:
            lo = max(lo, m - j)
        hi = min(m, a_hi)
        if lo > hi:
            continue
        # best i in [lo, hi]: check the covering nodes, adding what is stored above them
        l = lo + size; r = hi + 1 + size; node = -1; val = -np.inf
        while l < r:
            if l & 1:
                v = mx[l]; q = l >> 1
                while q:
                    v += add[q]; q >>= 1
                if v > val:
                    val = v; node = l
                l += 1
            if r & 1:
                r -= 1
                v = mx[r]; q = r >> 1
                while q:
                    v += add[q]; q >>= 1
                if v > val:
                    val = v; node = r
            l >>= 1; r >>= 1
        if val > best:
            best = val; bj = j
            while node < size:
                node = 2 * node if mx[2 * node] >= mx[2 * node + 1] else 2 * node + 1
            bi = node - size
    return best, bi, bj


@njit(cache=True, parallel=True)
def split_test(P, Q, L, S):
    """For every split of the folds into two halves: pick the best Sharpe ratio on one half and see where that
    rule ranks on the other. P, Q: profit and squares, shape (rules, folds). L: bars per fold.
    S: splits, shape (splits, folds) of 0/1. Returns, for both directions, the share of rules beaten."""
    k = S.shape[0]; n, f = P.shape
    out = np.empty((k, 2)); win = np.empty((k, 2), np.int64)
    for i in prange(k):
        n1 = n0 = 0.0
        for j in range(f):
            if S[i, j]:
                n1 += L[j]
            else:
                n0 += L[j]
        z1 = np.empty(n); z0 = np.empty(n)
        for r in range(n):
            p1 = p0 = q1 = q0 = 0.0
            for j in range(f):
                if S[i, j]:
                    p1 += P[r, j]; q1 += Q[r, j]
                else:
                    p0 += P[r, j]; q0 += Q[r, j]
            v1 = q1 * n1 - p1 * p1; v0 = q0 * n0 - p0 * p0
            z1[r] = p1 / np.sqrt(v1) if v1 > 1e-12 * q1 * n1 else 0.0
            z0[r] = p0 / np.sqrt(v0) if v0 > 1e-12 * q0 * n0 else 0.0
        for side in range(2):
            x, y = (z1, z0) if side == 0 else (z0, z1)
            w = np.argmax(x); less = same = 0
            for r in range(n):
                if y[r] < y[w]:
                    less += 1
                elif y[r] == y[w]:
                    same += 1
            out[i, side] = (less + 0.5 * same) / n
            win[i, side] = w
    return out, win
