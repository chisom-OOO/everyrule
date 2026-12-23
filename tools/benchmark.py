"""Time everyrule against the usual ways of sweeping entry and exit thresholds.

    python tools/benchmark.py            about five minutes, writes results/benchmark.json

One processor core. Rule: buy when the signal goes above the entry, sell when it falls below the exit.
Slow methods are timed on a sample of rules and scaled up; the JSON says how many were run.
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import everyrule as er  # noqa: E402


@njit(cache=True)
def market(n, seed):
    """A signal that wanders around zero with standard deviation 1, and a price in whole ticks."""
    np.random.seed(seed)
    s = np.empty(n); p = np.empty(n); x = 0.0; q = 100000.0
    for t in range(n):
        x = 0.98 * x + 0.199 * np.random.normal()
        q += np.random.randint(-9, 10)
        s[t] = x; p[t] = q
    return s, p


@njit(cache=True)
def loop(s, p, c, A, B, out):
    """The standard fast answer: one compiled loop per rule."""
    n = len(s); done = 0
    for i in range(len(A)):
        for j in range(len(B)):
            a = A[i]; b = B[j]
            if b > a:
                continue
            on = False; g = 0.0; sq = 0.0; k = 0; h = 0
            for t in range(n):
                x = 0.0
                if on:
                    if s[t] < b:
                        on = False; x = -c
                elif s[t] > a:
                    on = True; k += 1; x = -c
                if on and t < n - 1:
                    x += p[t + 1] - p[t]; h += 1
                g += x; sq += x * x
            out[i, j, 0] = g; out[i, j, 1] = sq; out[i, j, 2] = k; out[i, j, 3] = h; done += 1
    return done


@njit(cache=True)
def starts(s, level, above):
    """Bars where the signal has just gone above (or below) the level."""
    n = len(s); k = 0; was = False; r = np.empty(n, np.int32)
    for t in range(n):
        now = s[t] > level if above else s[t] < level
        if now and not was:
            r[k] = t; k += 1
        was = now
    return r[:k].copy()


@njit(cache=True)
def jump_rules(p, r2, c, ua, na, ub, nb, A, B, out):
    """A smarter loop: hop from crossing to crossing, never reading the bars in between."""
    last = len(p) - 1; done = 0
    for i in range(len(A)):
        for j in range(len(B)):
            if B[j] > A[i]:
                continue
            x = na[i]; y = nb[j]; x1 = na[i + 1]; y1 = nb[j + 1]
            g = 0.0; sq = 0.0; k = 0; h = 0; t = -1
            while True:
                while x < x1 and ua[x] <= t:
                    x += 1
                if x == x1:
                    break
                o = ua[x]
                while y < y1 and ub[y] < o:
                    y += 1
                e = ub[y] if y < y1 else last
                fee = c if y < y1 else 0.0
                g += p[e] - p[o] - c - fee; k += 1; h += e - o
                sq += r2[e] - r2[o] + c * c + fee * fee - 2 * c * (p[min(o + 1, last)] - p[o])
                t = e
                if y == y1:
                    break
            out[i, j, 0] = g; out[i, j, 1] = sq; out[i, j, 2] = k; out[i, j, 3] = h; done += 1
    return done


def jump(s, p, c, A, B, out):
    pack = lambda xs: (np.concatenate(xs), np.concatenate([[0], np.cumsum([len(v) for v in xs])]))
    ua, na = pack([starts(s, a, True) for a in A]); ub, nb = pack([starts(s, b, False) for b in B])
    r2 = np.concatenate([[0.0], np.cumsum(np.diff(p) ** 2)])
    return jump_rules(p, r2, c, ua, na, ub, nb, A, B, out)


def grid(g):
    return np.linspace(0.0, 3.0, g), np.linspace(-1.0, 2.0, g)


def timed(f, least=0.4):
    """Fastest of repeated runs, which is the one least disturbed by other programs."""
    t = []
    while sum(t) < least or len(t) < 3:
        a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
        if t[-1] > 8:
            break
    return float(min(t))


def table(f):
    return np.nan_to_num(np.stack([f.profit, f.squares, f.trades, f.held], 2))


def main():
    c = 2.0; rows = []; checked = 0
    s, p = market(500, 0); A, B = grid(5); o = np.zeros((5, 5, 4))
    loop(s, p, c, A, B, o); jump(s, p, c, A, B, o)                  # compile first
    er.sweep(s, p, A, B, "trend", "long", c, 0); er.best(s, p, "trend", "long", c, 0)
    for n in (10_000, 100_000, 1_000_000):
        s, p = market(n, 1)
        for g in (10, 30, 100, 300, 1000):
            A, B = grid(g); rules = int((B[None] <= A[:, None]).sum())
            r = dict(bars=n, grid=g, rules=rules)
            r["everyrule"] = timed(lambda: er.sweep(s, p, A, B, "trend", "long", c, 0))
            full = er.sweep(s, p, A, B, "trend", "long", c, 0)
            # sample whole columns of exits so that the slow methods run for a few seconds at most
            for name, f, per in (("loop", loop, 1.5e-9 * n), ("jump", jump, 1e-10 * n)):
                take = np.unique(np.linspace(0, g - 1, int(np.clip(6 / (per * g), 1, g))).astype(int)) if per * rules > 6 else np.arange(g)
                if name == "jump" and len(take) < g:
                    take = np.unique(np.linspace(0, g - 1, max(len(take), min(g, 20))).astype(int))
                o = np.zeros((g, len(take), 4)); t0 = time.perf_counter()
                done = f(s, p, c, A, B[take], o); dt = time.perf_counter() - t0
                dt = min(dt, timed(lambda: f(s, p, c, A, B[take], o)))
                want = table(full)[:, take]
                assert np.array_equal(o, want), (name, n, g)
                checked += done; r[name] = dt * rules / done; r[name + "_ran"] = done
            rows.append(r); print(r, flush=True)
    allpairs = []
    for n in (1_000, 10_000, 100_000, 1_000_000):
        s, p = market(n, 2)
        t = timed(lambda: er.best(s, p, "trend", "long", c, 0)); a, b, profit, rules = er.best(s, p, "trend", "long", c, 0)
        assert er.one(s, p, a, b, "trend", "long", c, 0)[1].sum() == profit
        allpairs.append(dict(bars=n, rules=rules, seconds=t)); print(allpairs[-1], flush=True)
    vbt = None
    try:
        import vectorbt
        n = 100_000; s, p = market(n, 1); A, B = grid(100); pick = [(i, j) for i in range(0, 100, 11) for j in range(0, 100, 11) if B[j] <= A[i]]
        en = np.stack([s > A[i] for i, _ in pick], 1); ex = np.stack([s < B[j] for _, j in pick], 1)
        run = lambda: vectorbt.Portfolio.from_signals(p[:, None], en, ex, size=1.0, fixed_fees=c, init_cash=1e9, freq="1min").total_profit().to_numpy()
        run(); t = timed(run); got = run(); f = er.sweep(s, p, A, B, "trend", "long", c, 0)
        gap = max(abs(got[k] - f.profit[i, j]) for k, (i, j) in enumerate(pick))
        vbt = dict(version=vectorbt.__version__, bars=n, ran=len(pick), seconds_per_rule=t / len(pick), largest_gap=float(gap)); print(vbt)
    except ImportError:
        print("vectorbt not installed, skipped")
    name = platform.processor()
    try:
        name = [x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")][0]
    except OSError:
        pass
    out = dict(cpu=name, python=platform.python_version(), rows=rows, allpairs=allpairs, vectorbt=vbt, rules_compared=checked)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "benchmark.json").write_text(json.dumps(out, indent=1))
    print("compared", checked, "rules with their own backtests: all identical")


if __name__ == "__main__":
    main()
