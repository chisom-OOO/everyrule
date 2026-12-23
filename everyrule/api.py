from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np

from . import core

RULES = {"revert": (-1, 1), "trend": (1, -1)}         # position of the (upper, lower) leg


def _legs(rule, side):
    if rule not in RULES:
        raise ValueError("rule is 'revert' (sell high, buy low) or 'trend' (buy high, sell low)")
    if side not in ("both", "long", "short"):
        raise ValueError("side is 'both', 'long' or 'short'")
    keep = {"both": (1, -1), "long": (1,), "short": (-1,)}[side]
    return tuple(v if v in keep else 0 for v in RULES[rule])


def _inputs(signal, price, cost, delay):
    s = np.asarray(signal, np.float64).ravel()
    p = np.asarray(price, np.float64).ravel()
    if len(s) != len(p) or len(s) < 2:
        raise ValueError("signal and price need the same length, at least 2")
    if not np.isfinite(p).all():
        raise ValueError("price has missing or infinite values")
    c = np.broadcast_to(np.asarray(cost, np.float64), p.shape).copy()
    if not (c >= 0).all():
        raise ValueError("cost must be zero or more on every bar")
    if delay < 0 or delay >= len(s):
        raise ValueError("delay must be between 0 and the number of bars")
    if delay:
        s = np.concatenate([np.full(delay, np.nan), s[:-delay]])
    return s, p - p[0], c


@dataclass
class Surface:
    """Results of every rule. Arrays have shape (entries, exits), or (folds, entries, exits) if folds > 1.
    Rules that make no sense (exit above entry) are NaN."""
    entry: np.ndarray
    exit: np.ndarray
    profit: np.ndarray        # in price units, for one unit held
    trades: np.ndarray        # positions opened
    held: np.ndarray          # bars spent in a position
    squares: np.ndarray       # sum of squared bar profits
    bars: np.ndarray          # bars in each fold

    def sharpe(self, periods=1):
        """Mean bar profit over its standard deviation, times sqrt(periods). Use periods = bars per year for a yearly figure."""
        n = self.bars if self.profit.ndim == 2 else np.asarray(self.bars)[:, None, None]
        mean = self.profit / n
        var = self.squares / n - mean ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            out = mean / np.sqrt(var) * np.sqrt(periods)
        return np.where(np.isfinite(self.profit) & ~(var > 1e-12 * np.maximum(self.squares / n, 1e-300)), 0.0, out)

    @property
    def count(self):
        """Number of rules scored."""
        a = self.profit if self.profit.ndim == 2 else self.profit[0]
        return int(np.isfinite(a).sum())

    def top(self, by="profit", smooth=0):
        """(entry, exit, score) of the best rule. smooth=k scores each rule by the average of the
        (2k+1) x (2k+1) rules around it, which favours broad plateaus over single lucky cells."""
        if self.profit.ndim == 3:
            raise ValueError("top() needs a sweep with folds=1")
        z = self.sharpe() if by == "sharpe" else getattr(self, by)
        if smooth:
            ok = np.isfinite(z)
            z = np.where(ok, _box(np.where(ok, z, 0.0), smooth) / np.maximum(_box(ok.astype(float), smooth), 1), np.nan)
        i, j = np.unravel_index(np.nanargmax(z), z.shape)
        return float(self.entry[i]), float(self.exit[j]), float(z[i, j])


def _box(x, k):
    for axis in (0, 1):
        n = x.shape[axis]
        c = np.concatenate([np.zeros_like(np.take(x, [0], axis)), np.cumsum(x, axis)], axis)
        x = np.take(c, np.minimum(np.arange(n) + k + 1, n), axis) - np.take(c, np.maximum(np.arange(n) - k, 0), axis)
    return x


def sweep(signal, price, entry, exit, rule="revert", side="both", cost=0.0, delay=1, folds=1, stop=np.inf):
    """Backtest every (entry, exit) pair at once.

    rule="revert"  sell when signal > entry until signal < exit; buy when signal < -entry until signal > -exit
    rule="trend"   the same with buying and selling swapped
    side           "both", "long" or "short"
    cost           paid per unit traded, in price units; a number or one value per bar
    delay          bars between seeing the signal and trading on it
    folds          split time into this many equal parts and report each one
    stop           give up on a position when the signal goes past this level, and stay out until the signal
                   has been back inside the exit. Rules with entry >= stop are NaN
    """
    s, p, c = _inputs(signal, price, cost, delay)
    up, lo = _legs(rule, side)
    A = np.atleast_1d(np.asarray(entry, np.float64)); B = np.atleast_1d(np.asarray(exit, np.float64))
    if (np.diff(A) <= 0).any() or (np.diff(B) <= 0).any():
        raise ValueError("entry and exit must be increasing")
    n = len(s)
    edges = np.linspace(0, n, folds + 1).astype(np.int64)
    if (np.diff(edges) < 1).any():
        raise ValueError("more folds than bars")
    d = np.zeros((folds, len(B) + 1, len(A) + 1, 4))
    core.grid_pass(s, p, c, A, B, up, lo, float(stop), edges, d)
    bad = (B[None, :] > A[:, None]) | (A[:, None] >= stop)
    if up and lo:
        bad = bad | (B[None, :] < -A[:, None])
    d = d[:, :-1, :-1].transpose(3, 0, 2, 1).copy()
    d[:, :, bad] = np.nan
    profit, squares, trades, held = d if folds > 1 else d[:, 0]
    bars = np.diff(edges) if folds > 1 else n
    return Surface(A, B, profit, trades, held, squares, bars)


def one(signal, price, entry, exit, rule="revert", side="both", cost=0.0, delay=1, stop=np.inf):
    """The ordinary backtest of one rule. Returns (position after each bar, profit of each bar, trades)."""
    s, p, c = _inputs(signal, price, cost, delay)
    pos = np.zeros(len(s)); bar = np.zeros(len(s))
    trades = core.one_rule(s, p, c, float(entry), float(exit), *_legs(rule, side), float(stop), pos, bar)
    return pos, bar, trades


def best(signal, price, rule="revert", side="both", cost=0.0, delay=1, stop=np.inf,
         entry_range=(-np.inf, np.inf), exit_range=(-np.inf, np.inf)):
    """The most profitable rule among all possible thresholds, with no grid.

    Two thresholds behave the same unless a signal value lies between them, so n bars have about n^2/2
    different rules. Returns (entry, exit, profit, number of different rules).
    """
    s, p, c = _inputs(signal, price, cost, delay)
    up, lo = _legs(rule, side)
    ok = ~np.isnan(s)
    v = np.unique(np.concatenate([s[ok], -s[ok]])) + 0.0 if up and lo else np.unique(s[ok] if up else -s[ok]) + 0.0
    m = len(v)
    if m == 0:
        raise ValueError("signal is all missing")
    rank = np.full(len(s), -1, np.int64)
    rank[ok] = np.searchsorted(v, s[ok] + 0.0) if up else m - 1 - np.searchsorted(v, -s[ok] + 0.0)
    # threshold i lies between v[i-1] and v[i]
    mid = np.concatenate([[v[0] - 1.0], v[:-1] + np.diff(v) / 2, [v[-1] + 1.0]])
    if up and lo:
        mid = (mid - mid[::-1]) / 2
    last = int(np.searchsorted(v, stop, "right")) - 1        # highest signal value that is not past the stop
    if last < 0:
        raise ValueError("the stop is below every signal value")
    if v[last] < stop <= mid[last + 1]:                      # keep the topmost entry just inside the stop
        mid[last + 1] = (v[last] + stop) / 2
        if up and lo:
            mid[m - last - 1] = -mid[last + 1]
    a = np.flatnonzero((mid >= entry_range[0]) & (mid <= entry_range[1]) & (mid < stop))
    b = np.flatnonzero((mid >= exit_range[0]) & (mid <= exit_range[1]))
    if not len(a) or not len(b):
        raise ValueError("no threshold lies in that range")
    R, W = core.rank_pass(rank, m, p, c, up, lo, last)
    total, i, j = core.best_pair(R, W, m, bool(up and lo), a[0], a[-1], b[0], b[-1])
    if i < 0:
        raise ValueError("no valid rule lies in that range")
    ja = np.arange(a[0], a[-1] + 1)
    low = np.maximum(b[0], m - ja) if up and lo else np.full(len(ja), b[0])
    count = int(np.maximum(np.minimum(ja, b[-1]) - low + 1, 0).sum())
    return float(mid[i]), float(mid[j]), float(total), count


def luck(price, make_signal, n=1000, seed=0, entry=None, exit=None, by="sharpe", **kw):
    """How good does the best rule look when there is nothing to find?

    Every bar's price change gets a random sign. That keeps the size and timing of moves and removes any
    direction. The signal is rebuilt from the new prices and the best rule is found again.

    make_signal   function from a price array to a signal array
    entry, exit   grid to search, scored by `by`. Leave them out to search every possible threshold by profit
    Returns (score of the real best rule, n best scores on coin-flip prices, share of those at least as good).
    """
    def score(q):
        if entry is None:
            return best(make_signal(q), q, **kw)[2]
        return sweep(make_signal(q), q, entry, exit, **kw).top(by)[2]

    p = np.asarray(price, np.float64).ravel()
    step = np.diff(p)
    real = score(p)
    rng = np.random.default_rng(seed)
    fake = np.array([score(p[0] + np.concatenate([[0.0], np.cumsum(step * rng.choice([-1.0, 1.0], len(step)))]))
                     for _ in range(n)])
    return real, fake, float((1 + (fake >= real).sum()) / (n + 1))


def overfit(surface):
    """Chance that the best rule of a sweep is overfitted (Bailey, Borwein, Lopez de Prado and Zhu, 2017).

    Needs a sweep with an even number of folds, 16 being usual. Picks the rule with the best Sharpe ratio on
    half of the folds and ranks it on the other half, for every way to halve them (12,870 for 16 folds).
    Returns (share of splits where the winner lands in the worse half of all rules, ranks from 0 to 1).
    """
    f = surface.profit.shape[0] if surface.profit.ndim == 3 else 1
    if f < 4 or f % 2:
        raise ValueError("overfit() needs sweep(..., folds=an even number, 4 or more)")
    ok = np.isfinite(surface.profit[0])
    P = np.ascontiguousarray(surface.profit[:, ok].T); Q = np.ascontiguousarray(surface.squares[:, ok].T)
    S = np.zeros((comb(f - 1, f // 2 - 1), f), np.uint8)
    for row, pick in zip(S, combinations(range(1, f), f // 2 - 1)):     # fold 0 always in the first half: the mirror image is scored too
        row[0] = 1
        row[list(pick)] = 1
    rank, _ = core.split_test(P, Q, np.asarray(surface.bars, np.float64), S)
    return float((rank <= 0.5).mean()), rank.ravel()
