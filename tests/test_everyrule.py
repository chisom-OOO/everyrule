import itertools

import numpy as np
import pytest

import everyrule as er


def market(n, seed, ticks=True, gaps=0.0):
    r = np.random.default_rng(seed)
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = 0.9 * s[t - 1] + 0.6 * r.normal() + (r.random() < 0.03) * r.normal() * 6
    if seed % 2:
        s = np.round(s, 1)                             # many exact ties with the thresholds
    p = 1000 + np.cumsum(r.integers(-9, 10, n)) if ticks else 50 * np.exp(np.cumsum(r.normal(size=n) * 0.01))
    s[r.random(n) < gaps] = np.nan
    return s, p.astype(float)


OPTIONS = list(itertools.product(("revert", "trend"), ("both", "long", "short"), (0, 1, 3), ("none", "flat", "varying")))


@pytest.mark.parametrize("rule,side,delay,cost", OPTIONS)
def test_every_cell_equals_its_own_backtest(rule, side, delay, cost):
    """Whole-number prices and costs: every figure must match exactly, not approximately."""
    for seed in range(4):
        n = 300
        s, p = market(n, seed, gaps=0.05 * (seed > 1))
        c = {"none": 0.0, "flat": 2.0, "varying": np.random.default_rng(seed).integers(0, 5, n).astype(float)}[cost]
        A = np.round(np.arange(-1, 4, 0.31), 2) if seed != 1 else np.arange(0, 3, 0.2).round(1)
        B = np.round(np.arange(-2, 3, 0.27), 2) if seed != 1 else np.arange(-1, 3, 0.2).round(1)
        f = er.sweep(s, p, A, B, rule, side, c, delay)
        assert f.count > 50
        for i, a in enumerate(A):
            for j, b in enumerate(B):
                if b > a or (side == "both" and b < -a):
                    assert np.isnan(f.profit[i, j])
                    continue
                pos, bar, k = er.one(s, p, a, b, rule, side, c, delay)
                assert f.profit[i, j] == bar.sum()
                assert f.squares[i, j] == (bar ** 2).sum()
                assert f.trades[i, j] == k
                assert f.held[i, j] == np.abs(pos[:-1]).sum()


@pytest.mark.parametrize("rule,side", list(itertools.product(("revert", "trend"), ("both", "long", "short"))))
def test_stop_equals_its_own_backtest(rule, side):
    for seed, stop, cost in itertools.product(range(4), (0.9, 1.7, 2.5), (0.0, 2.0)):
        s, p = market(400, seed, gaps=0.05 * (seed > 1))
        A = np.round(np.arange(0, 3, 0.2), 1); B = np.round(np.arange(-1, 3, 0.2), 1)
        f = er.sweep(s, p, A, B, rule, side, cost, folds=3, stop=stop)
        for i, a in enumerate(A):
            for j, b in enumerate(B):
                if b > a or a >= stop or (side == "both" and b < -a):
                    assert np.isnan(f.profit[0, i, j])
                    continue
                pos, bar, k = er.one(s, p, a, b, rule, side, cost, stop=stop)
                assert f.profit[:, i, j].sum() == bar.sum()
                assert f.squares[:, i, j].sum() == (bar ** 2).sum()
                assert f.trades[:, i, j].sum() == k
                assert f.held[:, i, j].sum() == np.abs(pos[:-1]).sum()


@pytest.mark.parametrize("side", ("both", "long", "short"))
def test_best_with_a_stop(side):
    for seed in range(12):
        s, p = market(40, seed); c = float(seed % 3); stop = [0.8, 1.55, 2.6][seed % 3]
        a, b, profit, _ = er.best(s, p, side=side, cost=c, stop=stop)
        assert b <= a < stop
        assert er.one(s, p, a, b, side=side, cost=c, stop=stop)[1].sum() == profit
        v = np.unique(np.concatenate([s, -s])) + 0.0
        mid = np.concatenate([[v[0] - 1], (v[1:] + v[:-1]) / 2, [v[-1] + 1, stop - 1e-9]])
        assert max(er.one(s, p, x, y, side=side, cost=c, stop=stop)[1].sum() for x in mid for y in mid
                   if y <= x < stop and (side != "both" or y >= -x - 1e-12)) == profit


def test_stop_is_the_difference_of_two_rules():
    """With no costs, stopping at s takes the rule with entry s away from the rule with entry a."""
    s, p = market(3000, 2); A = np.linspace(0.1, 3, 30); B = np.linspace(0, 2, 20)
    f = er.sweep(s, p, A, B); k = 22; g = er.sweep(s, p, A, B, stop=A[k])
    d = f.profit - f.profit[k]
    ok = np.isfinite(g.profit)
    assert ok.sum() > 100 and np.array_equal(g.profit[ok], d[ok])


def test_sharpe_matches():
    s, p = market(2000, 8, ticks=False)
    f = er.sweep(s, p, np.linspace(0.2, 3, 15), np.linspace(-0.2, 2, 12), cost=0.01)
    for i in range(15):
        for j in range(12):
            if np.isfinite(f.profit[i, j]):
                bar = er.one(s, p, f.entry[i], f.exit[j], cost=0.01)[1]
                assert f.sharpe()[i, j] == pytest.approx(bar.mean() / bar.std() if bar.std() else 0, abs=1e-9)


@pytest.mark.parametrize("side", ("both", "long", "short"))
def test_folds_split_the_bars(side):
    s, p = market(997, 4)
    A = np.linspace(0, 3, 13); B = np.linspace(0, 2, 9)
    f = er.sweep(s, p, A, B, side=side, cost=1.0, folds=7)
    edge = np.concatenate([[0], np.cumsum(f.bars)])
    for i in range(13):
        for j in range(9):
            if B[j] <= A[i]:
                pos, bar, trades = er.one(s, p, A[i], B[j], side=side, cost=1.0)
                assert f.trades[:, i, j].sum() == trades
                pos[-1] = 0
                for k in range(7):
                    assert f.held[k, i, j] == np.abs(pos[edge[k]:edge[k + 1]]).sum()
                    assert f.profit[k, i, j] == bar[edge[k]:edge[k + 1]].sum()
                    assert f.squares[k, i, j] == (bar[edge[k]:edge[k + 1]] ** 2).sum()


@pytest.mark.parametrize("rule,side", list(itertools.product(("revert", "trend"), ("both", "long", "short"))))
def test_best_beats_every_possible_rule(rule, side):
    """On short markets, try every distinct pair of thresholds by hand."""
    for seed in range(12):
        s, p = market(40, seed, gaps=0.1 * (seed % 3 == 0))
        c = float(seed % 3)
        a, b, profit, count = er.best(s, p, rule, side, c)
        assert b <= a
        assert er.one(s, p, a, b, rule, side, c)[1].sum() == profit
        u = s[:-1][~np.isnan(s[:-1])]
        v = np.unique(np.concatenate([u, -u])) + 0.0 if side == "both" else np.unique(u if (rule == "trend") == (side == "long") else -u) + 0.0
        mid = np.concatenate([[v[0] - 1], (v[1:] + v[:-1]) / 2, [v[-1] + 1]])
        pairs = [(x, y) for x in mid for y in mid if y <= x and (side != "both" or y >= -x - 1e-12)]
        assert len(pairs) == count
        assert max(er.one(s, p, x, y, rule, side, c)[1].sum() for x, y in pairs) == profit


def test_best_respects_ranges():
    s, p = market(400, 6)
    a, b, profit, _ = er.best(s, p, entry_range=(1, 2), exit_range=(0, 0.5))
    assert 1 <= a <= 2 and 0 <= b <= 0.5
    g = er.sweep(s, p, np.linspace(1, 2, 200), np.linspace(0, 0.5, 200))
    assert profit >= np.nanmax(g.profit)


def test_overfit_equals_the_long_way():
    """Rebuild every split from the raw bar profits, as the usual code does."""
    s, p = market(1203, 3)
    f = er.sweep(s, p, np.linspace(0.5, 3, 12), np.linspace(-0.3, 1.5, 10), cost=1.0, folds=8)
    ok = np.argwhere(np.isfinite(f.profit[0]))
    bars = np.array([er.one(s, p, f.entry[i], f.exit[j], cost=1.0)[1] for i, j in ok])
    part = np.repeat(np.arange(8), f.bars)
    sharpe = lambda x: np.divide(x.mean(1), x.std(1), out=np.zeros(len(x)), where=x.std(1) > 1e-9)
    want = []
    for pick in itertools.combinations(range(8), 4):
        inside = np.isin(part, pick)
        w = np.argmax(np.round(sharpe(bars[:, inside]), 12)); z = np.round(sharpe(bars[:, ~inside]), 12)
        want.append(((z < z[w]).sum() + 0.5 * (z == z[w]).sum()) / len(z))
    chance, rank = er.overfit(f)
    assert len(rank) == len(want) == 70
    assert np.allclose(np.sort(rank), np.sort(want), atol=0.03)
    assert abs(chance - np.mean(np.array(want) <= 0.5)) < 0.03
    with pytest.raises(ValueError):
        er.overfit(er.sweep(s, p, [1, 2], [0, 1]))


def test_top_and_luck_run():
    s, p = market(500, 2)
    f = er.sweep(s, p, np.linspace(0.5, 3, 20), np.linspace(0, 2, 20))
    assert f.top()[2] == np.nanmax(f.profit)
    assert f.top("sharpe", smooth=2)[2] <= np.nanmax(f.sharpe())
    z = lambda q: np.concatenate([np.zeros(10), q[10:] - q[:-10]])
    real, fake, share = er.luck(p, z, n=20)
    assert len(fake) == 20 and 0 < share <= 1
    real, fake, share = er.luck(p, z, n=20, entry=np.arange(1, 90, 5.0), exit=np.arange(0, 50, 5.0))
    assert len(fake) == 20 and 0 < share <= 1


def test_bad_input_is_refused():
    s, p = market(50, 0)
    for bad in (dict(entry=[2, 1], exit=[0]), dict(entry=[1], exit=[0], cost=-1), dict(entry=[1], exit=[0], rule="x"),
                dict(entry=[1], exit=[0], side="x"), dict(entry=[1], exit=[0], delay=50), dict(entry=[1], exit=[0], folds=99)):
        with pytest.raises(ValueError):
            er.sweep(s, p, **bad)
    with pytest.raises(ValueError):
        er.sweep(s[:-1], p, [1], [0])
    p[3] = np.nan
    with pytest.raises(ValueError):
        er.sweep(s, p, [1], [0])
