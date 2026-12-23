"""How much luck does a finer search buy?

    python tools/luck_study.py           about two minutes, writes results/luck.json

2,000 random-walk prices with no pattern at all, 5,040 bars each (20 years of days). The rule sells when the
price is more than `entry` standard deviations above its 20-day average until it is back under `exit`, and
the reverse below. For each price, find the best yearly Sharpe ratio on grids from 1 rule to 80,936.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import everyrule as er  # noqa: E402

N, L, M = 5040, 20, 2000


def zscore(p, k):
    c = np.concatenate([[0.0], np.cumsum(p)]); q = np.concatenate([[0.0], np.cumsum(p * p)])
    m = (c[k:] - c[:-k]) / k; v = (q[k:] - q[:-k]) / k - m * m
    return np.concatenate([np.full(k - 1, np.nan), (p[k - 1:] - m) / np.sqrt(np.maximum(v, 1e-12))])


def expected_max(n):
    """Mean of the largest of n independent standard normals."""
    return quad(lambda x: x * n * norm.pdf(x) * norm.cdf(x) ** (n - 1), -10, 12, limit=400, points=[0, 2, 4, 6])[0]


def grid(g):
    return np.linspace(0.5, 3.0, g), np.linspace(-0.5, 1.5, g)


def main():
    rng = np.random.default_rng(1)
    sizes = (3, 10, 30, 100, 300)
    one, best, count = np.empty(M), np.empty((M, len(sizes))), []
    money, every, n_every = np.empty((M, len(sizes))), np.empty(M), np.empty(M)
    for k in range(M):
        p = np.cumsum(rng.normal(size=N)); s = zscore(p, L)
        one[k] = er.sweep(s, p, [2.0], [0.5]).sharpe(252)[0, 0]
        for i, g in enumerate(sizes):
            f = er.sweep(s, p, *grid(g))
            best[k, i] = np.nanmax(f.sharpe(252)); money[k, i] = np.nanmax(f.profit)
            if not k:
                count.append(f.count)
        _, _, every[k], n_every[k] = er.best(s, p, entry_range=(0.5, 3.0), exit_range=(-0.5, 1.5))
    sd = one.std(); rows = [dict(rules=1, mean=float(one.mean()), p95=float(np.quantile(one, 0.95)), like=1.0, formula=0.0)]
    for i, c in enumerate(count):
        m = best[:, i].mean()
        like = brentq(lambda x: expected_max(np.exp(x)) * sd - m, 0, 12)
        rows.append(dict(rules=c, mean=float(m), p95=float(np.quantile(best[:, i], 0.95)), like=float(np.exp(like)),
                         formula=float(expected_max(c) * sd)))
    for r in rows:
        print({a: round(b, 3) for a, b in r.items()})
    print("average best profit by grid, then every threshold:", money.mean(0).round(1), every.mean().round(1), int(np.median(n_every)))
    (ROOT / "results" / "luck.json").write_text(json.dumps(dict(markets=M, bars=N, lookback=L, sd=float(sd), rows=rows, profit=dict(
        rules=count + [int(np.median(n_every))], mean=[float(x) for x in money.mean(0)] + [float(every.mean())])), indent=1))


if __name__ == "__main__":
    main()
