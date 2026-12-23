"""Worked example: the usual pairs-trading rule on 78 pairs of crypto coins.

    python tools/pairs_study.py DATA        DATA: pickle of one-minute closes, one column per coin

Hourly prices, July 2018 to March 2021. The signal is how many standard deviations the log price ratio of two
coins is from its 48-hour average. 71 entries x 71 exits. The first half of the data picks the rule, and the
second half shows what that rule went on to earn. Writes results/pairs.json.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import everyrule as er  # noqa: E402
from luck_study import zscore  # noqa: E402

YEAR = 24 * 365
A, B = np.linspace(0.5, 4, 71), np.linspace(-0.5, 3, 71)
COINFLIPS = 200


def main(path):
    d = pd.read_pickle(path)
    d.index = pd.to_datetime(d.index.astype("int64"), unit="ms")
    h = np.log(d.resample("1h").last().ffill(limit=6))
    h = h[h.index >= "2018-07-01"]
    out = {}
    for fee in (0.0, 0.0005, 0.001):                      # per coin per trade; a pair trades two coins
        rows = []
        for a, b in itertools.combinations(h.columns, 2):
            x = (h[a] - h[b]).dropna().to_numpy(); n = len(x) // 2
            s = zscore(x, 48); kw = dict(cost=2 * fee)
            first, later = er.sweep(s[:n], x[:n], A, B, **kw), er.sweep(s[n:], x[n:], A, B, **kw)
            z = first.sharpe(YEAR); i, j = np.unravel_index(np.nanargmax(z), z.shape)
            _, fake, share = er.luck(x[:n], lambda q: zscore(q, 48), n=COINFLIPS, entry=A, exit=B, **kw)
            rows.append(dict(pair=f"{a}/{b}", bars=n, first=float(z[i, j]), later=float(later.sharpe(YEAR)[i, j]),
                             coinflip=float(fake.mean() * np.sqrt(YEAR)), share=share, trades=float(first.trades[i, j])))
        r = pd.DataFrame(rows); ok = r.share <= 0.05
        out[str(fee)] = dict(pairs=len(r), first=r["first"].mean(), later=r.later.mean(), coinflip=r.coinflip.mean(),
                             passed=int(ok.sum()), later_passed=float(r.later[ok].mean()) if ok.any() else None,
                             later_failed=float(r.later[~ok].mean()), rows=rows)
        print(fee, {k: v if isinstance(v, int) or v is None else round(v, 2) for k, v in out[str(fee)].items() if k != "rows"}, flush=True)
    out["rules"] = first.count
    (ROOT / "results" / "pairs.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
