"""Draw assets/how.png and assets/results.png from the results folder."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
INK, SOFT, BLUE, RED, GREY = "#1c2430", "#55606f", "#0f5fd0", "#d63a1f", "#8b96a5"
plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": INK, "axes.linewidth": .8,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.titleweight": "semibold",
                     "savefig.dpi": 300, "legend.frameon": False})


def stair(u):
    """Steps (exit from, exit to, entry height) of the rules holding after the path u, for thresholds in [0, 4]."""
    b = np.linspace(0, 4, 4001); h = np.zeros_like(b)
    for x in u:
        h[b > x] = 0; h[b <= x] = np.maximum(h[b <= x], x)
    cut = np.flatnonzero(np.diff(h) != 0) + 1
    e = np.concatenate([[0], cut, [len(b)]])
    return [(b[i], b[min(j, len(b) - 1)], h[i]) for i, j in zip(e[:-1], e[1:])]


def how():
    turns = [(0, .2), (4, 3.3), (7, .7), (10, 2.6), (12.5, 1.3), (15, 2.1), (17, 1.65), (19, 2.9)]
    t = np.linspace(0, 19, 400); x = np.array(turns)
    k = np.clip(np.searchsorted(x[:, 0], t, "right") - 1, 0, len(x) - 2); f = (t - x[k, 0]) / (x[k + 1, 0] - x[k, 0])
    u = x[k, 1] + (x[k + 1, 1] - x[k, 1]) * (3 * f ** 2 - 2 * f ** 3)
    now = np.searchsorted(t, 17)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=.34, left=.06, right=.995, top=.86, bottom=.18))
    a = ax[0]; a.plot(t[:now + 1], u[:now + 1], color=BLUE, lw=1.6); a.plot(t[now:], u[now:], color=RED, lw=1.6)
    a.plot(t[now], u[now], "o", color=BLUE, ms=5); a.plot(t[-1], u[-1], "o", color=RED, ms=5)
    a.annotate("now", (17, 1.65), (15.6, .95), color=BLUE, ha="center"); a.annotate("next bar", (19, 2.9), (17.6, 3.2), color=RED, ha="center")
    a.set(xlim=(-.3, 19.8), ylim=(0, 4), xticks=[], xlabel="Time", ylabel="Signal", title="a  The signal")
    for a, path, title in ((ax[1], u[:now + 1], "b  Rules holding now"), (ax[2], u, "c  What the next bar changes")):
        s = stair(path); tri = Polygon([(0, 0), (0, 4), (4, 4)], closed=True, fc="#eef1f4", ec="none"); a.add_patch(tri)
        pts = [(0, 0)] + [p for b0, b1, h in s for p in ((b0, h), (b1, h))] + [(4, 0)]
        base = stair(u[:now + 1])
        q = Polygon([(0, 0)] + [p for b0, b1, h in base for p in ((b0, h), (b1, h))] + [(4, 0)], closed=True, fc="#b9cdeb", ec="none"); a.add_patch(q); q.set_clip_path(tri)
        if a is ax[2]:
            for b0, b1, h in base:
                if h < u[-1] and b0 < u[-1]:
                    r = Rectangle((b0, h), min(b1, u[-1]) - b0, u[-1] - h, fc="#f3b8aa", ec=RED, lw=1); a.add_patch(r); r.set_clip_path(tri)
        a.plot(*zip(*pts), color=INK, lw=1.4, clip_path=tri, clip_on=True)
        a.plot([0, 4], [0, 4], color=INK, lw=.8)
        a.set(xlim=(0, 4), ylim=(0, 4), aspect="equal", xticks=[0, 1, 2, 3, 4], yticks=[0, 1, 2, 3, 4], xlabel="Exit threshold", title=title)
    ax[1].set_ylabel("Entry threshold")
    ax[1].text(3.95, .35, "no rules here:\nexit above entry", ha="right", color=SOFT, fontsize=8, linespacing=1.25)
    ax[2].text(3.95, .35, "red: rules that open,\nadded as rectangles", ha="right", color=SOFT, fontsize=8, linespacing=1.25)
    fig.savefig(ROOT / "assets" / "how.png"); plt.close(fig)


def results():
    b = json.loads((R / "benchmark.json").read_text()); l = json.loads((R / "luck.json").read_text())
    rows = [r for r in b["rows"] if r["bars"] == 1_000_000]; x = [r["rules"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw=dict(wspace=.27, left=.075, right=.985, top=.88, bottom=.17))
    a = ax[0]
    for key, c, m, name, at in (("loop", INK, "s", "one compiled loop per rule", (.06, 60)), ("jump", GREY, "^", "loop that skips between crossings", (0, 0)), ("everyrule", BLUE, "o", "everyrule", (0, 0))):
        a.plot(x, [r[key] for r in rows], color=c, marker=m, ms=4.5, lw=1.7)
    a.set(xscale="log", yscale="log", xlabel="Rules scored", title="a  Time for 1,000,000 bars, one core", ylim=(.015, 3000), xlim=(50, 1.4e6))
    a.set_yticks([.01, .1, 1, 10, 60, 600], ["0.01 s", "0.1 s", "1 s", "10 s", "1 min", "10 min"]); a.set_ylim(.015, 3000); a.minorticks_off()
    a.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6], ["100", "1,000", "10,000", "100,000", "1 million"])
    a.text(5200, 45, "one compiled\nloop per rule", color=INK, ha="right", linespacing=1.2); a.text(1.35e6, 1.0, "loop that skips\nbetween crossings", color=SOFT, ha="right", linespacing=1.2); a.text(60000, .028, "everyrule", color=BLUE, ha="left", weight="semibold")
    a = ax[1]; r = l["rows"]; x = [q["rules"] for q in r]
    a.plot(x, [q["formula"] for q in r], color=RED, marker="^", ms=4.5, lw=1.7); a.plot(x, [q["mean"] for q in r], color=BLUE, marker="o", ms=4.5, lw=1.7)
    a.set(xscale="log", xlabel="Rules searched", title="b  Best yearly Sharpe ratio on pure noise", ylim=(-.03, 1.08), xlim=(.8, 1.6e5)); a.minorticks_off()
    a.set_xticks([1, 10, 100, 1e3, 1e4, 1e5], ["1", "10", "100", "1,000", "10,000", "100,000"])
    a.text(900, .82, "if every rule were\nan independent try", color=RED, ha="right", linespacing=1.2); a.text(1.1e5, .19, f"measured: {x[-1]:,} rules\nare like {r[-1]['like']:.0f} tries", color=BLUE, ha="right", linespacing=1.2, weight="semibold")
    fig.savefig(ROOT / "assets" / "results.png"); plt.close(fig)


how(); results()
