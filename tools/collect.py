"""Fill README.md and paper/numbers.tex from the results folder, so that no number is typed by hand."""
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
load = lambda n: json.loads((ROOT / "results" / n).read_text())
b, l, p, srv = load("benchmark.json"), load("luck.json"), load("pairs.json"), load("benchmark-server.json")


def span(s):
    if s < 1:
        return f"{s:.2f} s"
    return f"{s:.1f} s" if s < 90 else f"{s / 60:.1f} minutes"


million = [r for r in b["rows"] if r["bars"] == 1_000_000]; big = million[-1]; far = srv["rows"][-1]
name = lambda s: re.sub(r"\((R|TM)\)| CPU| Processor", "", s).replace("2.30GHz", "2.3 GHz").replace("@", "at")
mid = next(r for r in b["rows"] if r["bars"] == 100_000 and r["grid"] == 100)
every = b["allpairs"][-1]; luck = l["rows"][-1]; fee = p["0.001"]; free = p["0.0"]; low = p["0.0005"]; v = b["vectorbt"]
r2 = lambda x: f"{x:.2f}".replace("-", "\u2212")
V = dict(
    bars=f"{big['bars']:,}", rules=f"{big['rules']:,}", t_every=span(big["everyrule"]), t_jump=span(big["jump"]), t_loop=span(big["loop"]),
    x_loop=f"{round(big['loop'] / big['everyrule'], -1):,.0f}", x_jump=f"{round(big['jump'] / big['everyrule'], -1):,.0f}", checked=f"{b['rules_compared']:,}",
    vbt_version=v["version"], vbt_ms=f"{v['seconds_per_rule'] * 1e3:.0f}", vbt_total=f"{v['seconds_per_rule'] * mid['rules']:.0f}", mid_rules=f"{mid['rules']:,}", mid_ms=f"{mid['everyrule'] * 1e3:.0f}",
    all_rules=f"{round(every['rules'] / 1e9):,} billion", all_time=span(every["seconds"]),
    luck_rules=f"{luck['rules']:,}", luck_like=f"{luck['like']:.0f}", luck_mean=r2(luck["mean"]), luck_formula=r2(luck["formula"]), luck_p=r2(luck["p95"]), markets=f"{l['markets']:,}", days=f"{l['bars']:,}",
    grid_share=f"{100 * l['profit']['mean'][-2] / l['profit']['mean'][-1]:.0f}", grid_ten=f"{100 * l['profit']['mean'][1] / l['profit']['mean'][-1]:.0f}", every_luck=f"{l['profit']['rules'][-1] / 1e6:.0f} million",
    pairs=fee["pairs"], p_rules=f"{p['rules']:,}", p_first=r2(fee["first"]), p_coin=r2(fee["coinflip"]), p_later=r2(fee["later"]), cpu=name(b["cpu"]),
    s_cpu=name(srv["cpu"]), s_every=span(far["everyrule"]), s_jump=span(far["jump"]), s_loop=span(far["loop"]), s_x_jump=f"{round(far['jump'] / far['everyrule'], -1):,.0f}", s_x_loop=f"{round(far['loop'] / far['everyrule'], -1):,.0f}",
)
text = (ROOT / "tools" / "README.template.md").read_text(encoding="utf-8")
for k, x in V.items():
    text = text.replace("{{" + k + "}}", str(x))
assert "{{" not in text, re.findall(r"{{.*?}}", text)
(ROOT / "README.md").write_text(text, encoding="utf-8")

tex = lambda s: str(s).replace(",", "{,}").replace("\u2212", "$-$").replace("%", r"\%")
names = {k: "N" + "".join(w.capitalize() for w in k.split("_")) for k in V}
out = [rf"\newcommand{{\{names[k]}}}{{{tex(x)}}}" for k, x in V.items()]
t = lambda s: span(s) if s >= 1 else f"{s * 1e3:.0f} ms"
out.append(r"\newcommand{\SpeedRows}{" + " ".join(rf"{r['rules']:,} & {t(r['everyrule'])} & {t(r['jump'])} & {t(r['loop'])} \\".replace(",", "{,}").replace("minutes", "min") for r in million) + "}")
out.append(r"\newcommand{\LuckRows}{" + " ".join(rf"{r['rules']:,} & {r['mean']:.2f} & {r['p95']:.2f} & {r['formula']:.2f} & {r['like']:.0f} \\".replace(",", "{,}") for r in l["rows"]) + "}")
out.append(r"\newcommand{\PairRows}{" + " ".join(rf"{n} & {q['first']:.2f} & {q['coinflip']:.2f} & {q['later']:.2f} & {q['passed']} & {q['later_passed']:.2f} & {q['later_failed']:.2f} \\".replace("-", "$-$") for n, q in (("0", free), (r"0.05\%", low), (r"0.10\%", fee))) + "}")
(ROOT / "paper" / "numbers.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
(ROOT / "paper" / "figures").mkdir(exist_ok=True)
for f in ("how.png", "results.png"):
    shutil.copy(ROOT / "assets" / f, ROOT / "paper" / "figures" / f)
print("README.md and paper/numbers.tex written")
