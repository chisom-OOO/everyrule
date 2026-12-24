<p align="center"><a href="https://chisom-ooo.github.io/everyrule/"><img src="assets/demo.gif" width="100%" alt="A trading signal on the left. On the right, a map of the profit of every entry and exit fills in as the prices are read, with the rules that hold a position outlined."></a></p>

# everyrule

**Backtest every entry and exit threshold in one pass.**

[Live demo](https://chisom-ooo.github.io/everyrule/) &nbsp; [Paper (PDF)](paper/everyrule.pdf) &nbsp; ![tests](https://github.com/chisom-OOO/everyrule/actions/workflows/test.yml/badge.svg)

Many trading rules have two dials: open when a signal passes one level, close when it comes back past another. Pairs trades, z-scores, Bollinger bands and RSI all work this way. Setting the dials usually means running the backtest again for every pair of levels.

everyrule reads the prices once and returns the result of every pair, **each one identical to its own backtest**. It is made for this one kind of rule, on a signal that your own trades don't change. For anything else, use a general backtester.

| {{bars}} bars, {{rules}} rules, one CPU core | Time |
|---|---:|
| **everyrule** | **{{t_every}}** |
| Compiled loop that skips from crossing to crossing | {{t_jump}} |
| Compiled loop, one backtest per rule | {{t_loop}} |

The two loops were timed on a sample of rules and scaled up to all of them. These times are from a {{cpu}}. A cloud server took {{s_every}}, {{s_jump}} and {{s_loop}} for the same work. The results were compared with {{checked}} separate backtests. Profit, trades, time held and squared profits all match exactly. vectorbt {{vbt_version}} gives the same profits too. It takes {{vbt_ms}} ms per rule on 100,000 bars, though it also records every order.

## How it works

<img src="assets/how.png" width="100%" alt="Left: a signal over time. Middle: the rules holding a position fill a staircase in the plane of exit against entry. Right: the next bar adds three rectangles to it.">

Put every rule on a map, exit across and entry up. At any moment, the rules that are holding a position fill an area with a staircase edge. A new bar changes that area by a few rectangles. The engine adds the trade's cash to each rectangle, in four additions however many rules are inside, and sums the map once at the end.

The picture comes from physics. In [Preisach's 1935 model](https://doi.org/10.1007/BF01349418), a magnet is a crowd of tiny switches, each with one field strength that flips it up and another that flips it down. A trading rule with an entry and an exit is one of those switches.

## Use it

```
pip install git+https://github.com/chisom-OOO/everyrule
```

```python
import numpy as np
from everyrule import sweep, best, one, luck, overfit

entry = np.linspace(0.5, 4, 200)
exit = np.linspace(-0.5, 3, 200)

s = sweep(signal, price, entry, exit, cost=0.02)   # sell above entry, buy below -entry, close inside exit
s.profit                                           # 200 x 200, one number per rule
s.sharpe(252)                                      # yearly Sharpe ratio of every rule
s.top("sharpe", smooth=3)                          # best rule after averaging over its neighbours

sweep(signal, price, entry, exit, stop=4)          # give up when the signal goes past 4
one(signal, price, 2.0, 0.5)                       # the plain backtest of one rule, to check any number yourself
```

`rule="trend"` swaps buying and selling. `side="long"` or `"short"` keeps one side. `cost` can change from bar to bar, so you can pass half the spread. For RSI, pass `rsi - 50` so that the signal is centred on zero. Trades happen one bar after the signal unless you set `delay=0`.

`best(signal, price)` drops the grid and searches every threshold that could make a difference. With {{bars}} bars that is about {{all_rules}} rules, and it takes {{all_time}}.

## Check the winner

The best of many rules looks good even when there is nothing to find. Two checks are built in, and both are quick because sweeps are.

```python
real, fake, share = luck(price, make_signal, n=1000, entry=entry, exit=exit)   # same moves, random directions
chance, ranks = overfit(sweep(signal, price, entry, exit, folds=16))           # Bailey et al., 2017
```

<img src="assets/results.png" width="100%" alt="Left: time against number of rules. everyrule stays near a tenth of a second while the loops reach minutes. Right: best Sharpe ratio on noise against rules searched, measured and as if rules were independent.">

On prices that are pure noise, the best of {{luck_rules}} rules looks about as good as the best of {{luck_like}} independent tries. Neighbouring rules make mostly the same trades, so a finer grid adds little luck. It also adds little profit: a 300 x 300 grid finds {{grid_share}}% of what the best possible thresholds would have made.

On {{pairs}} pairs of real coins, with 0.1% paid per coin per trade, the best rule of the first half had an average Sharpe ratio of {{p_first}}. The best rule on coin-flip versions of the same prices had {{p_coin}}. In the second half those rules made {{p_later}}.

## Where it doesn't fit

- **Rules that react to their own trades**, such as a stop-loss measured from the price you paid, a time limit, or a size that depends on profit. A stop on the signal itself is covered.
- **Sizes that change smoothly with the signal.** Building a position in steps is covered, because the profit is the sum of the rules for each step.
- **Settings that change the signal**, such as the length of an average. Run one sweep per setting.
- **Exchange replays** with queues and partial fills. Use this first to choose what to replay.
- **Small grids.** Under about 100 rules, the loop that skips between crossings is faster.
- **Drawdown and win rate.** The engine returns figures that add up from bar to bar, and these two don't.
- **Making money.** It tells you quickly how every rule would have done. It can't make one of them good.

## What is new here

The magnet model, the staircase and rectangle sums are all well known. Engineers also use a related count to measure metal fatigue. In about 100 searches we found no earlier method that gives the profit and Sharpe ratio of every two-threshold rule in one pass. The paper lists the closest work. If you know of something closer, please open an issue.

## Run the checks

```
pip install -e ".[research]" pytest
python -m pytest                          # every rule against its own backtest
python tools/benchmark.py                 # speed, about five minutes
python tools/luck_study.py                # noise study
python tools/pairs_study.py crypto1m.pkl  # one-minute closes from github.com/Vitaly007/Bitfinex-historical-data-AND-CryptoCompare-historical-data
python tools/figures.py                   # redraw the figures
python tools/collect.py                   # refresh this page and the paper's numbers
```

## Cite

```bibtex
@software{obidimalor2026everyrule,
  author = {Obidimalor, Chisom},
  title  = {everyrule: every entry and exit threshold in one pass},
  year   = {2026},
  url    = {https://github.com/chisom-OOO/everyrule}
}
```

MIT licence. The demo uses the Fira Sans typeface under the SIL Open Font License.
