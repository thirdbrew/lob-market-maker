# Limit Order Book & Market Making

[![tests](https://github.com/thirdbrew/lob-market-maker/actions/workflows/tests.yml/badge.svg)](https://github.com/thirdbrew/lob-market-maker/actions/workflows/tests.yml)

A price-time-priority matching engine. A synthetic market with informed traders. Two market makers (naive, Avellaneda-Stoikov closed form). Compared on a risk/return frontier, rather than head-to-head.

---

## The finding

**A naive fixed spread beats the Avellaneda-Stoikov closed form at 6 of A-S's 7 risk levels. The 7th can't be compared.**

![Risk/return frontier](reports/fig2_frontier.png)

| γ | A-S risk | A-S P&L | Naive half-spread | Naive leads by |
|---|---|---|---|---|
| 0.003 | 57.7 | −1,197 ± 438 | 4 | 1,871 ± 433 |
| 0.01 | 49.9 | −1,089 ± 346 | 4 | 1,763 ± 351 |
| 0.03 | 31.9 | −989 ± 206 | 4 | 1,664 ± 248 |
| 0.1 | 16.7 | −1,355 ± 107 | 6 | 1,925 ± 137 |
| 0.3 | 17.2 | −1,853 ± 99 | 6 | 2,423 ± 129 |
| 1 | 10.1 | −2,028 ± 68 | 8 | 2,415 ± 86 |
| 3 | 6.9 | −5,170 ± 134 | none carries that little risk |  |

Means over 200 simulated price paths, ± one standard error. Risk is the typical size of the position (root mean square). The naive quote is picked on 100 *other* paths: the one that earned the most there, with no more risk than A-S. On a single path it is less clear. At the two lowest γ, naive is ahead on only 104 and 115 of the 200.

The other way round, A-S beats naive at 2 of naive's 7 risk levels: the two tightest quotes, half-spreads 1 and 2.

An earlier version of this README said 7 of 7. It measured risk as the standard deviation around the run's own mean. That hides a position that is held all day. By that measure it is still 7 of 7.

The inventory control is not the problem. γ works as expected by the model. On the controlled setup in `test_agent.py`, standard deviation of inventory decreases from **79.7 at γ=0.001 to 7.7 at γ=3**. On the 7 risk levels on the frontier, the typical position decreases from 57.7 to 6.9, with a single bump at γ=0.3. (Its γ is not in the paper's units, and that makes the losses at γ=0.3 and above bigger. More on that below.)

But it still loses. And the P&L decomposition shows where the money goes in a single line. **Adverse selection.**

![Adverse selection](reports/fig3_adverse_selection.png)

Up to γ=1, A-S earns 2,000 to 2,600 per run in spread. It gives back 3,100 to 4,700 in adverse selection. The naive quotes in the table (4, 6 and 8) execute 20 to 89 times per run, against 319 to 639. Their adverse selection is small (−302, −8 and +44). At all 6 levels, the difference in adverse selection is bigger than the whole gap in P&L.

The naive maker still gets picked off. Informed traders are 16% to 23% of the units it trades at those quotes, against 21% to 25% for A-S. But they cost it only 55 to 403 per run. They cost A-S 1,700 to 2,600. A-S can't quote that wide. The term that sets its width, `(2/γ)·ln(1 + γ/k)`, is never more than 2/k = 3.3 ticks from bid to ask. That is 1.6 on each side. And the inventory skew moves one of the two quotes even closer to the mid.

**Avellaneda-Stoikov's derivation doesn't have any informed traders.** Arrival intensity is a function of distance to the mid, and nothing else. There is no information asymmetry anywhere in the model. This market has two kinds of it. Informed traders see fair value, and take a stale quote. Noise makers have a noisy view of fair value. So when a new quote of theirs crosses ours, they know something too. Up to γ=1, they cost A-S another 1,400 to 3,300.

This is not a refutation of the paper. This is a demonstration that a spread optimized for inventory risk is not robust to a cost that wasn't priced in the optimization. No amount of tuning of γ can get you there. Picking the width can.

## The skew works. The width doesn't.

`controls.py` changes one thing at a time and runs the comparison again. It picks on 50 of the paths used for picking above, and scores on 100 of the 200:

| One change | A-S P&L at γ=0.1 | Naive leads there by | Naive ahead at |
|---|---|---|---|
| Nothing | −1,185 ± 155 | 1,855 ± 191 | 6 of 6 |
| No informed traders | −1,904 ± 220 | 2,564 ± 240 | 7 of 7 |
| Market orders have a price limit | −2,477 ± 261 | 3,090 ± 276 | 7 of 7 |
| Fair value moves about half as much | 533 ± 45 | −248 ± 71 | 5 of 6 |
| Time counted in steps | −1,084 ± 201 | 1,851 ± 262 | 5 of 5 |
| A-S never crosses the book | −1,168 ± 150 | 1,838 ± 187 | 7 of 7 |
| A-S picks its own width | 700 ± 81 | −288 ± 114 | 0 of 4 |

Where the last column has fewer than 7 levels, no naive quote carries as little risk as A-S at the others.

- **Picking the width closes the gap.** Naive's half-spread is picked for P&L. A-S's comes out of the formula, and `k` only says how often a quote fills. It doesn't say what the fill costs. Give A-S the same seven half-spreads to pick from, on the same paths, and it makes money at every γ (342 to 700). Naive is not ahead at any of the 4 levels that can be compared.
- **The skew does its job.** With its own pick, A-S quotes a half-spread of 4 both at γ=0.003 and at γ=0.3. The typical position goes from 10.6 to 7.5. P&L stays about the same (602 ± 127 and 681 ± 66).
- **Taking the informed traders out doesn't save A-S.** The noise makers pick it off instead. At γ=0.1 they cost it 3,889 per run, up from 1,443.
- **Price limits don't either.** Market orders here pay any price, which could favour wide quotes. Limit them, and naive leads by more.
- **Neither does fixing the clock.** The agent's σ is per step, but its clock runs from 1 to 0. So its γ is not in the paper's units. Counting time in steps cuts the loss at γ=3 from 5,026 to 701, and at γ=1 from 2,005 to 406. Naive still leads wherever the two can be compared.
- **A calmer market mostly does.** Let fair value move about half as much, and A-S makes money up to γ=0.3. It is ahead at γ=0.1. Naive is clearly ahead only at γ=1. The rest is within about 2 standard errors.
- **Crossing the book is about half of the loss at γ=3.** Never crossing cuts it from 5,026 to 2,699. At lower γ it changes little.

## Calibrating k, which most implementations guess

The A-S spread includes a term `(2/γ)·ln(1 + γ/k)`. `k` is the decay rate of fill intensity with distance to mid. The model *assumes* `λ(δ) = A·e^(−kδ)`. This is measurable here, so it is measured.

![Calibration](reports/fig1_calibration.png)

```
fitted  λ(d) = 0.751 · exp(-0.609 · d)
k = 0.609     R² = 0.942     (guessed at 1.5)
```

Two things come out of this. The exponential arrival assumption holds only **roughly** on this flow. R²=0.942 looks fine, but the decay is 1.15 per tick between 1 and 2 ticks, and 0.33 between 6 and 8. One k is a compromise. And the guess was wrong by 2.5×. This had the A-S spread at about half its calibrated width. The earlier "A-S loses" runs were partly measuring a bad constant. So the frontier was worth building.

## The decomposition, which is the point of the project

Most public LOB projects plot a P&L curve and leave it at that. It is not possible to tell from this number whether a maker was paid for liquidity, or got lucky with a drifting position. This splits it into three terms that sum to **exactly** the total:

```
total = Σ sᵢ(mᵢ − pᵢ)      spread capture      paid to provide liquidity
      + Σ sᵢ(vᵢ − mᵢ)      adverse selection   cost of being there when
                                               someone informed arrived
      + Σ sᵢ(V  − vᵢ)      inventory           mark-to-market on what you carried
```

`mᵢ` is the mid just before the order that made the trade. `vᵢ` is fair value 40 steps later. It telescopes, so it is possible to test the identity rather than assert it. Two tests do exactly that.

It earns its place on one maker and two price paths:

```
naive, half-spread 2      seed 11     seed 12     mean of 200
total                     −16,600      +3,443          −3,040
  spread capture           +2,208      +2,458          +2,347
  adverse selection        −6,995      −5,877          −4,438
  inventory               −11,813      +6,862            −949
```

On seed 12, a P&L curve would call that a profitable market maker. **It wasn't paid for liquidity. It was lucky on a drifting position.** Spread capture and adverse selection together come to −3,419. On seed 11 the same maker was unlucky. What it earned in spread is about the same both times.

The choice of measurement horizon is shown, not hidden. On seed 11, across h=10…160, total is fixed at −16,600. Adverse/inventory boundary moves from −6,333/−12,475 to −8,427/−10,381.

## What this does not prove

**The order flow and both agents were written by the same person.** Any P&L here is a property of those assumptions, not evidence of an edge in any real market. The simulator is not calibrated to any instrument. Arrival rates, depth profile, informed fraction were selected to give a book that behaves plausibly.

**The result depends on the settings.** 35% of the market orders come from informed traders. The mid is typically about 5 ticks away from fair value, so a quote near the mid is often on the wrong side of it. In a calmer market, most of naive's lead goes away (see above).

**The simulator also pays quotes nobody would post.** Market orders pay any price, so on a thin book they reach quotes far from the touch. A quote 60 ticks out earns 1,971, more than anything in the sweep. With price limits it earns 251. The naive quotes that win above don't live off that. With price limits they still win.

What it legitimately shows is the *shape* of the tradeoff. And where a result comes from.

## Five modules, four bugs found by mutation testing

Four of the five modules had a defect, which the test suite cleanly passed over. Until a mutant revealed it. Not found by reading the code.

1. **`book.py`: self-match guard on the wrong entity.** It compared *order ids*. This is dead code. Taker gets a fresh id and matches before it rests. The real case is participant-level. *Then the first fix was also wrong*. Pure skip policy left the book **crossed**. So it's now skip-then-cancel-newest, like CME.
2. **`flow.py`: owner collision. It silenced all uninformed flow.** Noise makers and uninformed takers had the same owner id. So self-trade prevention didn't allow any uninformed market orders. 0 fills on 6,000 steps. All other statistics looked healthy.
3. **`agent.py`: two volatility estimators. They silently disabled inventory control.** Sample standard deviation *overflowed a float* (squaring a 120-tick liquidity gap is not measuring volatility). Then MAD, the textbook robust fix, was **degenerate**. Mid is unchanged 2 steps in 3. So median=0, MAD=0. σ is pinned to its floor on 49 of 49 samples. Winsorised now.
4. **`evaluate.py`: adverse selection measured against the wrong series.** Swapped latent value for observed mid. This survived all tests. Because the identity telescopes either way. You measure "did the market move against me" against the mid. You measure "was my counterparty informed" against the latent value.
5. **`frontier.py`: caught clean**. 6/6 mutants. Three of them on the dominance rule that the headline depended on then.

Four more got past the mutants. A mutant tests the tests, and these were in the experiment:

- **`agent.py`: trades made by our own crossing quotes were never booked.** The ledger only watched orders that rested. At γ=3 the agent believed it held +4 units. The book said +631.
- **`flow.py`: every seed ran on the same price path.** So 4 seeds were 4 draws of order flow on one market. On that path, the half-spread 2 maker on seed 11 made +2,549. On a path of its own it makes −16,600.
- **`evaluate.py`: the mid was read one step after the fill.** By then the trade had moved it. On seed 11 a maker quoting 2 ticks out was shown earning 1.2 per unit. It earns 1.8.
- **`frontier.py`: risk was how much the position moved, not how big it was.** Sitting on 30 units all day counted as no risk.

With all four fixed, naive still wins wherever the two can be compared. But every number changed.

And the market itself was degenerate before it worked. Noise makers were just posting around the observed mid. So **no participant had any opinion about value**. It ran away, past 200 ticks, on all 8 depth/churn configurations I tried. Makers now have a *noisy view* of value. Standard noisy-rational-expectations setup.

## Layout

```
book.py            price-time priority engine; integer ticks, lazy heap deletion
flow.py            informed + uninformed order flow, noisy-view makers
agent.py           NaiveMM and AvellanedaStoikov; the agent never sees fair value
evaluate.py        the three-way P&L decomposition
frontier.py        k calibration + the risk/return sweep
controls.py        six controls: change one thing, run it again
bench_book.py      throughput
plot_frontier.py   the three figures
test_*.py          98 tests
```

**Engine throughput** (CPython 3.12, single core, 200k events). Resting 528K/s, Crossing 441K/s, **Mixed 236K/s**: 70% limit / 20% cancel / 10% market around a drifting mid. Closest of the three to real flow.

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q          # 98 tests
python bench_book.py         # throughput
python evaluate.py           # the decomposition + horizon sensitivity
python frontier.py           # calibrate k, sweep both families  (~15 min on 8 cores)
python controls.py           # the six controls  (~70 min on 8 cores)
python plot_frontier.py      # figures
```

## References

Avellaneda & Stoikov (2008), *High-frequency trading in a limit order book*,
Quantitative Finance 8(3).