# Limit Order Book & Market Making

[![tests](https://github.com/thirdbrew/lob-market-maker/actions/workflows/tests.yml/badge.svg)](https://github.com/thirdbrew/lob-market-maker/actions/workflows/tests.yml)

A price-time-priority matching engine. A synthetic market with informed traders. Two market makers (naive, Avellaneda-Stoikov closed form). Compared on a risk/return frontier, rather than head-to-head.

---

## The finding

**The naive fixed spread dominates Avellaneda-Stoikov on all 7 of A-S's risk levels.**

![Risk/return frontier](reports/fig2_frontier.png)

It is not a bug in the code. γ works as expected by the model. On the controlled setup in `test_agent.py`, standard deviation of inventory decreases from **63.6 at γ=0.0001 to 7.1 at γ=3**. On the 7 risk levels on the frontier, standard deviation of inventory decreases from 27.8 to 7.0, with a single bump at γ=0.3. The closed form is implemented and it works.

But it still loses. And the P&L decomposition tells us why in a single line. **Adverse selection.**

![Adverse selection](reports/fig3_adverse_selection.png)

The naive maker, quoting 6-12 half-spread, executes ~40 times (rather than ~400). Its adverse selection becomes **positive** (+112, +79, +99). It is never picked off, because it is never at the touch when an informed trader arrives. A-S can't do that. Its spread is pinned by the closed form to ~3.2 ticks. And the inventory skew keeps pulling it back toward the mid.

**Avellaneda-Stoikov's derivation doesn't have any informed traders.** Arrival intensity is a function of distance to the mid, and nothing else. There is no information asymmetry anywhere in the model. This is not a refutation of the paper. This is a demonstration that a spread optimized for inventory risk is not robust to a cost that wasn't priced in the optimization. In a market with 35% informed flow, the winning move is to barely quote. No amount of tuning of γ can get you there.

## Calibrating k, which most implementations guess

The A-S spread includes a term `(2/γ)·ln(1 + γ/k)`. `k` is the decay rate of fill intensity with distance to mid. The model *assumes* `λ(δ) = A·e^(−kδ)`. This is measurable here, so it is measured.

![Calibration](reports/fig1_calibration.png)

```
fitted  λ(d) = 0.720 · exp(-0.630 · d)
k = 0.630     R² = 0.938     (guessed at 1.5)
```

Two things come out of this. The exponential arrival assumption **holds** on this flow (R²=0.938). So the closed form is being used within its own model. And the guess was wrong by 2.4×. This had the A-S spread less than half its calibrated width. The earlier "A-S loses" runs were partly measuring a bad constant. So the frontier was worth building.

## The decomposition, which is the point of the project

Most public LOB projects plot a P&L curve and leave it at that. It is not possible to tell from this number whether a maker was paid for liquidity, or got lucky with a drifting position. This splits it into three terms that sum to **exactly** the total:

```
total = Σ sᵢ(mᵢ − pᵢ)      spread capture      paid to provide liquidity
      + Σ sᵢ(vᵢ − mᵢ)      adverse selection   cost of being there when
                                               someone informed arrived
      + Σ sᵢ(V  − vᵢ)      inventory           mark-to-market on what you carried
```

It telescopes, so it is possible to test the identity rather than assert it. Two tests do exactly that.

It earned its place on the first run:

```
naive, half-spread 2      total +2,549
  spread capture          +1,650
  adverse selection       −3,974
  inventory               +4,872
```

A P&L curve would call that a profitable market maker. **It wasn't paid for liquidity. It was lucky on a drifting position.**

The choice of measurement horizon is shown, not hidden. Across h=10…160, total is fixed at 2,549. Adverse/inventory boundary moves from −4,580/+5,479 to −2,490/+3,388.

## What this does not prove

**The order flow and both agents were written by the same person.** Any P&L here is a property of those assumptions, not evidence of an edge in any real market. The simulator is not calibrated to any instrument. Arrival rates, depth profile, informed fraction were selected to give a book that behaves plausibly.

What it legitimately shows is the *shape* of the tradeoff. And where a result comes from.

## Five modules, four bugs found by mutation testing

Four of the five modules had a defect, which the test suite cleanly passed over. Until a mutant revealed it. Not found by reading the code.

1. **`book.py`: self-match guard on the wrong entity.** It compared *order ids*. This is dead code. Taker gets a fresh id and matches before it rests. The real case is participant-level. *Then the first fix was also wrong*. Pure skip policy left the book **crossed**. So it's now skip-then-cancel-newest, like CME.
2. **`flow.py`: owner collision. It silenced all uninformed flow.** Noise makers and uninformed takers had the same owner id. So self-trade prevention didn't allow any uninformed market orders. 0 fills on 6,000 steps. All other statistics looked healthy.
3. **`agent.py`: two volatility estimators. They silently disabled inventory control.** Sample standard deviation *overflowed a float* (squaring a 120-tick liquidity gap is not measuring volatility). Then MAD, the textbook robust fix, was **degenerate**. Mid is unchanged 2 steps in 3. So median=0, MAD=0. σ is pinned to its floor on 49 of 49 samples. Winsorised now.
4. **`evaluate.py`: adverse selection measured against the wrong series.** Swapped latent value for observed mid. This survived all tests. Because the identity telescopes either way. You measure "did the market move against me" against the mid. You measure "was my counterparty informed" against the latent value.
5. **`frontier.py`: caught clean**. 6/6 mutants. Three of them on the dominance rule that the headline conclusion depends on.

And the market itself was degenerate before it worked. Noise makers were just posting around the observed mid. So **no participant had any opinion about value**. It ran away, past 200 ticks, on all 8 depth/churn configurations I tried. Makers now have a *noisy view* of value. Standard noisy-rational-expectations setup.

## Layout

```
book.py            price-time priority engine; integer ticks, lazy heap deletion
flow.py            informed + uninformed order flow, noisy-view makers
agent.py           NaiveMM and AvellanedaStoikov; the agent never sees fair value
evaluate.py        the three-way P&L decomposition
frontier.py        k calibration + the risk/return sweep
bench_book.py      throughput
plot_frontier.py   the three figures
test_*.py          56 tests
```

**Engine throughput** (CPython 3.12, single core, 200k events). Resting 528K/s, Crossing 441K/s, **Mixed 236K/s**: 70% limit / 20% cancel / 10% market around a drifting mid. Closest of the three to real flow.

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q          # 56 tests
python bench_book.py         # throughput
python evaluate.py           # the decomposition + horizon sensitivity
python frontier.py           # calibrate k, sweep both families  (~4 min)
python plot_frontier.py      # figures
```

## References

Avellaneda & Stoikov (2008), *High-frequency trading in a limit order book*,
Quantitative Finance 8(3).
