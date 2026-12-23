"""
controls -- change one thing at a time, and see what the headline depends on.

`frontier.py` says a fixed spread beats Avellaneda-Stoikov at every risk level
where the two can be compared. It does not say why, and it leaves six easy
objections open. Each of them can be switched on or off here:

  NO INFORMED TRADERS   Are they the reason? A-S's derivation has none in it, so
                        take them out of the market. Their orders go with them:
                        handing those to random traders instead would add 50%
                        more harmless volume, which is a second change.

  PRICE LIMITS          Is the fixed spread living off a quirk of the simulator?
                        A market order pays any price, so on a thin book it
                        reaches quotes far from the touch. Make informed traders
                        stop at fair value and the rest 5 ticks past the touch.

  A CALMER MARKET       Is it the settings? The fair value moves about a tick a
                        step, and the mid is typically 5 ticks away from it, so
                        a quote near the mid is often on the wrong side of it.
                        Let the fair value move half as much.

  TIME IN STEPS         Is the closed form scaled wrongly? The agent's sigma is
                        per step while its clock runs from 1 to 0, so its gamma
                        is not in the paper's units. Count time in steps instead.

  POST-ONLY             Is it the crossing? At a high gamma the skew pushes a
                        quote through the other side of the book, and A-S pays
                        the spread it is meant to earn. Never let it take.

  ITS OWN WIDTH         Is it the skew or the width? Naive's width is picked for
                        P&L while A-S's comes out of the formula. Give A-S the
                        same seven half-spreads to pick from, on the same paths,
                        and leave its skew alone.

Every control fits its own k and picks naive's quote on one set of paths, then
measures on another, the way `frontier.py` does. The paths are the first 50 and
the first 100 of the ones used there, so the first row, with nothing changed, is
the baseline to compare the others with.
"""

import json
import math
import os
import statistics as st

from agent import AvellanedaStoikov, NaiveMM
from flow import FlowParams
from frontier import (GAMMAS, HALF_SPREADS, OUT, SEEDS, TUNE_SEEDS, calibrate_k,
                      compare, print_leads, run_all)

TUNE, TEST = TUNE_SEEDS[:50], SEEDS[:100]
NO_INFORMED = {"informed_frac": 0.0,
               "market_rate": FlowParams.market_rate * (1 - FlowParams.informed_frac)}
LIMITS = {"walk_limit": 5}
CALM = {"value_sigma": 0.5}
FAR = 60                                # a half-spread nobody would quote


class StepClockAS(AvellanedaStoikov):
    """The closed form with time counted in steps, like the volatility it uses.

    gamma is divided by the length of the run, so gamma*(T-t) and the skew stay
    what they were. What changes is the arrival term, (2/gamma)*ln(1 + gamma/k),
    which is 2/k for a gamma that small.
    """
    horizon = 1

    def quotes(self, t: int, horizon: int):
        self.horizon = horizon
        return super().quotes(t, horizon)

    def optimal_spread(self, tau: float) -> float:
        g = self.gamma / self.horizon
        return (self.gamma * (self.sigma ** 2) * tau
                + (2.0 / g) * math.log1p(g / self.k))


class PostOnlyAS(AvellanedaStoikov):
    """The closed form, held one tick short of the other side of the book."""

    def quotes(self, t: int, horizon: int):
        q = super().quotes(t, horizon)
        if q is None:
            return None
        bid, ask = q
        if self.book.best_ask is not None:
            bid = min(bid, self.book.best_ask - 1)
        if self.book.best_bid is not None:
            ask = max(ask, self.book.best_bid + 1)
        return bid, ask


def k_for(gamma: float, half_spread: float) -> float:
    """The k that makes the closed form's arrival term equal to this half-spread
    on each side: (1/gamma)*ln(1 + gamma/k), solved for k."""
    return gamma / math.expm1(gamma * half_spread)


def own_widths(seeds, flow=None) -> dict:
    """For each gamma, the half-spread that earned A-S the most on these paths.

    A-S rounds its quotes outward to whole ticks and naive does not, so for the
    same number A-S ends up 0.3 to 0.7 ticks wider."""
    choices = [(g, h) for g in GAMMAS for h in HALF_SPREADS]
    runs = run_all([(AvellanedaStoikov, {"gamma": g, "k": k_for(g, h)})
                    for g, h in choices], seeds, flow=flow)
    pnl = {c: st.mean(r["total"] for r in rs) for c, rs in zip(choices, runs)}
    return {g: max(HALF_SPREADS, key=lambda h: pnl[g, h]) for g in GAMMAS}


CONTROLS = (                            # name, flow, agent, picks its own width
    ("nothing changed", {}, AvellanedaStoikov),
    ("no informed traders", NO_INFORMED, AvellanedaStoikov),
    ("price limits on market orders", LIMITS, AvellanedaStoikov),
    ("fair value moves half as much", CALM, AvellanedaStoikov),
    ("time counted in steps", {}, StepClockAS),
    ("A-S post-only", {}, PostOnlyAS),
    ("A-S picks its own width", {}, AvellanedaStoikov, True),
)


def control(name: str, flow: dict, a_s, own_width: bool = False) -> dict:
    widths = own_widths(TUNE, flow) if own_width else {}
    fitted = None if own_width else calibrate_k(seeds=TUNE, flow=flow)["k"]
    k = {g: k_for(g, h) for g, h in widths.items()} or fitted
    _, points, leads = compare(k, TUNE, TEST, flow, a_s)
    levels = [row | {"as_half_spread": widths.get(row["gamma"]),
                     "as_pnl": p.pnl, "as_pnl_se": p.pnl_se, "as_inv_rms": p.inv_rms,
                     "as_spread": p.spread, "as_adverse": p.adverse,
                     "as_adverse_informed": p.adverse_informed,
                     "as_adverse_makers": p.adverse_makers}
              for row, p in zip(leads, (p for p in points if p.label == "A-S"))]
    return {"name": name, "k": fitted, "levels": levels}


def main():
    os.makedirs(OUT, exist_ok=True)
    results = []
    for name, *change in CONTROLS:
        c = control(name, *change)
        results.append(c)
        print(f"\n{name.upper()}")
        print("  k " + (f"fitted at {c['k']:.3f}" if c["k"] else "set by half-spreads "
                        + ", ".join(str(r["as_half_spread"]) for r in c["levels"])))
        for title, key in (("A-S P&L", "as_pnl"), ("+/-", "as_pnl_se"),
                           ("inv rms", "as_inv_rms"), ("spread", "as_spread"),
                           ("adverse", "as_adverse"),
                           ("  informed", "as_adverse_informed"),
                           ("  makers", "as_adverse_makers")):
            print(f"    {title:<12}" + "".join(f"{r[key]:>8.0f}" for r in c["levels"]))
        print_leads(c["levels"], len(TEST))

    print(f"\nNAIVE AT HALF-SPREAD {FAR}, WHICH NOBODY WOULD QUOTE")
    far = {}
    for name, flow in (("any price", {}), ("price limits", LIMITS)):
        (runs,) = run_all([(NaiveMM, {"half_spread": FAR})], TEST, flow=flow)
        far[name] = st.mean(r["total"] for r in runs)
        print(f"  {name:<13} P&L {far[name]:.0f}")

    with open(os.path.join(OUT, "controls.json"), "w", encoding="utf-8") as fh:
        json.dump({"controls": results, "far_quote_pnl": far,
                   "tune_seeds": f"{TUNE[0]}-{TUNE[-1]}",
                   "seeds": f"{TEST[0]}-{TEST[-1]}"}, fh, indent=2)
    print("\n  wrote reports/controls.json")


if __name__ == "__main__":
    main()
