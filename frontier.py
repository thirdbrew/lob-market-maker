"""
frontier -- the risk/return curve each agent can reach, and whether A-S earns its k.

WHY A FRONTIER AND NOT A HEAD-TO-HEAD. Comparing one Avellaneda-Stoikov agent
against one naive agent compares two arbitrary parameter choices, not two
strategies. The earlier run had A-S quoting ~1.3 ticks against naive's 4: it
filled twice as often, ate the adverse selection, and lost. That says nothing
about inventory control -- it says a tight quoter gets picked off.

So sweep BOTH families over their own risk knob (gamma for A-S, half-spread for
naive) and plot what each can actually reach in (inventory risk, P&L) space. A
strategy is better only if its curve sits above the other's at matched risk.

CALIBRATING k, WHICH WAS PREVIOUSLY A GUESS. The A-S spread carries a term
(2/gamma)*ln(1 + gamma/k), where k is the decay rate of fill intensity in
distance from the mid. The model ASSUMES

    lambda(delta) = A * exp(-k * delta)

and k was set to 1.5 out of the air, which is what put the spread at 1.3 ticks.
`calibrate_k` measures it instead: quote at a fixed distance, count fills per
step, repeat across distances, and regress log-intensity on distance. The slope
is -k.

That measurement is also a TEST OF THE FLOW. If log-intensity is not close to
linear in distance, this simulator does not satisfy the assumption A-S is derived
under, and the closed form is being applied outside its own model. The R^2 is
reported for exactly that reason rather than quietly discarded. So is the decay
between each pair of distances, because a shape that is not exponential at all
can still score 0.91 (see `local_decay`).

TWO SETS OF PATHS. Every seed draws its own price path and its own order flow. k
is fitted and naive's quote is picked on `TUNE_SEEDS`. The frontier and the leads
are measured on `SEEDS`, which played no part in either.

ONLY NAIVE'S WIDTH IS PICKED FOR P&L. A-S gets its width from the formula, out of
a k that is fitted to how often quotes fill. That is the question here: can the
formula stand in for the picking? `controls.py` lets A-S pick its width as well.

INVENTORY RISK IS THE SIZE OF THE POSITION, as a root mean square over the run.
It used to be the standard deviation around the run's own mean, which says that a
maker sitting on 30 units all day carries no risk. The naive maker sits on its
positions and A-S at a high gamma does not, so that measure flattered naive. The
count of wins is reported by both.

WHAT THIS STILL DOES NOT PROVE. The flow and both agents were written by the same
person. A frontier drawn here describes these assumptions, not any real market.
What it legitimately shows is the SHAPE of the tradeoff and whether the closed
form reaches a better one than a fixed spread.
"""

from __future__ import annotations

import json
import math
import os
import statistics as st
from dataclasses import dataclass, field
from multiprocessing import Pool

from agent import AvellanedaStoikov, NaiveMM
from evaluate import decompose, simulate
from flow import FlowParams

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "reports")

TUNE_SEEDS = tuple(range(1, 101))       # to fit k and to pick naive's quote
SEEDS = tuple(range(1001, 1201))        # to measure everything that is reported
STEPS = 6000

GAMMAS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
HALF_SPREADS = (1, 2, 3, 4, 6, 8, 12)


# ------------------------------------------------------------------------- runs
def rms(xs) -> float:
    return math.sqrt(sum(x * x for x in xs) / len(xs))


def run_one(job) -> dict:
    """One simulation. Top-level, so that a worker process can import it."""
    cls, kw, seed, steps, flow = job
    res = simulate(lambda b: cls(b, **kw), seed=seed, steps=steps,
                   flow_params=FlowParams(seed=seed, **flow))
    path = res.inventory_path
    return decompose(res) | {"inv_rms": rms(path), "inv_sd": st.pstdev(path)}


def run_all(agents, seeds, steps=STEPS, flow=None) -> list[list[dict]]:
    """Every agent on every seed, one process per core. A list of runs per agent."""
    jobs = [(cls, kw, s, steps, flow or {}) for cls, kw in agents for s in seeds]
    with Pool() as pool:
        runs = pool.map(run_one, jobs, chunksize=4)
    n = len(seeds)
    return [runs[i:i + n] for i in range(0, len(runs), n)]


def standard_error(xs) -> float:
    return st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")


# ------------------------------------------------------------------ calibration
def calibrate_k(distances=(1, 2, 3, 4, 6, 8), seeds=TUNE_SEEDS,
                steps=3000, flow=None) -> dict:
    """Measure the decay rate of fill intensity in distance from the mid.

    Quote symmetrically at `delta` ticks, count filled units per step, and
    regress log(intensity) on delta by ordinary least squares. Slope = -k.
    """
    runs = run_all([(NaiveMM, {"half_spread": d}) for d in distances],
                   seeds, steps, flow)
    rows = [(d, st.mean(r["volume"] / steps for r in rs))
            for d, rs in zip(distances, runs)]

    out = fit_exponential(rows)
    out["rows"] = rows
    return out


def fit_exponential(rows) -> dict:
    """Fit lambda(d) = A * exp(-k*d) by OLS on log-intensity. Returns k, A, R^2.

    Split out from `calibrate_k` so the arithmetic can be tested against data
    with a known k, rather than only against whatever the simulator happens to
    produce -- a calibration that is only ever checked on its own output is not
    checked.
    """
    pts = [(d, r) for d, r in rows if r > 0]
    if len(pts) < 3:
        return {"k": 1.5, "A": float("nan"), "r2": float("nan"),
                "usable": len(pts)}

    xs = [d for d, _ in pts]
    ys = [math.log(r) for _, r in pts]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return {"k": 1.5, "A": float("nan"), "r2": float("nan"), "usable": n}
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx

    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot else float("nan")
    return {"k": -slope, "A": math.exp(intercept), "r2": r2, "usable": n}


def local_decay(rows) -> list[float]:
    """The decay rate between each pair of neighbouring distances. An exponential
    has the same rate everywhere, and that is what R^2 does not show."""
    pts = [(d, r) for d, r in rows if r > 0]
    return [math.log(r0 / r1) / (d1 - d0)
            for (d0, r0), (d1, r1) in zip(pts, pts[1:])]


# --------------------------------------------------------------------- frontier
@dataclass
class Point:
    label: str
    param: float
    inv_rms: float
    pnl: float
    spread: float
    adverse: float
    inventory: float
    fills: float
    adverse_informed: float = 0.0   # the part informed traders caused
    adverse_makers: float = 0.0     # the part noise makers crossing us caused
    informed: float = 0.0           # share of units traded with informed traders
    inv_sd: float = 0.0             # the old measure of risk, around the run's mean
    pnl_se: float = 0.0
    pnls: list = field(default_factory=list, repr=False)    # one per path


def point(label, param, runs) -> Point:
    def mean(key):
        return st.mean(r[key] for r in runs)

    pnls = [r["total"] for r in runs]
    units = sum(r["volume"] for r in runs)
    informed = sum(r["informed_share"] * r["volume"] for r in runs)
    return Point(label, param, mean("inv_rms"), mean("total"), mean("spread"),
                 mean("adverse"), mean("inventory"), mean("fills"),
                 mean("adverse_informed"), mean("adverse_makers"),
                 informed=informed / units if units else 0.0, inv_sd=mean("inv_sd"),
                 pnl_se=standard_error(pnls), pnls=pnls)


def sweep(k, seeds, flow=None, a_s=AvellanedaStoikov) -> list[Point]:
    """Both families over their risk knobs. `k` is one number, or one per gamma."""
    ks = k if isinstance(k, dict) else dict.fromkeys(GAMMAS, k)
    configs = ([("A-S", g, a_s, {"gamma": g, "k": ks[g]}) for g in GAMMAS]
               + [("naive", h, NaiveMM, {"half_spread": h}) for h in HALF_SPREADS])
    runs = run_all([(cls, kw) for _, _, cls, kw in configs], seeds, flow=flow)
    return [point(label, param, rs)
            for (label, param, _, _), rs in zip(configs, runs)]


def compare(k, tune=TUNE_SEEDS, test=SEEDS, flow=None, a_s=AvellanedaStoikov):
    """Pick naive's quotes on `tune`, score them on `test`. Returns the points on
    `tune`, the points on `test`, and naive's lead at each A-S risk level."""
    if set(tune) & set(test):
        raise ValueError("a path that helped pick the quote cannot score it")
    picked = sweep(k, tune, flow, a_s)
    points = sweep(k, test, flow, a_s)
    return picked, points, held_out_leads(picked, points)


def dominates(a: list[Point], b: list[Point]) -> dict:
    """At each of b's risk levels, is a's best P&L at no more risk higher?

    a's best is picked on the same paths that score it, which flatters a. So this
    only backs up the count that goes against the headline; naive's own count
    comes from `held_out_leads`."""
    wins = 0
    checked = 0
    for pb in b:
        cands = [p for p in a if p.inv_rms <= pb.inv_rms]
        if not cands:
            continue
        checked += 1
        wins += max(c.pnl for c in cands) > pb.pnl
    return {"checked": checked, "wins": wins}


def held_out_leads(tune: list[Point], test: list[Point],
                   risk: str = "inv_rms") -> list[dict]:
    """At each A-S risk level, how far ahead is naive's best quote?

    The best of seven quotes always looks good on the paths that chose it. So the
    quote is picked on `tune` -- the most P&L at no more inventory risk than A-S
    -- and its lead is measured on `test`, path by path.
    """
    scored = {(p.label, p.param): p for p in test}
    rows = []
    for a in (p for p in tune if p.label == "A-S"):
        row = {"gamma": a.param, "half_spread": None, "lead": None, "se": None,
               "paths_ahead": None}
        safe = [p for p in tune if p.label == "naive"
                and getattr(p, risk) <= getattr(a, risk)]
        if safe:
            pick = max(safe, key=lambda p: p.pnl).param
            diff = [n - s for n, s in zip(scored["naive", pick].pnls,
                                          scored["A-S", a.param].pnls)]
            row |= {"half_spread": pick, "lead": st.mean(diff),
                    "se": standard_error(diff),
                    "paths_ahead": sum(d > 0 for d in diff)}
        rows.append(row)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)

    print("CALIBRATING k -- the A-S arrival-intensity decay, previously a guess")
    print("=" * 68)
    cal = calibrate_k()
    print(f"  {'distance':>10}{'fills/step':>14}")
    for d, r in cal["rows"]:
        print(f"  {d:>10}{r:>14.4f}")
    print(f"\n  fitted lambda(d) = {cal.get('A', float('nan')):.3f} * "
          f"exp(-{cal['k']:.3f} * d)")
    print(f"  k = {cal['k']:.3f}   R^2 = {cal['r2']:.3f}   (was guessed at 1.5)")
    cal["local_decay"] = local_decay(cal["rows"])
    print("  decay between neighbouring distances: "
          + "  ".join(f"{x:.2f}" for x in cal["local_decay"]))
    if cal["r2"] < 0.90:
        print("  ** R^2 below 0.90: this flow does not cleanly satisfy the")
        print("     exponential-arrival assumption A-S is derived under. The")
        print("     closed form is being applied outside its own model, and that")
        print("     belongs in the write-up, not in a footnote.")
    else:
        print("  ** The exponential-arrival assumption is close enough to use, and")
        print("     only that: an exact one would decay at one rate throughout.")

    k = cal["k"]
    print("\n\nFRONTIER -- each family swept over its own risk knob")
    print("=" * 68)
    picked, pts, leads = compare(k)
    print(f"  mean over {len(SEEDS)} price paths. 'informed' and 'makers' are what those")
    print("  two cost it; the rest of 'adverse' is random orders and its own crossings")
    print(f"  {'agent':>7}{'param':>7}{'inv rms':>9}{'P&L':>9}{'+/-':>6}"
          f"{'spread':>8}{'adverse':>9}{'informed':>10}{'makers':>8}"
          f"{'invent':>8}{'fills':>7}{'inf units':>11}")
    for p in pts:
        print(f"  {p.label:>7}{p.param:>7g}{p.inv_rms:>9.1f}{p.pnl:>9.0f}"
              f"{p.pnl_se:>6.0f}{p.spread:>8.0f}{p.adverse:>9.0f}"
              f"{p.adverse_informed:>10.0f}{p.adverse_makers:>8.0f}"
              f"{p.inventory:>8.0f}{p.fills:>7.0f}{p.informed:>11.0%}")

    print(f"\n  naive's quote at each A-S risk level, picked on "
          f"{len(TUNE_SEEDS)} other paths:")
    print_leads(leads, len(SEEDS))
    d2 = wins(leads)
    by_sd = wins(held_out_leads(picked, pts, "inv_sd"))
    d1 = dominates([p for p in pts if p.label == "A-S"],
                   [p for p in pts if p.label == "naive"])
    print(f"  naive beats A-S at {d2['wins']} of A-S's {d2['levels']} risk levels, "
          f"and {d2['levels'] - d2['checked']} cannot be compared")
    print(f"  with risk as a standard deviation: {by_sd['wins']} of {by_sd['levels']}, "
          f"and {by_sd['levels'] - by_sd['checked']} cannot be compared")
    print(f"  A-S beats naive at {d1['wins']}/{d1['checked']} of naive's risk levels")

    with open(os.path.join(OUT, "frontier.json"), "w", encoding="utf-8") as fh:
        json.dump({"calibration": {kk: vv for kk, vv in cal.items() if kk != "rows"},
                   "calibration_rows": cal["rows"],
                   "points": [{kk: vv for kk, vv in p.__dict__.items()
                               if kk != "pnls"} for p in pts],
                   "as_beats_naive": d1, "naive_beats_as": d2,
                   "naive_beats_as_by_sd": by_sd, "leads": leads,
                   "tune_seeds": f"{TUNE_SEEDS[0]}-{TUNE_SEEDS[-1]}",
                   "seeds": f"{SEEDS[0]}-{SEEDS[-1]}", "steps": STEPS}, fh, indent=2)
    print(f"\n  wrote reports/frontier.json")
    return cal, pts


def wins(leads: list[dict]) -> dict:
    """At how many A-S risk levels is naive ahead, and how many can be compared?"""
    known = [r["lead"] for r in leads if r["lead"] is not None]
    return {"levels": len(leads), "checked": len(known),
            "wins": sum(x > 0 for x in known)}


def print_leads(leads: list[dict], paths: int) -> None:
    for r in leads:
        if r["lead"] is None:
            print(f"    gamma {r['gamma']:<6g} no naive quote carries that little risk")
        else:
            print(f"    gamma {r['gamma']:<6g} half-spread {r['half_spread']:<3g} leads by "
                  f"{r['lead']:>6.0f} +/- {r['se']:<4.0f} ahead on "
                  f"{r['paths_ahead']}/{paths} paths")


if __name__ == "__main__":
    main()
