"""
test_controls -- each control must change the one thing it says it changes.

The first version of the no-informed-traders control did not. It turned their
orders into random ones, the makers collected 50% more harmless volume, and A-S
looked as if it had been rescued.
"""

import math
import random
import statistics as st

import pytest

import controls
from agent import AvellanedaStoikov
from book import Book, Side
from controls import NO_INFORMED, PostOnlyAS, StepClockAS, k_for, own_widths
from evaluate import simulate
from flow import FairValue, Flow, FlowParams
from frontier import GAMMAS, HALF_SPREADS, Point


def _ready(cls, **kw):
    """An agent on a quiet book, with a volatility history and a long position."""
    b = Book()
    b.limit(Side.BID, 9_990, 20, owner=1)
    b.limit(Side.ASK, 10_010, 20, owner=1)
    mm = cls(b, k=0.6, **kw)
    rng = random.Random(0)
    for _ in range(120):
        mm._mids.append(10_000 + rng.gauss(0, 1.0))
    mm.inventory = 3
    return mm


def test_every_control_but_the_first_changes_exactly_one_thing():
    def changes(flow, a_s, own_width=False):
        return (flow != {}) + (a_s is not AvellanedaStoikov) + own_width

    (_, *baseline), *rest = controls.CONTROLS
    assert changes(*baseline) == 0
    assert [changes(*c) for _, *c in rest] == [1] * len(rest)


def test_removing_informed_traders_leaves_everyone_elses_volume_alone():
    def uninformed(**kw):
        out = []
        for seed in range(1, 9):
            f = Flow(Book(), FairValue(seed), FlowParams(seed=seed, **kw))
            for _ in range(4000):
                f.step()
            assert (f.informed_fills == 0) == (kw != {})
            out.append(f.uninformed_fills)
        return st.mean(out)

    assert uninformed(**NO_INFORMED) == pytest.approx(uninformed(), rel=0.08)


def test_the_k_for_a_half_spread_makes_the_closed_form_quote_it():
    """With no time left the risk term is gone, and what is left is the width."""
    for gamma in GAMMAS:
        for h in HALF_SPREADS:
            mm = AvellanedaStoikov(Book(), gamma=gamma, k=k_for(gamma, h))
            assert mm.optimal_spread(0.0) == pytest.approx(2 * h), (gamma, h)


def test_a_s_picks_the_width_that_earned_most_on_the_paths_it_is_given(monkeypatch):
    best = dict(zip(GAMMAS, (4, 6, 8, 12, 1, 2, 3)))
    seen = []

    def run_all(agents, seeds, flow=None):
        seen.append((tuple(seeds), flow))
        out = []
        for cls, kw in agents:
            assert cls is AvellanedaStoikov
            h = math.log1p(kw["gamma"] / kw["k"]) / kw["gamma"]
            out.append([{"total": -abs(h - best[kw["gamma"]])} for _ in seeds])
        return out

    monkeypatch.setattr(controls, "run_all", run_all)
    assert own_widths((1, 2), {"walk_limit": 5}) == best
    assert seen == [((1, 2), {"walk_limit": 5})]


def test_the_step_clock_changes_only_the_arrival_term():
    """gamma/T times T steps is gamma times 1, so neither the skew nor the risk
    term may move. The arrival term is 2/k for a gamma that small."""
    for gamma in (0.003, 3.0):
        plain, steps = (_ready(cls, gamma=gamma) for cls in (AvellanedaStoikov, StepClockAS))
        steps.quotes(0, 6000)                       # tells it how long a run is
        assert steps.reservation_price(10_000, 0.5) == plain.reservation_price(10_000, 0.5)
        risk = plain.optimal_spread(0.5) - plain.optimal_spread(0.0)
        assert steps.optimal_spread(0.5) - steps.optimal_spread(0.0) == pytest.approx(risk)
        assert steps.optimal_spread(0.0) == pytest.approx(2 / 0.6, rel=1e-3)


def test_post_only_never_takes_and_leaves_a_passive_quote_alone():
    res = simulate(lambda b: PostOnlyAS(b, gamma=3.0, k=0.6), steps=3000)
    assert len(res.fills) > 100 and not any(f.took for f in res.fills)
    quiet = _ready(AvellanedaStoikov, gamma=0.1).quotes(0, 6000)
    assert _ready(PostOnlyAS, gamma=0.1).quotes(0, 6000) == quiet


def test_a_control_is_calibrated_and_compared_under_its_own_change(monkeypatch):
    seen = {}

    def calibrate(seeds, flow):
        seen["calibrate"] = (seeds, flow)
        return {"k": 0.5}

    def compare(k, tune, test, flow, a_s):
        seen["compare"] = (k, tune, test, flow, a_s)
        points = [Point("naive", 4, 8.0, 7.0, 2.0, 1.0, 0.0, 3.0),
                  Point("A-S", 0.1, 9.0, -5.0, 1.0, -6.0, 0.0, 3.0, -4.0, -2.0,
                        pnl_se=0.5)]
        return [], points, [{"gamma": 0.1, "half_spread": 4, "lead": 12.0}]

    monkeypatch.setattr(controls, "calibrate_k", calibrate)
    monkeypatch.setattr(controls, "compare", compare)
    flow = {"walk_limit": 5}
    level = {"gamma": 0.1, "half_spread": 4, "lead": 12.0, "as_pnl": -5.0,
             "as_pnl_se": 0.5, "as_inv_rms": 9.0, "as_spread": 1.0,
             "as_adverse": -6.0, "as_adverse_informed": -4.0,
             "as_adverse_makers": -2.0}
    assert controls.control("x", flow, PostOnlyAS) == {
        "name": "x", "k": 0.5, "levels": [level | {"as_half_spread": None}]}
    assert seen["calibrate"] == (controls.TUNE, flow)
    assert seen["compare"] == (0.5, controls.TUNE, controls.TEST, flow, PostOnlyAS)
    assert not set(controls.TUNE) & set(controls.TEST)

    # with its own width there is no k to fit: the widths picked on TUNE set it
    seen.clear()
    monkeypatch.setattr(controls, "own_widths",
                        lambda seeds, flow: seen.update(own=(seeds, flow)) or {0.1: 6})
    assert controls.control("y", flow, AvellanedaStoikov, own_width=True) == {
        "name": "y", "k": None, "levels": [level | {"as_half_spread": 6}]}
    assert seen == {"own": (controls.TUNE, flow), "compare": (
        {0.1: k_for(0.1, 6)}, controls.TUNE, controls.TEST, flow, AvellanedaStoikov)}
