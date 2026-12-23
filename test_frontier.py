"""
test_frontier -- the calibration arithmetic and the dominance rule.

The project's headline conclusion is "naive dominates A-S at 7/7 of its risk
levels", and that sentence is only worth anything if `dominates` means what it
says and `fit_exponential` recovers a k it did not invent. Both are tested here
against hand-made inputs with known answers, because a calibration checked only
against its own simulator output is not checked.
"""

import json
import math
import statistics as st

import pytest

import frontier
from agent import AvellanedaStoikov, NaiveMM
from evaluate import decompose, simulate
from frontier import (Point, compare, dominates, fit_exponential,
                      held_out_leads, local_decay, point, rms, run_all, run_one,
                      wins)


# ----------------------------------------------------------------- calibration

def test_fit_recovers_a_known_decay_rate():
    """Generate lambda(d) = 3.5 * exp(-0.8*d) exactly; the fit must return it."""
    rows = [(d, 3.5 * math.exp(-0.8 * d)) for d in (1, 2, 3, 4, 6, 8)]
    out = fit_exponential(rows)
    assert out["k"] == pytest.approx(0.8, abs=1e-9)
    assert out["A"] == pytest.approx(3.5, rel=1e-9)
    assert out["r2"] == pytest.approx(1.0, abs=1e-9)


def test_fit_reports_a_poor_r2_when_the_shape_is_wrong():
    """R^2 is reported so a broken assumption is visible, not so it can be
    ignored. Feed it something that is not exponential."""
    rows = [(d, 1.0 / d) for d in (1, 2, 3, 4, 6, 8)]     # power law, not exp
    out = fit_exponential(rows)
    assert out["r2"] < 0.97, (
        f"a power law should not fit an exponential this well (R^2={out['r2']:.3f})")


def test_fit_ignores_zero_intensity_rows():
    """A distance that never filled contributes no information and must not
    become log(0)."""
    rows = [(1, 0.5), (2, 0.2), (3, 0.08), (9, 0.0)]
    out = fit_exponential(rows)
    assert out["usable"] == 3
    assert math.isfinite(out["k"])


def test_fit_falls_back_when_there_is_too_little_data():
    out = fit_exponential([(1, 0.5), (2, 0.0), (3, 0.0)])
    assert out["k"] == 1.5, "should fall back rather than fit two points"
    assert out["usable"] < 3


def test_calibrated_k_differs_from_the_guess_it_replaced():
    """Pins the finding: k was guessed at 1.5 and measured at ~0.61, so the
    guess put the A-S spread at less than half its calibrated width."""
    rows = [(1, 0.6955), (2, 0.2213), (3, 0.0895),
            (4, 0.0412), (6, 0.0165), (8, 0.0086)]
    out = fit_exponential(rows)
    assert out["k"] == pytest.approx(0.609, abs=0.01)
    assert out["r2"] > 0.90, "an exponential should fit this flow roughly"
    assert abs(out["k"] - 1.5) > 0.5, "the guess was materially wrong"


def test_local_decay_is_constant_only_for_an_exponential():
    """R^2 alone cannot tell. 1/d is not an exponential, and on these distances
    it still scores 0.91."""
    distances = (1, 2, 3, 4, 6, 8)
    exact = local_decay([(d, 3.5 * math.exp(-0.8 * d)) for d in distances])
    assert exact == pytest.approx([0.8] * 5)

    power = [(d, 1.0 / d) for d in distances]
    assert fit_exponential(power)["r2"] == pytest.approx(0.91, abs=0.005)
    assert local_decay(power)[0] > 4 * local_decay(power)[-1]


# ------------------------------------------------------------------- dominance

def _pt(label, param, inv_rms, pnl):
    return Point(label, param, inv_rms, pnl, 0.0, 0.0, 0.0, 0.0)


def test_dominance_requires_no_more_risk():
    """A higher P&L at HIGHER inventory risk is not dominance."""
    a = [_pt("a", 1, 50.0, 1000.0)]          # better P&L, but far riskier
    b = [_pt("b", 1, 10.0, 500.0)]
    assert dominates(a, b) == {"checked": 0, "wins": 0}, (
        "a point at more risk must not be counted as beating one at less")


def test_dominance_counts_a_genuine_win():
    a = [_pt("a", 1, 8.0, 900.0)]            # less risk AND more P&L
    b = [_pt("b", 1, 10.0, 500.0)]
    assert dominates(a, b) == {"checked": 1, "wins": 1}


def test_dominance_counts_a_genuine_loss():
    a = [_pt("a", 1, 8.0, 100.0)]            # less risk, but worse P&L
    b = [_pt("b", 1, 10.0, 500.0)]
    assert dominates(a, b) == {"checked": 1, "wins": 0}


def test_dominance_uses_the_best_available_candidate():
    a = [_pt("a", 1, 9.0, 100.0), _pt("a", 2, 5.0, 900.0)]
    b = [_pt("b", 1, 10.0, 500.0)]
    assert dominates(a, b)["wins"] == 1, "should take a's best point at <= risk"


def test_dominance_is_not_symmetric_by_construction():
    """Guard the guard: if the rule returned the same answer both ways it would
    be measuring nothing."""
    a = [_pt("a", 1, 5.0, 900.0)]
    b = [_pt("b", 1, 10.0, 100.0)]
    assert dominates(a, b)["wins"] == 1
    assert dominates(b, a)["wins"] == 0


# ------------------------------------------------------------------------ runs

def test_runs_come_back_grouped_by_agent_in_seed_order():
    agents = [(NaiveMM, {"half_spread": 2}), (NaiveMM, {"half_spread": 6})]
    for (cls, kw), runs in zip(agents, run_all(agents, seeds=(11, 12), steps=300)):
        want = [decompose(simulate(lambda b: cls(b, **kw), seed=s, steps=300))
                for s in (11, 12)]
        assert [r["total"] for r in runs] == [w["total"] for w in want]


def test_the_flow_can_be_changed_for_every_run():
    agents = [(NaiveMM, {"half_spread": 2})]
    ((run,),) = run_all(agents, seeds=(11,), steps=1500, flow={"informed_frac": 0.0})
    assert run["fills"] > 0 and run["informed_share"] == 0.0


def test_inventory_risk_is_the_size_of_the_position_not_its_wobble():
    """REGRESSION. The standard deviation around a path's own mean says that a
    maker sitting on 30 units all day carries no risk. The naive maker does sit
    on its positions, and A-S does not, so that measure flattered naive."""
    assert rms([30, 30, 30]) == pytest.approx(30.0)
    assert rms([-3, 4]) == pytest.approx(math.sqrt(12.5))
    path = simulate(lambda b: NaiveMM(b, half_spread=2), seed=11, steps=600).inventory_path
    run = run_one((NaiveMM, {"half_spread": 2}, 11, 600, {}))
    assert run["inv_rms"] == rms(path) and run["inv_sd"] == st.pstdev(path)
    assert run["inv_rms"] > run["inv_sd"]


def _run(total, volume=1, **kw):
    return {"total": total, "volume": volume, "inv_rms": 1.0, "inv_sd": 1.0, "spread": 0.0,
            "adverse": 0.0, "adverse_informed": 0.0, "adverse_makers": 0.0,
            "inventory": 0.0, "fills": 1, "informed_share": 0.0} | kw


def test_a_point_averages_paths_and_weights_the_informed_share_by_units():
    p = point("naive", 4, [
        _run(10, volume=1, inv_rms=2.0, inv_sd=0.5, spread=5.0, adverse=-7.0, inventory=12.0,
             fills=3, adverse_informed=-1.0, adverse_makers=-4.0, informed_share=1.0),
        _run(20, volume=3, inv_rms=4.0, spread=7.0, adverse=-9.0, inventory=22.0,
             fills=5, adverse_informed=-3.0, adverse_makers=-6.0)])
    assert (p.label, p.param, p.inv_rms, p.inv_sd, p.pnl) == ("naive", 4, 3.0, 0.75, 15)
    assert (p.spread, p.adverse, p.inventory, p.fills) == (6.0, -8.0, 17.0, 4)
    assert (p.adverse_informed, p.adverse_makers) == (-2.0, -5.0)
    assert p.informed == pytest.approx(0.25)
    assert p.pnl_se == pytest.approx(5.0) and p.pnls == [10, 20]


# -------------------------------------------------------------- held-out leads

def _paths(label, param, inv_rms, pnls):
    return Point(label, param, inv_rms, sum(pnls) / len(pnls), 0.0, 0.0, 0.0, 0.0,
                 pnls=list(pnls))


def test_the_quote_is_picked_on_one_set_of_paths_and_scored_on_another():
    """The best of several quotes always looks good on the paths that chose it."""
    tune = [_paths("A-S", 0.1, 10.0, [0, 0]),
            _paths("naive", 4, 9.0, [5, 7]),          # best on these paths
            _paths("naive", 8, 5.0, [1, 3])]
    test = [_paths("A-S", 0.1, 10.0, [1, 2, 3]),
            _paths("naive", 4, 9.0, [5, 7, 9]),
            _paths("naive", 8, 5.0, [90, 90, 90])]    # best here, but too late

    (row,) = held_out_leads(tune, test)
    assert row["gamma"] == 0.1 and row["half_spread"] == 4
    assert row["lead"] == pytest.approx(5.0)
    assert row["se"] == pytest.approx(1 / math.sqrt(3)), "paired: 4, 5 and 6"
    assert row["paths_ahead"] == 3


def test_risk_is_matched_on_the_paths_that_do_the_picking():
    tune = [_paths("A-S", 0.1, 10.0, [0, 0]),
            _paths("naive", 2, 10.5, [100, 100]),     # more P&L, but more risk
            _paths("naive", 8, 10.0, [1, 1])]
    test = [_paths("A-S", 0.1, 10.0, [0, 0]),
            _paths("naive", 2, 1.0, [100, 100]),      # riskless here, too late
            _paths("naive", 8, 99.0, [1, 1])]
    assert held_out_leads(tune, test)[0]["half_spread"] == 8


def test_no_quote_at_that_little_risk_is_reported_as_no_comparison():
    tune = [_paths("A-S", 3.0, 4.0, [0, 0]), _paths("naive", 8, 5.0, [9, 9])]
    row = held_out_leads(tune, tune)[0]
    assert row["half_spread"] is None and row["lead"] is None


def test_risk_can_be_matched_on_the_old_measure_too():
    """The README once counted wins by the standard deviation, so both counts are
    reported. Here the quote carries less risk by that measure and more by rms."""
    pts = [_paths("A-S", 0.1, 10.0, [0, 0]), _paths("naive", 4, 20.0, [5, 5])]
    pts[0].inv_sd, pts[1].inv_sd = 9.0, 8.0
    assert held_out_leads(pts, pts)[0]["lead"] is None
    assert held_out_leads(pts, pts, "inv_sd")[0]["lead"] == 5.0


def test_a_tie_is_not_a_win():
    pts = [_paths("A-S", 0.1, 10.0, [0, 0, 0]), _paths("naive", 8, 5.0, [0, 1, -1])]
    leads = held_out_leads(pts, pts)
    assert leads[0]["paths_ahead"] == 1
    assert wins(leads) == {"levels": 1, "checked": 1, "wins": 0}


def test_a_level_that_cannot_be_compared_is_counted_and_not_hidden():
    leads = [{"lead": 2.0}, {"lead": -1.0}, {"lead": None}]
    assert wins(leads) == {"levels": 3, "checked": 2, "wins": 1}


def _fake_market(calls):
    """Stands in for `run_all`. Half-spread 4 is best on seeds below 1000 and 8
    on the rest. By the old measure of risk 4 is more than A-S carries, which
    leaves 6 as the pick, and 6 then loses. So the two counts differ, and picking
    on the wrong seeds changes both of them."""
    def run_all(agents, seeds, steps=None, flow=None):
        calls.append((agents, tuple(seeds), flow))
        naive = {4: 9, 6: 7, 8: 5} if max(seeds) < 1000 else {4: 7, 6: 5, 8: 9}
        return [[_run(6.0 if "gamma" in kw else naive.get(kw["half_spread"], 0.0),
                      inv_sd=2.0 if kw.get("half_spread") == 4 else 1.0)
                 for _ in seeds] for _, kw in agents]
    return run_all


def test_compare_picks_on_the_first_seeds_and_scores_on_the_second(monkeypatch):
    class Variant(AvellanedaStoikov):
        pass

    calls = []
    monkeypatch.setattr(frontier, "run_all", _fake_market(calls))
    picked, points, leads = compare(0.6, (1, 2), (1001, 1002), {"walk_limit": 5},
                                    Variant)

    assert [seeds for _, seeds, _ in calls] == [(1, 2), (1001, 1002)]
    assert all(flow == {"walk_limit": 5} for _, _, flow in calls)
    for agents, _, _ in calls:
        assert [kw for cls, kw in agents if cls is Variant] == [
            {"gamma": g, "k": 0.6} for g in frontier.GAMMAS]
        assert [kw["half_spread"] for cls, kw in agents if cls is NaiveMM] == list(
            frontier.HALF_SPREADS)
    assert {r["half_spread"] for r in leads} == {4}, "picked on seeds 1 and 2"
    assert {r["lead"] for r in leads} == {1.0}, "scored on seeds 1001 and 1002"
    assert held_out_leads(picked, points) == leads


def test_every_gamma_can_be_given_its_own_k(monkeypatch):
    calls = []
    monkeypatch.setattr(frontier, "run_all", _fake_market(calls))
    ks = {g: 1 / (i + 1) for i, g in enumerate(frontier.GAMMAS)}
    frontier.sweep(ks, (1, 2))
    ((agents, _, _),) = calls
    assert {kw["gamma"]: kw["k"] for _, kw in agents if "gamma" in kw} == ks


def test_compare_refuses_to_score_on_a_path_that_did_the_picking():
    with pytest.raises(ValueError):
        compare(0.6, (1, 2, 3), (3, 4))


def test_calibration_uses_the_flow_and_seeds_it_is_given(monkeypatch):
    calls = []
    monkeypatch.setattr(frontier, "run_all", _fake_market(calls))
    frontier.calibrate_k(distances=(1, 2, 3), seeds=(5, 6), flow={"informed_frac": 0.0})
    assert [(seeds, flow) for _, seeds, flow in calls] == [((5, 6), {"informed_frac": 0.0})]


def test_the_report_counts_wins_on_the_held_out_paths(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(frontier, "run_all", _fake_market(calls))
    monkeypatch.setattr(frontier, "OUT", str(tmp_path))
    frontier.main()
    out = json.loads((tmp_path / "frontier.json").read_text())
    assert [seeds for _, seeds, _ in calls] == [
        frontier.TUNE_SEEDS, frontier.TUNE_SEEDS, frontier.SEEDS]
    assert {r["half_spread"] for r in out["leads"]} == {4}
    assert out["naive_beats_as"] == {"levels": 7, "checked": 7, "wins": 7}
    assert out["naive_beats_as_by_sd"] == {"levels": 7, "checked": 7, "wins": 0}
    assert out["as_beats_naive"] == {"checked": 7, "wins": 5}
    assert len(out["points"]) == 14 and "pnls" not in out["points"][0]
