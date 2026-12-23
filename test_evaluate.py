"""
test_evaluate -- the decomposition must be an identity, not an estimate.

If spread + adverse + inventory only approximately equals the total, the split is
a story rather than an accounting, and any conclusion drawn from the shares is
unfalsifiable. So the first two tests are exactness tests, and they are the ones
that matter.

The sign tests come second: an identity that reconstructs the total while
attributing everything to the wrong term is still wrong. Adverse selection must
respond to how much informed flow exists, and spread capture must respond to how
wide the maker quotes.
"""

import statistics as st

import pytest

from agent import MM_OWNER, AvellanedaStoikov, NaiveMM
from book import Side
from evaluate import (Fill, RunResult, Tape, decompose, horizon_sweep,
                      realised_pnl, report, simulate)
from flow import INFORMED_OWNER, MAKER_OWNER, TAKER_OWNER, FlowParams

STEPS = 3000


def _naive(hs=2):
    return lambda b: NaiveMM(b, half_spread=hs)


# --------------------------------------------------------------- price paths

def test_each_seed_gets_its_own_price_path():
    """REGRESSION. `FairValue` used to fall back to one fixed generator, and
    nobody passed another. Every seed in the project ran on the same price path,
    so averaging over seeds averaged over order flow and never over markets.
    The runs still differed from each other, so nothing looked wrong.
    """
    seeds = (11, 12, 13, 14)
    paths = {tuple(simulate(_naive(), seed=s, steps=200).v_path) for s in seeds}
    assert len(paths) == len(seeds), (
        f"{len(seeds)} seeds gave {len(paths)} distinct price path(s)")


def test_the_same_seed_gives_every_agent_the_same_price_path():
    """The comparison is paired: on one seed, both agents face one market. That
    fails if the price draws from a generator the agent's trading can disturb."""
    naive = simulate(_naive(2), seed=11, steps=600)
    a_s = simulate(lambda b: AvellanedaStoikov(b, gamma=3.0), seed=11, steps=600)
    assert naive.v_path == a_s.v_path


def test_the_fair_value_can_be_made_calmer():
    """Moves are rounded to whole ticks, which is where 1.04 and 0.57 come from."""
    def step_size(**kw):
        v = simulate(_naive(), steps=STEPS, flow_params=FlowParams(seed=11, **kw)).v_path
        return st.pstdev(b - a for a, b in zip(v, v[1:]))

    assert step_size() == pytest.approx(1.04, abs=0.05)
    assert step_size(value_sigma=0.5) == pytest.approx(0.57, abs=0.05)


# ------------------------------------------------------ what a fill remembers

def test_a_quote_h_ticks_out_earns_about_h_a_unit():
    """REGRESSION. Spread capture is measured from the mid at fill time, and the
    mid was being read a full step AFTER the fill, once the trade had moved it.
    A maker quoting 4 ticks out was shown earning 1.9 a unit on this seed, and
    the missing part was netted out of its adverse selection."""
    for h in (2, 4):
        got = decompose(simulate(_naive(h)))["spread_per_unit"]
        assert got == pytest.approx(h, rel=0.2), f"half-spread {h} earned {got:.2f}"


def test_a_fill_is_stamped_with_the_step_it_happened_in():
    """A maker that quotes only on every tenth step can only trade on those. A-S
    at gamma=3 crosses the book, so both kinds of fill are in here."""
    class Sometimes(AvellanedaStoikov):
        def quotes(self, t, horizon):
            return super().quotes(t, horizon) if t % 10 == 0 else None

    res = simulate(lambda b: Sometimes(b, gamma=3.0, k=0.6), steps=STEPS)
    assert {f.took for f in res.fills} == {True, False}
    assert {f.t % 10 for f in res.fills} == {0}
    assert len({f.t for f in res.fills}) > 50, "all stamped alike is not a stamp"


def test_a_fill_knows_the_mid_before_the_order_and_who_sent_it():
    b = Tape()
    b.limit(Side.BID, 99, 5, owner=MAKER_OWNER)
    b.limit(Side.ASK, 103, 5, owner=MAKER_OWNER)
    b.limit(Side.BID, 97, 10, owner=MM_OWNER)
    b.market(Side.ASK, 8, owner=INFORMED_OWNER)   # eats 5 at 99, then 3 of ours
    b.market(Side.ASK, 2, owner=TAKER_OWNER)      # now ours is the best bid
    b.limit(Side.ASK, 97, 1, owner=MAKER_OWNER)   # a maker's quote crosses ours

    assert b.fills == [
        Fill(0, 3, 97, mid=101.0, other=INFORMED_OWNER, took=False),
        Fill(0, 2, 97, mid=100.0, other=TAKER_OWNER, took=False),
        Fill(0, 1, 97, mid=100.0, other=MAKER_OWNER, took=False)]


def test_our_own_crossing_quote_is_on_the_tape_at_the_prices_it_took():
    b = Tape()
    b.limit(Side.BID, 95, 5, owner=MAKER_OWNER)
    b.limit(Side.ASK, 101, 2, owner=MAKER_OWNER)
    b.limit(Side.ASK, 102, 5, owner=MAKER_OWNER)
    b.t = 7
    b.limit(Side.BID, 102, 5, owner=MM_OWNER)     # takes 2 at 101, then 3 at 102

    assert b.fills == [
        Fill(7, 2, 101, mid=98.0, other=MAKER_OWNER, took=True),
        Fill(7, 3, 102, mid=98.0, other=MAKER_OWNER, took=True)]


def test_an_empty_side_falls_back_to_the_last_known_mid():
    b = Tape()
    b.limit(Side.BID, 99, 5, owner=MAKER_OWNER)
    b.limit(Side.ASK, 101, 5, owner=MAKER_OWNER)
    b.limit(Side.BID, 97, 5, owner=MM_OWNER)
    b.market(Side.BID, 5, owner=TAKER_OWNER)      # nobody is offering any more
    b.market(Side.ASK, 6, owner=TAKER_OWNER)      # 5 at 99, then 1 of ours
    assert b.fills == [Fill(0, 1, 97, mid=100.0, other=TAKER_OWNER, took=False)]


def test_adverse_selection_is_split_by_who_hit_the_quote():
    """The value dips at step 40 only, so this pins the horizon as well."""
    res = RunResult(mm=None, v_path=[100] * 40 + [90] + [100] * 9, fills=[
        Fill(0, 3, 99, mid=100.0, other=INFORMED_OWNER, took=False),
        Fill(0, 2, 99, mid=100.0, other=MAKER_OWNER, took=False),
        Fill(0, 4, 99, mid=100.0, other=TAKER_OWNER, took=False),
        Fill(0, 1, 101, mid=100.0, other=MAKER_OWNER, took=True)])
    d = decompose(res, horizon=40)
    assert d["adverse"] == -100.0
    assert d["adverse_informed"] == -30.0
    assert d["adverse_makers"] == -20.0, "a trade we made ourselves is not theirs"
    assert d["informed_share"] == pytest.approx(0.3)


# ------------------------------------------------------------------ exactness

def test_the_three_terms_sum_to_the_total():
    res = simulate(_naive(), steps=STEPS)
    d = decompose(res)
    assert d["spread"] + d["adverse"] + d["inventory"] == pytest.approx(
        d["total"], rel=1e-9, abs=1e-6), "the decomposition must be an identity"


def test_the_total_equals_the_realised_pnl():
    """The decomposition must reconstruct the P&L that actually happened --
    cash plus final inventory marked at the final fair value.

    The two sides come from different books: the terms from the exchange's
    record, the P&L from the agent's own ledger. A-S at gamma=3 is here because
    it crosses the book, which is the path the ledger once missed."""
    for make in (_naive(), lambda b: AvellanedaStoikov(b, gamma=3.0, k=0.63)):
        res = simulate(make, steps=STEPS)
        assert decompose(res)["total"] == pytest.approx(realised_pnl(res), abs=1e-6)


def test_the_total_is_invariant_to_the_horizon():
    """The horizon is a measurement choice. It moves the boundary between
    adverse selection and inventory; it must not move the total."""
    res = simulate(_naive(), steps=STEPS)
    totals = [d["total"] for d in horizon_sweep(res)]
    assert max(totals) - min(totals) < 1e-6, f"total moved with horizon: {totals}"


def test_the_horizon_does_move_the_split():
    """Guard the guard: if the horizon changed nothing, the sweep would be
    reporting a constant and the sensitivity claim would be empty."""
    res = simulate(_naive(), steps=STEPS)
    sweep = horizon_sweep(res, horizons=(10, 160))
    assert abs(sweep[0]["adverse"] - sweep[1]["adverse"]) > 1.0, (
        "adverse selection should depend on the window it is measured over")


def test_an_agent_that_never_quotes_decomposes_to_zero():
    """An agent that posts NOTHING, not one that posts far away.

    The first version of this used half_spread=100_000 and still took a fill: a
    market order carries no price limit, so it sweeps to whatever depth it needs.
    Quoting far away is not the same as not quoting, which is worth knowing
    before designing a "stay out of the way" agent.
    """
    class Silent(NaiveMM):
        def quotes(self, t, horizon):
            return None

    res = simulate(lambda b: Silent(b), steps=500)
    d = decompose(res)
    assert d["fills"] == 0
    assert d["total"] == d["spread"] == d["adverse"] == d["inventory"] == 0.0


# ---------------------------------------------------------------- attribution

def test_adverse_selection_tracks_informed_flow():
    """The term must respond to the thing it claims to measure."""
    def adverse(frac, seed):
        res = simulate(_naive(), seed=seed, steps=STEPS,
                       flow_params=FlowParams(seed=seed, informed_frac=frac))
        d = decompose(res)
        return d["adverse_per_unit"]

    quiet = st.mean([adverse(0.0, s) for s in (11, 12, 13)])
    noisy = st.mean([adverse(0.6, s) for s in (11, 12, 13)])
    assert noisy < quiet, (
        f"more informed flow must cost the maker more: {quiet:.3f} at frac=0 vs "
        f"{noisy:.3f} at frac=0.6 (both per unit, negative is a cost)")


def test_quoting_wider_earns_more_spread_per_unit():
    """Spread capture is what you are paid for liquidity, so it must scale with
    how far from the mid you are willing to quote."""
    tight = decompose(simulate(_naive(2), steps=STEPS))["spread_per_unit"]
    wide = decompose(simulate(_naive(6), steps=STEPS))["spread_per_unit"]
    assert wide > tight, (
        f"a wider quote must earn more per unit: {tight:.3f} at hs=2 vs "
        f"{wide:.3f} at hs=6")
    assert tight > 0, "a passive maker quoting around the mid should capture spread"


def test_adverse_selection_is_a_cost():
    """It is a cost of doing business, not an occasional accident. With informed
    flow present it must be negative."""
    res = simulate(_naive(), steps=STEPS,
                   flow_params=FlowParams(seed=11, informed_frac=0.35))
    assert decompose(res)["adverse"] < 0


def test_profit_can_be_inventory_rather_than_spread():
    """The finding this module exists to surface.

    A naive maker can post a positive total while its spread capture is dwarfed
    by an inventory swing -- it did not get paid for liquidity, it got lucky on a
    drifting position. A bare P&L curve calls that a profitable market maker.
    """
    res = simulate(_naive(2), steps=6000)
    d = decompose(res)
    assert d["fills"] > 100
    assert abs(d["inventory"]) > abs(d["spread"]), (
        "expected the inventory term to dominate spread capture for a naive "
        "maker; if this flips, re-read the run before trusting the total")


def test_decomposition_holds_for_the_avellaneda_stoikov_agent():
    res = simulate(lambda b: AvellanedaStoikov(b, gamma=0.5), steps=STEPS)
    d = decompose(res)
    assert d["spread"] + d["adverse"] + d["inventory"] == pytest.approx(
        d["total"], abs=1e-6)
    assert d["total"] == pytest.approx(realised_pnl(res), abs=1e-6)


def test_adverse_selection_is_measured_against_the_LATENT_value():
    """Closes a mutation gap: swapping fair value for the observed mid in the
    adverse term survived every other test, because the identity telescopes
    regardless and the mid normally tracks value closely.

    The distinction is semantic and it matters. Against the MID you measure "did
    the market move against me", which includes your own impact. Against the
    LATENT VALUE you measure "was my counterparty informed", which is what
    adverse selection means.

    So construct a case where they disagree: value falls, the mid never moves.
    """
    res = RunResult(
        mm=None,
        v_path=[1000] * 50 + [900] * 51,        # latent value drops at t=50
        fills=[Fill(0, 10, 999, mid=1000.0,     # bought 10 at 999 at t=0
                    other=TAKER_OWNER, took=False)])

    d = decompose(res, horizon=60)              # v[60] = 900, mid = 1000

    assert d["adverse"] == pytest.approx(10 * (900 - 1000)), (
        "adverse selection must use the LATENT value at the horizon; measured "
        f"{d['adverse']:.1f}, expected -1000. A mid-based term gives 0 here.")
    assert d["spread"] == pytest.approx(10 * (1000 - 999))
    assert d["spread"] + d["adverse"] + d["inventory"] == pytest.approx(d["total"])
