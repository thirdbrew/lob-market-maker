"""
plot_frontier -- three figures: the calibration, the risk/return frontier, and
where adverse selection comes from.

Palette is the same validated categorical pair used elsewhere: slot 1 blue
#2a78d6, slot 2 orange #eb6834, on the light surface #fcfcfb. Checked with the
data-viz validator -- adjacent CVD deltaE 24.7 (protan), normal-vision 33.6, both
slots above 3:1 contrast. Colour is never the only encoding: both charts carry a
legend AND direct labels.

One measure per axis. No dual axes.
"""

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "reports")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8a8984"
S1 = "#2a78d6"      # blue   -- Avellaneda-Stoikov
S2 = "#eb6834"      # orange -- naive fixed spread
GRID = "#e4e3df"


def _style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=12, fontweight="600", loc="left", pad=12)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.tick_params(colors=INK_2, labelsize=8.5, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  wrote {os.path.relpath(path, HERE)}")


def fig_calibration(cal, rows):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    xs = [d for d, r in rows if r > 0]
    ys = [math.log(r) for _, r in rows if r > 0]

    ax.plot(xs, ys, "o", color=S1, markersize=8, markeredgecolor=SURFACE,
            markeredgewidth=1.5, zorder=3, label="measured")
    fit_x = [min(xs), max(xs)]
    fit_y = [math.log(cal["A"]) - cal["k"] * x for x in fit_x]
    ax.plot(fit_x, fit_y, color=S2, linewidth=2.0, linestyle="--", zorder=2,
            label="fitted exponential")

    _style(ax, "Fill intensity falls with distance, but not at one steady rate",
           "Quote distance from mid (ticks)", "log fill intensity (units/step)")
    decay = cal["local_decay"]
    _note(ax, 0.985, 0.96,
          f"$\\lambda(d) = {cal['A']:.3f}\\,e^{{-{cal['k']:.3f}d}}$\n"
          f"k = {cal['k']:.3f},  $R^2$ = {cal['r2']:.3f}   (k was guessed at 1.5)\n"
          f"Measured decay per tick: {decay[0]:.2f} from {xs[0]} to {xs[1]},\n"
          f"{decay[-1]:.2f} from {xs[-2]} to {xs[-1]}", va="top", ha="right")
    _legend(ax, "lower left")
    _save(fig, "fig1_calibration.png")


# Where each point's label goes, in points from its marker: right/left, up/down.
# Hand-placed, because several points sit almost on top of each other.
FRONTIER_LABELS = {("A-S", 0.003): (16, 7), ("A-S", 0.01): (-14, 7),
                   ("A-S", 0.03): (-13, -12), ("A-S", 0.1): (-15, -3),
                   ("A-S", 0.3): (15, -5), ("A-S", 1.0): (10, -11),
                   ("A-S", 3.0): (12, -3), ("naive", 2): (10, 5),
                   ("naive", 3): (9, 7), ("naive", 4): (9, 7),
                   ("naive", 6): (10, 7), ("naive", 8): (0, 9),
                   ("naive", 12): (-12, 5)}
ADVERSE_LABELS = {("A-S", 0.003): (-22, -4), ("A-S", 0.01): (-19, 4),
                  ("A-S", 0.03): (0, 10), ("A-S", 0.1): (13, 6),
                  ("A-S", 0.3): (0, -16), ("A-S", 1.0): (0, -16),
                  ("A-S", 3.0): (0, 10), ("naive", 2): (0, -16),
                  ("naive", 3): (-10, -9), ("naive", 4): (-9, -10),
                  ("naive", 6): (8, 9), ("naive", 8): (0, 9),
                  ("naive", 12): (-8, 9)}


def _draw(ax, points, x, y, labels, bars=None):
    """Both families on one pair of axes. Naive half-spread=1 is left out: it
    loses several times more than anything else, and stretching the
    axes to reach it squeezes every point that matters into a corner. The note on
    each figure says where it is."""
    for label, colour, name in (("A-S", S1, "Avellaneda-Stoikov"),
                                ("naive", S2, "Naive fixed spread")):
        pts = sorted((p for p in points
                      if p["label"] == label and (label, p["param"]) in labels),
                     key=lambda p: p["param"])
        xs, ys = [p[x] for p in pts], [p[y] for p in pts]
        if bars:
            ax.errorbar(xs, ys, yerr=[2 * p[bars] for p in pts], fmt="none",
                        ecolor=colour, elinewidth=1.2, alpha=0.55, zorder=2)
        ax.plot(xs, ys, "-o", color=colour, linewidth=2.0, markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3, label=name)
        for p in pts:
            ax.annotate(f"{p['param']:g}", (p[x], p[y]),
                        textcoords="offset points", xytext=labels[label, p["param"]],
                        ha="center", fontsize=7.5, color=INK_2, zorder=4)


def _note(ax, x, y, text, va, ha):
    ax.text(x, y, text, transform=ax.transAxes, color=INK_2, fontsize=9, va=va,
            ha=ha, linespacing=1.5, zorder=5,
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=3))


def _legend(ax, loc):
    leg = ax.legend(loc=loc, frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK_2)


def _naive(points, half_spread):
    return next(p for p in points
                if p["label"] == "naive" and p["param"] == half_spread)


def fig_frontier(points, wins, paths):      # wins: on quotes picked elsewhere
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.axhline(0.0, color=MUTED, linewidth=1.2, zorder=1)
    _draw(ax, points, "inv_rms", "pnl", FRONTIER_LABELS, bars="pnl_se")
    _style(ax, "A wide fixed spread beats the calibrated closed form",
           "Inventory risk  (typical position, root mean square)", "P&L over 6,000 steps")
    ax.set_xlim(0, None)
    ax.margins(y=0.14)
    off = _naive(points, 1)
    _note(ax, 0.985, 0.04,
          f"Mean of {paths} price paths, bars are $\\pm$2 standard errors.\n"
          "Labels: $\\gamma$ for A-S, half-spread for naive.\n"
          f"Naive wins at {wins['wins']} of A-S's {wins['levels']} risk levels, and "
          f"{wins['levels'] - wins['checked']} can't be compared.\n"
          f"Naive half-spread 1 is off the chart: risk {off['inv_rms']:.0f}, "
          f"P&L $-${-off['pnl']:,.0f}.", va="bottom", ha="right")
    _legend(ax, "upper right")
    _save(fig, "fig2_frontier.png")


def fig_adverse(points, leads):
    """What the width buys: fewer trades, and less lost on each of them."""
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.axhline(0.0, color=MUTED, linewidth=1.2, zorder=1)
    _draw(ax, points, "fills", "adverse", ADVERSE_LABELS)
    _style(ax, "Quoting wide is what avoids adverse selection",
           "Fills over 6,000 steps", "Adverse selection (P&L units)")
    ax.margins(y=0.16)
    off = _naive(points, 1)
    a_s = [p["fills"] for p in points if p["label"] == "A-S"]
    picked = sorted({r["half_spread"] for r in leads if r["lead"] is not None})
    won = [_naive(points, h)["fills"] for h in picked]
    _note(ax, 0.985, 0.80,
          f"The naive quotes that win ({', '.join(map(str, picked))}) trade {min(won):.0f} to\n"
          f"{max(won):.0f} times a run. The closed form quotes closer to\n"
          f"the touch, so it trades {min(a_s):.0f} to {max(a_s):,.0f} times.\n"
          f"Naive half-spread 1 is off the chart, at {off['fills']:,.0f} fills\n"
          f"and $-${-off['adverse']:,.0f}.", va="top", ha="right")
    _legend(ax, "lower left")
    _save(fig, "fig3_adverse_selection.png")


def main():
    with open(os.path.join(OUT, "frontier.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    print("figures:")
    first, last = map(int, data["seeds"].split("-"))
    fig_calibration(data["calibration"], data["calibration_rows"])
    fig_frontier(data["points"], data["naive_beats_as"], last - first + 1)
    fig_adverse(data["points"], data["leads"])


if __name__ == "__main__":
    main()
