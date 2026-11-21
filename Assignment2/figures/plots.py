"""Data and result charts -> figures/*.png (reads data/db and outputs/exp.csv, outputs/hp.csv).

    python -m figures.plots
"""
from functools import cache

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

import data
from data import DAY, EVENTS, ROOT, TEST_START
from figures import AQUA, BLUE, GRAY, GREEN, GRID, INK, MAGENTA, MUTED, ORANGE, YELLOW, plt, save

COLOR = dict(zip(EVENTS, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]))
ACTS = EVENTS[:5]  # push is unscored in every validation week
FIRST = pd.Timestamp("2026-01-27")  # same as model.FIRST / model.SUMMER (importing model would train it)
SUMMER = (pd.Timestamp("2026-06-09"), pd.Timestamp("2026-09-03"))
DROP, PUSH_GONE = pd.Timestamp("2026-09-18"), pd.Timestamp("2026-10-27")


@cache
def db():
    ev, cohort = data.load()
    end = data.data_end(ev)
    return ev, cohort, end, data.gap_days(ev, end)


@cache
def weeks():
    """Labelled weekly samples, oldest first: (start, labels, scored activities), same as model.py."""
    ev, cohort, end, gaps = db()
    out, start = [], TEST_START - 7 * DAY
    while start >= FIRST:
        if start + 7 * DAY <= end:
            out.append((start, data.labels(ev, data.eligible(ev, cohort, start), start), data.scored(gaps, start)))
        start -= 7 * DAY
    return out[::-1]


def results(name):
    return pd.read_csv(ROOT / f"outputs/{name}.csv")


def eval_starts(n=3, skip=0):
    """Start dates of the validation weeks: exp = newest 3 labelled weeks, hp = the 3 before those."""
    ws = [w[0] for w in weeks()][::-1]
    return ws[skip:skip + n][::-1]


def span(ws):
    return f"{ws[0]:%m/%d}–{ws[-1]:%m/%d}"


def data_volume():
    """Daily rows per activity (log scale): the upstream drops are visible as level shifts."""
    ev, _, end, gaps = db()
    days = pd.date_range("2025-12-01", end.floor("D") - DAY)
    fig, ax = plt.subplots(figsize=(13, 5))
    for a in EVENTS:
        n = ev[a].t.dt.floor("D").value_counts().reindex(days, fill_value=0)
        ax.plot(n.index, n.clip(lower=1).rolling(7, center=True, min_periods=1).median(), color=COLOR[a], lw=2, label=a)
    ax.set_yscale("log")
    for d, txt, dy, ha in [(DROP, " 09/18: non-push volume\n falls to 15–20%", 0.99, "left"), (PUSH_GONE, "10/27: push \nnearly gone ", 0.30, "right")]:
        ax.axvline(d, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(d, dy, txt, transform=ax.get_xaxis_transform(), ha=ha, va="top", fontsize=11, color=INK)
    ax.axvspan(*SUMMER, color=GRID, lw=0)
    ax.text(SUMMER[0] + (SUMMER[1] - SUMMER[0]) / 2, 0.97, "summer: sparse", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=11, color=MUTED)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_ylabel("Rows per day (7-day median, log)")
    ax.set_xlabel(f"Date (UTC), 2025-12-01 to {end:%Y-%m-%d}")
    ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=11)
    return fig


def rates():
    """% of the week's eligible users doing each activity; NaN = activity unscored that week (upstream gap)."""
    return pd.DataFrame([{"start": s, **{a: y[a].mean() * 100 if a in sc else np.nan for a in EVENTS}}
                         for s, y, sc in weeks()]).set_index("start")


def base_rates():
    r = rates()
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.axvspan(*SUMMER, color=GRID, lw=0)
    for a in EVENTS:
        ax.plot(r.index, r[a], color=COLOR[a], lw=2, marker="o", ms=4, label=a)
    top = r[ACTS].max().max()
    for ws, label in [(eval_starts(skip=3), "2nd check"), (eval_starts(), "eval")]:
        a, b = ws[0], ws[-1] + 7 * DAY
        ax.annotate("", (a, top * 1.08), (b, top * 1.08), arrowprops={"arrowstyle": "<->", "color": MUTED, "shrinkA": 0, "shrinkB": 0})
        ax.text(a + (b - a) / 2, top * 1.11, label, ha="center", fontsize=10, color=MUTED)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_ylabel("Users doing it that week (%)")
    ax.set_xlabel("Week start (2026, Sat 16:00 UTC); gray = summer; breaks = week not scored (upstream gap)")
    ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.04), fontsize=11)
    return fig, r


def persistence(lo=SUMMER[1]):
    """P(does it this week | did it last week) vs P(... | did not), pooled over consecutive weeks from lo on."""
    ws = [w for w in weeks() if w[0] >= lo]
    did, nod = {a: [0, 0] for a in EVENTS}, {a: [0, 0] for a in EVENTS}
    for (_, y0, m0), (_, y1, m1) in zip(ws, ws[1:]):
        prev = y0.reindex(y1.index, fill_value=0)
        for a in set(m0) & set(m1):
            p, n = prev[a].to_numpy() == 1, y1[a].to_numpy() == 1
            did[a][0] += (p & n).sum(); did[a][1] += p.sum()
            nod[a][0] += (~p & n).sum(); nod[a][1] += (~p).sum()
    acts = [a for a in EVENTS if did[a][1]]
    pd_ = np.array([did[a][0] / did[a][1] for a in acts]) * 100
    pn = np.array([nod[a][0] / nod[a][1] for a in acts]) * 100
    fig, ax = plt.subplots(figsize=(11, 4.4))
    y = np.arange(len(acts))[::-1]
    ax.hlines(y, pn, pd_, color=GRID, lw=6, zorder=1)
    ax.scatter(pn, y, s=90, color=GRAY, edgecolor="white", linewidth=2, zorder=3, label="did not do it last week")
    ax.scatter(pd_, y, s=90, color=BLUE, edgecolor="white", linewidth=2, zorder=3, label="did it last week")
    for yi, a, b in zip(y, pd_, pn):
        ax.annotate(f"{a:.0f}% vs {b:.1f}%  ({a / b:.0f}×)", (a, yi), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=11, color=INK)
    ax.set_yticks(y, acts)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"Users doing it this week (%), consecutive weeks from {lo:%m/%d} on")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=11)
    return fig


def crosstable():
    """Q2: F1 per activity for the rule baseline, the counts-only MLP and the GNN (eval weeks, mean of 3 seeds)."""
    m = results("exp").groupby("variant")[["score"] + ACTS].mean()
    cols = ["score"] + ACTS
    series = [("baseline last-7-days >= 1", "Rule baseline", GRAY),
              ("no-graph (Q2)", "Counts only (no graph)", ORANGE),
              ("gnn", "GNN (8 tables)", BLUE)]
    fig, ax = plt.subplots(figsize=(14.5, 5))
    x = np.r_[0, np.arange(1, len(cols)) + .4]  # a gap after the overall score
    w = .27
    for (v, label, c), dx in zip(series, (-w, 0, w)):
        bars = ax.bar(x + dx, m.loc[v, cols], w, color=c, label=label, edgecolor="white", linewidth=2)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10.5, color=INK)
    ax.set_xticks(x, ["Score"] + [a.replace("_", " ").replace("pr review comment", "pr review\ncomment") for a in ACTS], fontsize=13)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, .5)
    ax.set_ylabel("F1 (mean of 3 seeds)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=13, handletextpad=0.4)
    return fig


def dot_rows(ax, res, rows, highlight):
    """Mean ± std (bar), each seed (ring) and the mean (dot) per variant, top to bottom in the given order."""
    y = np.arange(len(rows))[::-1]
    for yi, (v, label) in zip(y, rows):
        s = res.score[res.variant == v]
        c = BLUE if v == highlight else GRAY
        if len(s) > 1:
            ax.hlines(yi, s.mean() - s.std(), s.mean() + s.std(), color=c, lw=2)
        ax.scatter(s, [yi] * len(s), s=28, facecolor="none", edgecolor=c, linewidth=1.5, zorder=3)
        ax.scatter(s.mean(), yi, s=90, color=c, edgecolor="white", linewidth=2, zorder=4)
        ax.annotate(f"{s.mean():.3f}", (s.max(), yi), xytext=(10, 0), textcoords="offset points", va="center", fontsize=11)
    ax.set_yticks(y, [label for _, label in rows])
    ax.grid(axis="y", visible=False)


def baseline_line(ax, res, n):
    base = res.score[res.variant.str.startswith("baseline")].iloc[0]
    ax.axvline(base, color=MUTED, ls=(0, (4, 3)), lw=1)
    ax.text(base, -0.6, f" rule baseline {base:.3f}", fontsize=10, color=MUTED, va="center")
    ax.set_ylim(-0.9, n - 0.4)


def ablation():
    res = results("exp")
    rows = [("gnn", "GNN (final)"),
            ("no-graph (Q2)", "− graph: MLP on counts (Q2)"),
            ("no-temporal (Q3)", "− temporal encoding (Q3)"),
            ("gnn + routes", "+ RelGNN-style routes"),
            ("gnn + staleness", "+ staleness features"),
            ("gnn + week offsets", "+ per-week logit offsets"),
            ("gnn + recent fine-tune", "+ fine-tune from 09/03"),
            ("gnn + fine-tune from 9/18", "+ fine-tune from 09/18"),
            ("gnn + week offsets + fine-tune", "+ offsets + fine-tune"),
            ("gnn, no summer weeks", "train without summer weeks"),
            ("gnn, recent weeks", "train on post-summer weeks only")] + [
            (f"gnn, window={d}", f"graph: only events of the last {d} days") for d in (180, 90, 30)]
    fig, ax = plt.subplots(figsize=(11, 7.6))
    dot_rows(ax, res, rows, "gnn")
    baseline_line(ax, res, len(rows))
    ax.set_xlabel(f"Score on the eval weeks {span(eval_starts())} (3 seeds: rings, mean ± std)")
    return fig


def q3_delta():
    """Q3: every temporal variant as its change from the final GNN, on the eval weeks and on the 2nd-check weeks."""
    sets = [("exp", f"Eval {span(eval_starts())}", BLUE, .2), ("hp", f"2nd check {span(eval_starts(skip=3))}", ORANGE, -.2)]
    rows = [("no-temporal (Q3)", None, "− temporal encoding"),
            ("gnn, recent weeks", None, "train on post-summer weeks only"),
            ("gnn, no summer weeks", None, "train without summer weeks"),
            ("gnn + staleness", None, "+ staleness features"),
            ("gnn + week offsets", None, "+ per-week logit offsets"),
            ("gnn + recent fine-tune", "gnn + recent fine-tune", "+ fine-tune from 09/03"),
            ("gnn + fine-tune from 9/18", "gnn + fine-tune from 9/18", "+ fine-tune from 09/18"),
            ("gnn + week offsets + fine-tune", "gnn + week offsets + fine-tune", "+ offsets + fine-tune"),
            ("gnn, seed ensemble", "gnn, seed ensemble", "3-seed ensemble (1 run)")] + [
            (f"gnn, window={d}", f"window={d}", f"graph: only the last {d} days") for d in (180, 90, 30)]
    lo, hi = -.0135, .0105
    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(rows))[::-1]
    pm = lambda v: f"{v:+.3f}".replace("-", "−")
    for name, label, c, dy in sets:
        res = results(name)
        ref = res.score[res.variant == "gnn"].mean()
        for yi, row in zip(y, rows):
            v = row[0] if name == "exp" else row[1]
            if v is None:
                continue
            s = res.score[res.variant == v] - ref
            m, yy = s.mean(), yi + dy
            if m < lo:  # far off the scale: an arrow at the edge, labelled with the value
                ax.annotate("", (lo, yy), (lo + .0016, yy), arrowprops=dict(arrowstyle="-|>", color=c, lw=2), annotation_clip=False)
                ax.text(lo + .0019, yy, pm(m), va="center", fontsize=11.5, color=INK, weight="bold")
                continue
            if len(s) > 1:
                ax.hlines(yy, m - s.std(), m + s.std(), color=c, lw=2)
            ax.scatter(m, yy, s=70, color=c, edgecolor="white", linewidth=1.5, zorder=3)
            ax.text(m + (s.std() if len(s) > 1 else 0) + .0004, yy, pm(m), va="center", fontsize=10.5, color=INK)
        ax.scatter([], [], s=70, color=c, label=label)
    ax.axvline(0, color=MUTED, lw=1.2)
    for yb in (y[0] - .5, y[2] - .5, y[8] - .5):
        ax.axhline(yb, color=GRID, lw=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-.6, len(rows) - .4)
    ticks = np.arange(-.01, .0101, .005)
    ax.set_xticks(ticks, ["final GNN" if abs(t) < 1e-9 else pm(t) for t in ticks])
    ax.set_yticks(y, [r[2] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in score vs the final GNN (mean ± std over 3 seeds)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=13)
    return fig


def hp_grid():
    res = results("hp")
    rows = [("gnn", "default: hidden 64, 3 layers, lr 1e-3, 15 epochs")] + [
        (v, v.replace("=", " = ")) for v in ["hidden=32", "layers=2", "layers=4", "lr=0.0003", "lr=0.003",
                                             "epochs=8", "epochs=30", "pos_weight=0.5"]] + [
        (f"window={d}", f"graph: last {d} days only") for d in (180, 90, 30)]
    fig, ax = plt.subplots(figsize=(11, 6.4))
    dot_rows(ax, res, rows, "gnn")
    baseline_line(ax, res, len(rows))
    ax.set_xlabel(f"Score on the 2nd-check weeks {span(eval_starts(skip=3))}, one change at a time (hidden 128: out of GPU memory)")
    return fig


def thresholds():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ft = "gnn + recent fine-tune"
    rows = [(f"{ft}, thresholds from 2 weeks", "2 newest weeks"), (f"{ft}, thresholds from 4 weeks", "4 newest weeks"),
            (ft, "8 newest weeks")]
    for ax, name, title in zip(axes, ["exp", "hp"], [f"Eval weeks {span(eval_starts())}",
                                                     f"2nd check {span(eval_starts(skip=3))}"]):
        dot_rows(ax, results(name), rows, ft)
        ax.set_title(title, fontsize=12, loc="left", color=INK)
        ax.margins(x=0.25)
    axes[1].set_yticklabels([])
    fig.supxlabel("Score with per-activity thresholds tuned on the N newest scored weeks (GNN + fine-tune, own scale per panel)",
                  fontsize=11, y=-0.06)
    return fig


if __name__ == "__main__":
    save(data_volume(), "data_volume")
    fig, r = base_rates()
    save(fig, "base_rates")
    print(r.assign(n=[len(y) for _, y, _ in weeks()]).round(1).tail(12).to_string())
    save(persistence(), "persistence")
    save(crosstable(), "q2_crosstable")
    save(ablation(), "ablation")
    save(q3_delta(), "q3_delta")
    save(hp_grid(), "hp_grid")
    save(thresholds(), "thresholds")
