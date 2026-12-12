"""Q2 model design: the framework figure and the fitted rules of the final model. Writes outputs/report/q2_*.

Final model (experiments.group_policy, Kaggle public 0.4450):
  stage 1  intrinsic   grade = lookup[floor(alcohol)]: 9 -> 5, 10 -> 6, 11 -> 7, 12 -> 8, 13+ -> 6
  stage 2  post-hoc    inside each alcohol group, rank wines by the mean within-group percentile of two tree models
                       (LightGBM regressor, CatBoost classifier -> expected grade); a learned fraction of the
                       lowest-ranked wines in a group is demoted one grade (TreeSHAP explains the ranking, see Q4)

Run from Assignment3/:  python -m questions.q2_design
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from core.dataset import ROOT, TARGET, load
from experiments.group_policy import fit, groups, lookup, within_rank
from experiments.zoo import OUT

REPORT = ROOT / "outputs" / "report"
NAMES = ["lgbm_ai_bag", "cat_clf_ar"]


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec="black", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def arrow(ax, a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", lw=1))


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    train, _ = load()
    y, g = train[TARGET].to_numpy(), groups(train)
    oof = [np.mean([np.load(OUT / f"{n}_s{s}.npz")["oof"] for s in (0, 1, 2)], 0) for n in NAMES]
    rules = fit(within_rank(oof, g), y, g)

    table = pd.DataFrame({"wines": pd.Series(g).value_counts().sort_index(),
                          "mean quality": pd.Series(y).groupby(g).mean().round(2),
                          "stage-1 grade": pd.Series(lookup(np.arange(9, 14)), index=range(9, 14)),
                          "stage-2 rule": pd.Series({G: f"{'demote' if m < 0 else 'promote'} {'lowest' if m < 0 else 'highest'} "
                                                        f"{f:.1%}" for G, (m, f) in rules.items()})}).fillna("none")
    table.index = [f"{G}.x" if G < 13 else "13+" for G in table.index]
    table.index.name = "floor(alcohol)"
    table.to_csv(REPORT / "q2_rules.csv")
    print(table.to_string())

    rule_text = "\n".join(f"{G}.x: lowest {f:.0%}" for G, (m, f) in rules.items() if m < 0)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.set(xlim=(0, 10), ylim=(0, 3.8)), ax.axis("off")
    box(ax, 0.1, 1.5, 1.6, 0.8, "11 physico-\nchemical features", "#eeeeee")
    box(ax, 2.3, 2.6, 2.6, 0.9, "Stage 1 (intrinsic)\nfloor(alcohol) lookup\n9→5, 10→6, 11→7, 12→8, 13+→6", "#cfe3f7")
    box(ax, 2.3, 0.95, 2.6, 1.2, "Stage 2 models\nLightGBM regressor (5 seeds):\n11 features + floor(alcohol)\n"
                                 "CatBoost classifier → E[grade]:\nfloor(alcohol) + 10 others", "#fde2c4")
    box(ax, 2.3, 0.05, 2.6, 0.5, "TreeSHAP explanations (post-hoc, Q4)", "#f3d6f0")
    box(ax, 5.5, 1.05, 1.7, 1.0, "percentile rank\nwithin the alcohol\ngroup, averaged", "#fde2c4")
    box(ax, 7.7, 1.5, 2.2, 1.5, f"Final grade\n= lookup − 1 for the\nlowest-ranked wines\n{rule_text}", "#d5ecd4")
    arrow(ax, (1.7, 2.0), (2.3, 3.0)), arrow(ax, (1.7, 1.8), (2.3, 1.55)), arrow(ax, (3.6, 0.95), (3.6, 0.58))
    arrow(ax, (4.9, 1.55), (5.5, 1.55)), arrow(ax, (7.2, 1.55), (7.7, 1.9)), arrow(ax, (4.9, 3.05), (7.7, 2.7))
    ax.text(7.6, 0.55, "fraction per group learned on train\n(grid 2.5%–47.5%; kept only if train QWK improves)",
            ha="center", fontsize=8, style="italic")
    fig.tight_layout()
    fig.savefig(REPORT / "q2_framework.png", dpi=200)


if __name__ == "__main__":
    main()
