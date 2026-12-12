"""Q4 explainability of the final model. Writes outputs/report/q4_*.

Stage 1 is intrinsic: the grade is read from a 5-entry table of floor(alcohol). Stage 2 is explained post-hoc with
TreeSHAP on the LightGBM ranker (5 seeds refitted on all of train; SHAP values are additive, so the bag's SHAP is the
mean of its members'). Within an alcohol group only the ranking matters, so SHAP says why one wine ranks below another.
  q4_global.png   mean |SHAP| over all test wines | SHAP beeswarm for the wines stage 2 acts on (11.x and 12.x)
  q4_case.png     case study: the lowest- and highest-ranked 12.x test wines (demoted to 7 vs kept at 8)
  q4_case.csv     their features, model percentiles and grades

Run from Assignment3/ after experiments.group_policy has written outputs/e7/subs/group_policy.csv:
  python -m questions.q4_explain
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor

from core.dataset import ROOT, TARGET, load
from experiments.group_policy import apply, fit, groups, lookup, within_rank
from experiments.zoo import LGB, OUT

REPORT = ROOT / "outputs" / "report"
NAMES = ["lgbm_ai_bag", "cat_clf_ar"]


def contributions(ax, phi, x, names, title, top=7):
    """Horizontal bars of one wine's SHAP values: the top features by |SHAP|, the rest summed."""
    order = np.argsort(-np.abs(phi))
    keep = order[:top]
    labels = [f"{names[j]} = {x[j]:g}" for j in keep] + [f"{len(names) - top} other features"]
    values = np.r_[phi[keep], phi[order[top:]].sum()][::-1]
    ax.barh(labels[::-1], values, color=np.where(values > 0, "#c44e52", "#4c72b0"))
    ax.axvline(0, color="black", lw=0.6)
    ax.set(xlabel="SHAP value (effect on LightGBM score, quality units)", title=title)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    train, test = load()
    y, g, gt = train[TARGET].to_numpy(), groups(train), groups(test)
    add = lambda X: X.assign(alc_int=np.floor(X["alcohol"] + 1e-9))
    X, Xt = add(train.drop(columns=["id", TARGET])), add(test.drop(columns="id"))

    # the decision exactly as in experiments.group_policy (fold-averaged cached scores)
    oof = [np.mean([np.load(OUT / f"{n}_s{s}.npz")["oof"] for s in (0, 1, 2)], 0) for n in NAMES]
    tst = [np.mean([np.load(OUT / f"{n}_s{s}.npz")["test"] for s in (0, 1, 2)], 0) for n in NAMES]
    rules = fit(within_rank(oof, g), y, g)
    rank = within_rank(tst, gt)
    grade = apply(rules, rank, gt)
    submitted = pd.read_csv(OUT / "subs" / "group_policy.csv")["quality"].to_numpy()
    assert (grade == submitted).all(), "re-run experiments.group_policy first"

    models = [LGBMRegressor(**LGB, random_state=s).fit(X, y) for s in range(5)]
    phi = np.mean([shap.TreeExplainer(m).shap_values(Xt) for m in models], 0)
    refit = np.mean([m.predict(Xt) for m in models], 0)
    print(f"refit vs fold-averaged LightGBM test score: Pearson r = {np.corrcoef(refit, tst[0])[0, 1]:.3f}")
    names = ["⌊alcohol⌋" if n == "alc_int" else n for n in Xt.columns]  # display names

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    imp = pd.Series(np.abs(phi).mean(0), index=names).sort_values()
    ax[0].barh(imp.index, imp.values, color="#4c72b0")
    ax[0].set(xlabel="mean |SHAP| over all test wines", title="Global importance (LightGBM ranker)")
    plt.sca(ax[1])
    m = np.isin(gt, (11, 12))
    keep = [j for j, n in enumerate(names) if n != "⌊alcohol⌋"]  # constant within a group: no role in the ranking
    shap.summary_plot(phi[m][:, keep], Xt[m].iloc[:, keep], show=False, plot_size=None, max_display=11)
    ax[1].set_title("Within-group drivers: test wines with 11–12.x% alcohol")
    fig.tight_layout()
    fig.savefig(REPORT / "q4_global.png", dpi=200)
    plt.close("all")

    in12 = np.flatnonzero(gt == 12)
    low, high = in12[np.argmin(rank[in12])], in12[np.argmax(rank[in12])]
    case = pd.DataFrame({k: Xt.iloc[i].drop("alc_int") for k, i in (("demoted", low), ("kept", high))}).T
    case["LightGBM score"] = [tst[0][i] for i in (low, high)]
    case["LightGBM pct"] = [within_rank([tst[0]], gt)[i] for i in (low, high)]
    case["CatBoost pct"] = [within_rank([tst[1]], gt)[i] for i in (low, high)]
    case["mean pct"] = [rank[i] for i in (low, high)]
    case["stage-1 grade"] = [lookup(gt)[i] for i in (low, high)]
    case["final grade"] = [grade[i] for i in (low, high)]
    case.insert(0, "id", test["id"].to_numpy()[[low, high]])
    case.round(4).to_csv(REPORT / "q4_case.csv")
    print(case.round(3).T.to_string())

    fig, ax = plt.subplots(1, 2, figsize=(14, 4), sharex=True)
    for a, i, kind in ((ax[0], low, "demoted 8 → 7"), (ax[1], high, "kept at 8")):
        contributions(a, phi[i], Xt.iloc[i].to_numpy(), names,
                      f"id {test['id'][i]}: alcohol {Xt['alcohol'][i]:g}%, {kind}\n"
                      f"within-12.x percentile {rank[i]:.2f} (LightGBM score {tst[0][i]:.2f})")
    fig.tight_layout()
    fig.savefig(REPORT / "q4_case.png", dpi=200)


if __name__ == "__main__":
    main()
