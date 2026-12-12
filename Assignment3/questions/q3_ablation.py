"""Q3 ablation study. Writes outputs/report/q3_*.

Every number is an honest QWK: cut points / policy fitted on 4/5 of the rows, graded on the other 1/5, averaged over
5 split seeds x 3 model seeds (OOF predictions from the experiments.zoo cache), except where noted.
Rows starting with "global cuts" change one thing relative to "group policy → global cut points on the LightGBM score".
  q3_design.csv    remove one part of the final model at a time (paired difference to the full model)
  q3_features.csv  LightGBM + floor(alcohol) with one feature removed (1 model seed x 5 split seeds)
  q3_ablation.png  both tables as bar charts

Run from Assignment3/:  python -m questions.q3_ablation
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import cross_val_predict

from core.dataset import ROOT, TARGET, folds, load
from core.metrics import honest_qwk, qwk, to_grade
from experiments.group_policy import evaluate, groups, lookup
from experiments.zoo import LGB, OUT, steps

REPORT = ROOT / "outputs" / "report"
# Kaggle public leaderboard (2000 of the 10000 test rows), read from the Submissions page
PUBLIC = {"group policy (final model)": 0.4450, "LightGBM + floor(alcohol), 5-seed bag, global cuts": 0.4454,
          "EBM classifier, global cuts": 0.4418}


def cached(name):
    return [np.load(OUT / f"{name}_s{s}.npz")["oof"] for s in (0, 1, 2)]


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    train, _ = load()
    y, g = train[TARGET].to_numpy(), groups(train)
    cut = lambda name: sum((honest_qwk(y, o) for o in cached(name)), [])

    full = evaluate(["lgbm_ai_bag", "cat_clf_ar"], y, g)
    rows = {
        "full model: lookup + group policy (LightGBM + CatBoost ranks)": full,
        "− CatBoost ranks (LightGBM only)": evaluate(["lgbm_ai_bag"], y, g),
        "− LightGBM ranks (CatBoost only)": evaluate(["cat_clf_ar"], y, g),
        "− stage 2 (lookup table only)": [qwk(y, lookup(g))] * 15,
        "group policy → global cut points on the LightGBM score": cut("lgbm_ai_bag"),
        "  global cuts, − floor(alcohol) feature": cut("lgbm_bag"),
        "  global cuts, − 5-seed bagging": cut("lgbm_ai"),
        "  global cuts → rounding": [qwk(y, to_grade(o)) for o in cached("lgbm_ai_bag") for _ in range(5)],
        "reference: EBM classifier (intrinsic), global cuts": cut("ebm_clf"),
    }
    if (OUT / "tabpfn_clf_s0.npz").exists():  # needs a GPU and a TabPFN token: python -m experiments.tabpfn_oof
        rows["reference: TabPFN classifier (black box), global cuts"] = cut("tabpfn_clf")
    design = pd.DataFrame({"honest QWK": [np.mean(v) for v in rows.values()],
                           "sd": [np.std(v) for v in rows.values()],
                           "diff vs full": [np.mean(np.subtract(v, full)) for v in rows.values()],
                           "full better in": [np.mean(np.subtract(full, v) > 0) for v in rows.values()]}, index=list(rows))
    design.round(4).to_csv(REPORT / "q3_design.csv")
    print(design.round(4).to_string())
    print(pd.Series(PUBLIC, name="Kaggle public").to_string())

    X = train.drop(columns=["id", TARGET])
    model = lambda: steps(LGBMRegressor(**LGB, random_state=0))
    feats = {"all 11 features": X}
    feats |= {f"− {f}": X.drop(columns=f) for f in X.columns if f != "alcohol"}
    feats["− alcohol (and floor(alcohol))"] = X.drop(columns="alcohol")
    feats["alcohol only"] = X[["alcohol"]]
    score = {}
    for k, Xk in feats.items():
        m = model() if "alcohol" in Xk else LGBMRegressor(**LGB, random_state=0)
        score[k] = np.mean(honest_qwk(y, cross_val_predict(m, Xk, y, cv=folds(0))))
    features = pd.Series(score, name="honest QWK").to_frame()
    features["diff vs all"] = features["honest QWK"] - score["all 11 features"]
    features.round(4).to_csv(REPORT / "q3_features.csv")
    print(features.round(4).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1.2, 1]})
    d = design.drop(index="  global cuts → rounding").iloc[::-1]
    ax[0].barh(d.index, d["honest QWK"], xerr=d["sd"], color=["#dd8452" if k == d.index[-1] else "#4c72b0" for k in d.index])
    ax[0].set(xlim=(0.40, 0.425), xlabel="honest QWK (mean ± sd, 15 splits)",
              title=f"Design ablation (rounding instead of cut points: {design['honest QWK'].iloc[7]:.3f})")
    f = features.drop(index="− alcohol (and floor(alcohol))").iloc[::-1]
    ax[1].barh(f.index, f["honest QWK"], color="#4c72b0")
    ax[1].set(xlim=(0.41, 0.425), xticks=np.arange(0.41, 0.4251, 0.005), xlabel="honest QWK (5 splits)",
              title=f"Feature ablation (without alcohol: {score['− alcohol (and floor(alcohol))']:.3f})")
    fig.tight_layout()
    fig.savefig(REPORT / "q3_ablation.png", dpi=200)


if __name__ == "__main__":
    main()
