"""Q1 preliminary analysis: labels, where the signal is, and baselines. Writes outputs/report/q1_*.

  q1_data.png      label distribution | mean quality vs alcohol (0.25 bins) | Spearman with quality, overall and within floor(alcohol)
  q1_baselines.csv honest QWK (cuts fitted on 4/5, graded on 1/5) of simple baselines, from the experiments.zoo cache
  q1_info.csv      out-of-fold log loss: class prior / floor(alcohol) table / CatBoost on all features

Run from Assignment3/:  python -m questions.q1_analysis   (needs the zoo cache; uses only the competition files)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import spearmanr
from sklearn.metrics import log_loss

from core.dataset import ROOT, TARGET, folds, load
from core.metrics import honest_qwk, qwk
from experiments.group_policy import groups, lookup
from experiments.zoo import OUT

REPORT = ROOT / "outputs" / "report"


def mean_sd(values):
    return f"{np.mean(values):.4f} ± {np.std(values):.4f}"


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    train, _ = load()
    y, g = train[TARGET].to_numpy(), groups(train)
    features = [c for c in train.columns if c not in ("id", TARGET)]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    grades = np.arange(3, 9)
    share = train[TARGET].value_counts(normalize=True).reindex(grades, fill_value=0)
    ax[0].bar(grades, share, 0.6)
    bins = np.floor(train["alcohol"] * 4 + 1e-6) / 4 + 0.125  # bin centres; edges fall on whole numbers
    m = train.groupby(bins)[TARGET].agg(["mean", "size"]).query("size >= 20")
    ax[1].plot(m.index, m["mean"], "o-", ms=3)
    for x in (10, 11, 12):
        ax[1].axvline(x, color="gray", lw=0.8, ls=":")
    ax[0].set(xlabel="quality", ylabel="share of wines", title="Label distribution")
    ax[1].set(xlabel="alcohol (% vol, 0.25 bins with ≥20 wines)", ylabel="mean quality", title="Quality vs alcohol")

    rho = pd.DataFrame({
        "overall": [spearmanr(train[f], y)[0] for f in features],
        # size-weighted mean of the correlation inside each floor(alcohol) group
        "within ⌊alcohol⌋ groups": [np.average([spearmanr(train[f][g == G], y[g == G])[0] for G in np.unique(g)],
                                                 weights=[np.sum(g == G) for G in np.unique(g)]) for f in features],
    }, index=features)
    rho.round(3).to_csv(REPORT / "q1_spearman.csv")
    rho.plot.barh(ax=ax[2], width=0.8)
    ax[2].axvline(0, color="black", lw=0.6)
    ax[2].legend(loc="center right", fontsize=8)
    ax[2].set(xlabel="Spearman ρ with quality", title="Feature association")
    fig.tight_layout()
    fig.savefig(REPORT / "q1_data.png", dpi=200)

    rows = {"lookup table floor(alcohol) -> 5/6/7/8 (no fitting)": [qwk(y, lookup(g))]}
    for name, label in (("linear", "linear regression"), ("ebm_clf_aonly", "EBM on floor(alcohol) only"),
                        ("lgbm", "LightGBM, 11 raw features"), ("ebm_clf", "EBM classifier, 11 raw features")):
        rows[label] = sum((honest_qwk(y, np.load(OUT / f"{name}_s{s}.npz")["oof"]) for s in (0, 1, 2)), [])
    table = pd.DataFrame({"honest QWK": {k: mean_sd(v) for k, v in rows.items()}})
    table.to_csv(REPORT / "q1_baselines.csv")
    print(table.to_string())

    # how much the features beyond floor(alcohol) can add: out-of-fold log loss (lower is better)
    prior, table_p, cat = (np.zeros((len(y), 6)) for _ in range(3))
    X = train[features].assign(alc_int=g).drop(columns="alcohol")
    for a, b in folds(0).split(X, y):
        onehot = lambda v: (np.asarray(v)[:, None] == grades).astype(float)
        prior[b] = onehot(y[a]).mean(0) + 1e-6
        for G in np.unique(g):
            table_p[b[g[b] == G]] = onehot(y[a][g[a] == G]).mean(0) + 1e-6
        clf = CatBoostClassifier(iterations=800, learning_rate=0.03, depth=5, l2_leaf_reg=10, thread_count=4,
                                 verbose=0, random_seed=0).fit(X.iloc[a], y[a])
        cat[b] = clf.predict_proba(X.iloc[b])
    norm = lambda p: p / p.sum(1, keepdims=True)
    info = pd.Series({"class prior": log_loss(y, norm(prior), labels=grades),
                      "floor(alcohol) table": log_loss(y, norm(table_p), labels=grades),
                      "CatBoost, alc_int + 10 other features": log_loss(y, cat, labels=grades)}, name="OOF log loss")
    info.round(4).to_csv(REPORT / "q1_info.csv")
    print(info.round(4).to_string())


if __name__ == "__main__":
    main()
