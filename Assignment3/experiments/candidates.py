"""Write E7 candidate submissions (nothing is uploaded) to outputs/e7/subs/.

  lookup   grade = table[floor(alcohol)]: 9 -> 5, 10 -> 6, 11 -> 7, 12 -> 8, 13+ -> 6 (the best monotone table on train)
  lgbm_ai_bag  lgbm + floor(alcohol), 5 random seeds: the most stable candidate across fold seeds
  lgbm_ai_bag_full  the same model refitted on 100% of train (15 random seeds), cuts from the OOF above
  blend    lgbm_ai_bag + cat_clf_ar + xgb_ar: isotonic + NNLS
OOF and test scores are averaged over the 3 fold seeds (15 fold models per model); cuts are fitted on that OOF.

Run from Assignment3/ after experiments.zoo has cached those models:  python -m experiments.candidates
"""
import numpy as np
from scipy.optimize import nnls
from sklearn.isotonic import IsotonicRegression

from core.dataset import TARGET, load, write_submission
from core.metrics import fit_cuts, qwk, to_grade
from lightgbm import LGBMRegressor

from experiments.zoo import LGB, OUT, Bag, steps

TABLE = {9: 5, 10: 6, 11: 7, 12: 8, 13: 6}


def lookup(alcohol):
    return np.floor(alcohol + 1e-9).clip(9, 13).map(TABLE).to_numpy()


def main():
    train, test = load()
    y = train[TARGET].to_numpy()
    print(f"lookup: train QWK {qwk(y, lookup(train['alcohol'])):.4f}")
    write_submission(test["id"], lookup(test["alcohol"]), OUT / "subs" / "lookup.csv")

    mean = lambda n, key: np.mean([np.load(OUT / f"{n}_s{s}.npz")[key] for s in (0, 1, 2)], 0)
    oof, tst = mean("lgbm_ai_bag", "oof"), mean("lgbm_ai_bag", "test")
    cuts = fit_cuts(y, oof)
    print(f"lgbm_ai_bag: in-sample OOF QWK {qwk(y, to_grade(oof, cuts)):.4f}")
    write_submission(test["id"], to_grade(tst, cuts), OUT / "subs" / "lgbm_ai_bag.csv")
    X, Xt = train.drop(columns=["id", TARGET]), test.drop(columns="id")
    full = steps(Bag(lambda s: LGBMRegressor(**LGB, random_state=s), 15)).fit(X, y).predict(Xt)
    print(f"lgbm_ai_bag_full: test score mean/std {full.mean():.4f}/{full.std():.4f} vs fold-average {tst.mean():.4f}/{tst.std():.4f}")
    write_submission(test["id"], to_grade(full, cuts), OUT / "subs" / "lgbm_ai_bag_full.csv")

    names = ["lgbm_ai_bag", "cat_clf_ar", "xgb_ar"]
    oof = np.column_stack([mean(n, "oof") for n in names])
    tst = np.column_stack([mean(n, "test") for n in names])
    iso = [IsotonicRegression(out_of_bounds="clip").fit(oof[:, j], y) for j in range(len(names))]
    cal = lambda S: np.column_stack([m.predict(S[:, j]) for j, m in enumerate(iso)])
    w = nnls(cal(oof), y.astype(float))[0]
    cuts = fit_cuts(y, cal(oof) @ w)
    print(f"blend: weights {dict(zip(names, w.round(3)))}, in-sample OOF QWK {qwk(y, to_grade(cal(oof) @ w, cuts)):.4f}")
    write_submission(test["id"], to_grade(cal(tst) @ w, cuts), OUT / "subs" / "blend.csv")


if __name__ == "__main__":
    main()
