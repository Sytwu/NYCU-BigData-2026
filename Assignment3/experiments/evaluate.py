"""Score cached E7 predictions honestly: cut points (and blend weights) fitted on 4/5 of rows, applied to the other 1/5.

Run from Assignment3/:  python -m experiments.evaluate ebm_clf lgbm knn200a3 ... [--blend ebm_clf+lgbm ...]
Each model is scored on every fold seed it has been cached for; the difference to the first model is a paired
bootstrap over rows (300 resamples, pooled over seeds).
"""
import argparse

import numpy as np
from scipy.optimize import nnls
from sklearn.isotonic import IsotonicRegression

from core.dataset import TARGET, folds, load
from core.metrics import fit_cuts, qwk, to_grade
from experiments.zoo import OUT


def scores(name, seed):
    """OOF scores of a model, or of a blend "a+b+c" (NNLS weights) / "a~b~c" (equal weights), fitted per honest split."""
    return np.column_stack([np.load(OUT / f"{m}_s{seed}.npz")["oof"] for m in name.replace("~", "+").split("+")])


def honest(y, S, seed, equal=False):
    """Grades for every row, each from cuts (and blend weights) fitted on the other 4/5 of rows.

    A blend first maps each model's score to E[y | score] (isotonic: same ranking, calibrated), then weights them
    by non-negative least squares. Without calibration NNLS favours well-calibrated models, not well-ranked ones,
    and only the ranking matters once cut points are fitted.
    """
    grades = np.zeros(len(y), dtype=int)
    for a, b in folds(seed + 100).split(S, y):
        Sa, Sb = S[a], S[b]
        if S.shape[1] > 1:
            iso = [IsotonicRegression(out_of_bounds="clip").fit(Sa[:, j], y[a]) for j in range(S.shape[1])]
            Sa, Sb = (np.column_stack([m.predict(T[:, j]) for j, m in enumerate(iso)]) for T in (Sa, Sb))
        w = np.full(S.shape[1], 1 / S.shape[1]) if equal else nnls(Sa, y[a].astype(float))[0] if S.shape[1] > 1 else np.ones(1)
        grades[b] = to_grade(Sb @ w, fit_cuts(y[a], Sa @ w))
    return grades


def main(names, seeds):
    y = load()[0][TARGET].to_numpy()
    seeds = [s for s in seeds if all((OUT / f"{m}_s{s}.npz").exists() for n in names for m in n.replace("~", "+").split("+"))]
    grades = {n: [honest(y, scores(n, s), s, "~" in n) for s in seeds] for n in names}
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(300 // len(seeds))]
    ref = grades[names[0]]
    print(f"seeds {seeds}, diff vs {names[0]}")
    for n, gs in grades.items():
        rmse = np.mean([np.sqrt(np.mean((scores(n, s).mean(1) - y) ** 2)) for s in seeds])
        d = [qwk(y[i], g[i]) - qwk(y[i], r[i]) for g, r in zip(gs, ref) for i in idx]
        print(f"{n:40s} honest {np.mean([qwk(y, g) for g in gs]):.4f}  rmse(mean) {rmse:.4f}  "
              f"diff {np.mean(d):+.4f} ± {np.std(d):.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    main(args.names, args.seeds)
