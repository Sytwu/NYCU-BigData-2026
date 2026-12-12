"""Competition metric and the mapping from continuous scores to integer grades."""
import numpy as np


def qwk(y, pred):
    """Quadratic weighted kappa, the Kaggle metric (same value as sklearn's cohen_kappa_score, ~20x faster)."""
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    lo, k = min(y.min(), pred.min()), max(y.max(), pred.max()) - min(y.min(), pred.min()) + 1
    observed = np.bincount((y - lo) * k + pred - lo, minlength=k * k).reshape(k, k)
    expected = np.outer(observed.sum(1), observed.sum(0)) / len(y)
    w = np.subtract.outer(np.arange(k), np.arange(k)) ** 2
    return 1 - (w * observed).sum() / (w * expected).sum()


def to_grade(score, cuts=None):
    """Map continuous scores to quality 0-10: round, or count how many cut points each score passes."""
    if cuts is None:
        return np.clip(np.rint(score), 0, 10).astype(int)
    return np.searchsorted(np.sort(cuts), score)


def fit_cuts(y, score, passes=3):
    """The 10 cut points between grades 0..10 that maximize QWK on (y, score).

    Scores must be on the quality scale (the search starts from rounding). Coordinate search: each cut in turn moves to the best of ~200 score quantiles
    between its neighbours. Unlike Nelder-Mead it does not stall when scores take few distinct values.
    """
    cuts = np.arange(0.5, 10)
    cand = np.unique(np.quantile(score, np.linspace(0, 1, 201)))
    for _ in range(passes):
        for j in range(10):
            lo, hi = (cuts[j - 1] if j else -np.inf), (cuts[j + 1] if j < 9 else np.inf)
            options = np.r_[cuts[j], cand[(cand > lo) & (cand < hi)]]
            gains = [qwk(y, to_grade(score, np.r_[cuts[:j], c, cuts[j + 1:]])) for c in options]
            cuts[j] = options[np.argmax(gains)]  # ties keep the current cut
    return cuts


def honest_qwk(y, score, split_seeds=range(200, 205)):
    """QWK with cut points fitted on 4/5 of the rows and graded on the other 1/5, one value per split seed."""
    from core.dataset import folds
    out = []
    for seed in split_seeds:
        grade = np.empty(len(y), int)
        for a, b in folds(seed).split(score, y):
            grade[b] = to_grade(score[b], fit_cuts(y[a], score[a]))
        out.append(qwk(y, grade))
    return out


if __name__ == "__main__":
    # step-shaped scores squeezed toward the mean: cut points must beat rounding
    rng = np.random.default_rng(0)
    y = rng.integers(3, 9, 2000)
    score = np.round(5.5 + 0.3 * (y - 5.5) + rng.normal(0, 0.3, y.size), 1)
    assert qwk(y, to_grade(score, fit_cuts(y, score))) > qwk(y, to_grade(score)) + 0.05
    from sklearn.metrics import cohen_kappa_score
    assert np.isclose(qwk(y, to_grade(score)), cohen_kappa_score(y, to_grade(score), weights="quadratic"))
    print("ok")
