"""E12: lookup table + one learned cut per alcohol group, ranked by cached model scores.

Grade = lookup[floor(alcohol)] (9 -> 5, 10 -> 6, 11 -> 7, 12 -> 8, 13+ -> 6), then inside each group 9-12 either
demote the lowest or promote the highest fraction of rows by a within-group score; group by group, the move with the
best training QWK is kept (or none). The score averages each model's within-group percentile.
Honest QWK: the policy is fitted on 4/5 of the rows and graded on the other 1/5 (3 model seeds x 5 split seeds).

Run from Assignment3/ after experiments.zoo cached the models:  python -m experiments.group_policy [names...]
Writes outputs/e7/subs/group_policy.csv (not uploaded).
"""
import sys

import numpy as np
from scipy.stats import rankdata

from core.dataset import TARGET, folds, load, write_submission
from core.metrics import honest_qwk, qwk
from experiments.zoo import OUT

FRACTIONS = np.arange(0.025, 0.5, 0.025)


def groups(X):
    return np.floor(X["alcohol"] + 1e-9).clip(9, 13).to_numpy(int)


def lookup(g):
    return np.where(g == 13, 6, g - 4)


def within_rank(scores, g):
    """Mean over models of the within-group percentile (0, 1]."""
    out = np.zeros(len(g))
    for G in np.unique(g):
        m = g == G
        out[m] = np.mean([rankdata(s[m]) / m.sum() for s in scores], axis=0)
    return out


def apply(rules, r, g):
    grade = lookup(g)
    for G, (move, fraction) in rules.items():
        m = g == G
        grade[m] += move * (r[m] <= fraction if move < 0 else r[m] > 1 - fraction)
    return grade


def fit(r, y, g):
    rules = {}
    for G in (9, 10, 11, 12):
        best = qwk(y, apply(rules, r, g))
        for move in (-1, 1):
            for fraction in FRACTIONS:
                score = qwk(y, apply(rules | {G: (move, fraction)}, r, g))
                if score > best + 1e-9:
                    best, rules[G] = score, (move, fraction)
    return rules


def evaluate(names, y, g):
    """Honest QWK of the policy, one value per (model seed, split seed): fitted on 4/5, graded on 1/5."""
    out = []
    for seed in (0, 1, 2):
        oof = [np.load(OUT / f"{n}_s{seed}.npz")["oof"] for n in names]
        for k in range(5):
            q = np.empty(len(y), int)
            for a, b in folds(200 + k).split(oof[0], y):
                q[b] = apply(fit(within_rank([s[a] for s in oof], g[a]), y[a], g[a]),
                             within_rank([s[b] for s in oof], g[b]), g[b])
            out.append(qwk(y, q))
    return out


def main(names):
    train, test = load()
    y, g, gt = train[TARGET].to_numpy(), groups(train), groups(test)
    oof = {s: [np.load(OUT / f"{n}_s{s}.npz")["oof"] for n in names] for s in (0, 1, 2)}
    base = sum((honest_qwk(y, np.load(OUT / f"lgbm_ai_bag_s{s}.npz")["oof"]) for s in (0, 1, 2)), [])
    ours = evaluate(names, y, g)
    d = np.subtract(ours, base)
    print(f"honest QWK over 15 splits: lgbm_ai_bag + global cuts {np.mean(base):.4f}, "
          f"group policy ({'+'.join(names)}) {np.mean(ours):.4f}; diff {d.mean():+.4f}, positive in {np.mean(d > 0):.0%}")

    r = within_rank([np.mean([oof[s][j] for s in oof], 0) for j in range(len(names))], g)
    rules = fit(r, y, g)
    print("rules (group: move, fraction):", {G: (m, round(f, 3)) for G, (m, f) in rules.items()})
    rt = within_rank([np.mean([np.load(OUT / f"{n}_s{s}.npz")["test"] for s in (0, 1, 2)], 0) for n in names], gt)
    grade = apply(rules, rt, gt)
    print("test grade counts:", dict(zip(*np.unique(grade, return_counts=True))))
    write_submission(test["id"], grade, OUT / "subs" / "group_policy.csv")


if __name__ == "__main__":
    main(sys.argv[1:] or ["lgbm_ai_bag", "cat_clf_ar"])
