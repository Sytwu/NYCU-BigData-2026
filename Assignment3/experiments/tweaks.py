"""E14: two last tweaks of the group policy, and which two Kaggle submissions to select for the private leaderboard.

  more data   rankers trained on 90% of train (10-fold OOF) instead of 80% (5-fold): does the policy gain from more data?
              If it does, the submission should use rankers refitted on all of train.
  demote -2   on top of the learned rules, also demote the lowest f2 <= f of 11.x / 12.x a second grade.
  selection   private = the better of the two selected submissions. Resample 8000 rows (private size) from honest OOF grades
              of the three submitted models and compare E[max] of each pair.
Every QWK is honest as in experiments.group_policy (policy / cuts fitted on 4/5, graded on 1/5; 3 model seeds x 5 splits).

Run from Assignment3/:  python -m experiments.tweaks [--skip-cache]
Caches outputs/e7/<model>_k10_s<seed>.npz; writes outputs/e14/{tweaks,selection}.csv.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from core.dataset import ROOT, TARGET, folds, load
from core.metrics import fit_cuts, qwk, to_grade
from experiments.group_policy import FRACTIONS, apply, fit, groups, within_rank
from experiments.zoo import OUT, ZOO

NAMES = ["lgbm_ai_bag", "cat_clf_ar"]
E14 = ROOT / "outputs" / "e14"


def cache_k10(name, seed):
    """Like experiments.zoo.cache with 10 folds (rankers see 90% of the rows); OOF only."""
    train, _ = load()
    X, y = train.drop(columns=["id", TARGET]), train[TARGET]
    oof = np.zeros(len(X))
    for a, b in StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y):
        oof[b] = ZOO[name]().fit(X.iloc[a], y.iloc[a]).predict(X.iloc[b])
    np.savez(OUT / f"{name}_k10_s{seed}.npz", oof=oof)


def fit2(r, y, g):
    """Learned rules of group_policy.fit, then per demoted group an extra fraction f2 <= f demoted a second grade."""
    rules, extra = fit(r, y, g), {}
    for G, (move, f) in rules.items():
        if move > 0:
            continue
        best = qwk(y, apply2(rules, extra, r, g))
        for f2 in FRACTIONS[FRACTIONS <= f]:
            score = qwk(y, apply2(rules, extra | {G: f2}, r, g))
            if score > best + 1e-9:
                best, extra[G] = score, f2
    return rules, extra


def apply2(rules, extra, r, g):
    grade = apply(rules, r, g)
    for G, f2 in extra.items():
        grade[(g == G) & (r <= f2)] -= 1
    return grade


def honest_grades(oofs, y, g, policy):
    """Honest grade vectors, one per (model seed, split seed); policy: 'group', 'group2' or 'cuts' (single model)."""
    out = []
    for oof in oofs:  # one entry per model seed: list of score arrays
        for k in range(5):
            q = np.empty(len(y), int)
            for a, b in folds(200 + k).split(oof[0], y):
                if policy == "cuts":
                    q[b] = to_grade(oof[0][b], fit_cuts(y[a], oof[0][a]))
                    continue
                ra, rb = within_rank([s[a] for s in oof], g[a]), within_rank([s[b] for s in oof], g[b])
                if policy == "group":
                    q[b] = apply(fit(ra, y[a], g[a]), rb, g[b])
                else:
                    q[b] = apply2(*fit2(ra, y[a], g[a]), rb, g[b])
            out.append(q)
    return out


def main(skip_cache):
    E14.mkdir(parents=True, exist_ok=True)
    train, _ = load()
    y, g = train[TARGET].to_numpy(), groups(train)
    load_oof = lambda n, s, tag="": np.load(OUT / f"{n}{tag}_s{s}.npz")["oof"]
    if not skip_cache:
        for n in NAMES:
            for s in (0, 1, 2):
                cache_k10(n, s)
                print("cached", n, s, flush=True)

    k5 = [[load_oof(n, s) for n in NAMES] for s in (0, 1, 2)]
    k10 = [[load_oof(n, s, "_k10") for n in NAMES] for s in (0, 1, 2)]
    base = honest_grades(k5, y, g, "group")
    variants = {"group policy (5-fold rankers, submitted)": base,
                "rankers on 90% of rows (10-fold)": honest_grades(k10, y, g, "group"),
                "+ demote a second grade (f2 <= f)": honest_grades(k5, y, g, "group2")}
    b = np.array([qwk(y, q) for q in base])
    rows = {}
    for name, grades in variants.items():
        s = np.array([qwk(y, q) for q in grades])
        rows[name] = {"honest QWK": s.mean(), "sd": s.std(), "diff vs submitted": (s - b).mean(),
                      "better in": f"{np.sum(s > b + 1e-12)} / {len(s)}"}
    table = pd.DataFrame(rows).T
    table.to_csv(E14 / "tweaks.csv")
    print(table.to_string(), flush=True)
    rules, extra = fit2(within_rank([np.mean([load_oof(n, s) for s in (0, 1, 2)], 0) for n in NAMES], g), y, g)
    print("full-train rules:", rules, "second-grade fractions:", extra)

    # selection: the three submitted models as honest grade vectors (same split seeds), private-sized resamples
    subs = {"group_policy": base,
            "lgbm_ai_bag": honest_grades([[load_oof("lgbm_ai_bag", s)] for s in (0, 1, 2)], y, g, "cuts"),
            "ebm_clf": honest_grades([[load_oof("ebm_clf", s)] for s in (0, 1, 2)], y, g, "cuts")}
    rng = np.random.default_rng(0)
    draws = {k: [] for k in subs}
    for _ in range(2000):
        i, idx = rng.integers(15), rng.integers(0, len(y), 8000)
        for k, v in subs.items():
            draws[k].append(qwk(y[idx], v[i][idx]))
    d = {k: np.array(v) for k, v in draws.items()}
    pairs = [("group_policy", "lgbm_ai_bag"), ("group_policy", "ebm_clf"), ("lgbm_ai_bag", "ebm_clf")]
    sel = pd.DataFrame({f"{a} + {c}": {"E[max]": np.maximum(d[a], d[c]).mean(), "E[first alone]": d[a].mean(),
                                         "agreement": np.mean([np.mean(subs[a][i] == subs[c][i]) for i in range(15)])}
                        for a, c in pairs}).T
    sel.to_csv(E14 / "selection.csv")
    print(sel.round(5).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip-cache", action="store_true")
    main(p.parse_args().skip_cache)
