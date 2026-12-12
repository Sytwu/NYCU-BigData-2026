"""E13: does a Bayesian-network generator explain quality better than CatBoost?

Forensics (E7a/E8) suggest a Bayesian-network-style generator: every value is an original WineQT value and alcohol acts as
a categorical node floor(alcohol). Here a discrete BN is fitted to train: alcohol -> floor(alcohol) (9..13), every other
feature -> k quantile bins, structure by hill climbing (pgmpy), CPDs by Dirichlet-smoothed counts. P(quality | features)
comes from quality's Markov blanket: P(q | pa(q)) * prod over children c of P(c | pa(c)).
Nested: bins, structure and CPDs are learned on 4/5 of the rows (folds(0), the split of questions.q1_analysis), scored on
the other 1/5. Reference OOF log loss (outputs/report/q1_info.csv): class prior 1.1860, floor(alcohol) table 1.0617,
CatBoost 1.0598. A "forced" variant links quality to every feature to check that the search is not just too
conservative. If the BN cannot beat CatBoost, reconstructing the generator offers no extra signal.

Run from Assignment3/:  python -m experiments.bn_generator     (needs pgmpy)
Writes outputs/e13_bn/results.csv and blankets.csv.
"""
from collections import Counter

import numpy as np
import pandas as pd
from pgmpy.base import DAG
from pgmpy.estimators import HillClimbSearch
from sklearn.metrics import log_loss

from core.dataset import ROOT, TARGET, folds, load
from core.metrics import honest_qwk

GRADES = np.arange(3, 9)
OUT = ROOT / "outputs" / "e13_bn"


def binner(X, k):
    """Bin edges from the training rows; returns a function that bins any rows the same way."""
    edges = {c: np.unique(np.quantile(X[c], np.linspace(0, 1, k + 1)[1:-1])) for c in X if c != "alcohol"}

    def apply(Z):
        D = pd.DataFrame({c: np.searchsorted(e, Z[c].to_numpy(), side="right") for c, e in edges.items()})
        D["alcohol"] = np.floor(Z["alcohol"].to_numpy() + 1e-9).clip(9, 13).astype(int)
        return D
    return apply


def posterior(D, y, Dv, dag, alpha=1.0):
    """P(quality | features) for the rows of Dv, from quality's Markov blanket in dag."""
    D = D.assign(quality=y)
    logp = np.zeros((len(Dv), len(GRADES)))
    for node in ["quality", *dag.successors("quality")]:
        pa = sorted(dag.predecessors(node))
        k = len(GRADES) if node == "quality" else D[node].nunique()
        joint = D.groupby(pa + [node]).size().rename("n").reset_index()
        marg = D.groupby(pa).size().rename("n").reset_index() if pa else None
        for j, q in enumerate(GRADES):
            V = Dv.assign(quality=q)
            nj = V[pa + [node]].merge(joint, on=pa + [node], how="left")["n"].fillna(0).to_numpy()
            nm = V[pa].merge(marg, on=pa, how="left")["n"].fillna(0).to_numpy() if pa else len(D)
            logp[:, j] += np.log((nj + alpha) / (nm + alpha * k))
    p = np.exp(logp - logp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def run(X, y, k, score, alpha=1.0):
    """score: a pgmpy structure score, or "forced" = floor(alcohol) -> quality -> every feature (naive Bayes per group)."""
    P, blankets = np.zeros((len(y), len(GRADES))), Counter()
    others = [c for c in X if c != "alcohol"]
    for a, b in folds(0).split(X, y):
        f = binner(X.iloc[a], k)
        D, Dv = f(X.iloc[a]), f(X.iloc[b])
        if score == "forced":
            dag = DAG([("alcohol", "quality")] + [(p, c) for c in others for p in ("alcohol", "quality")])
        else:
            dag = HillClimbSearch(D.assign(quality=y[a]).astype(str)).estimate(scoring_method=score, max_indegree=3,
                                                                                show_progress=False)
        P[b] = posterior(D, y[a], Dv, dag, alpha)
        blankets.update(dag.get_markov_blanket("quality"))
    return P, blankets


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, _ = load()
    X, y = train.drop(columns=["id", TARGET]), train[TARGET].to_numpy()
    rows, blanket_rows = [], {}
    variants = [(s, k, 1.0) for s in ("bic-d", "bdeu") for k in (5, 10, 20)] + [("forced", 3, 5.0), ("forced", 5, 5.0)]
    for score, k, alpha in variants:
        P, blankets = run(X, y, k, score, alpha)
        q = honest_qwk(y, P @ GRADES)
        rows.append({"score": score, "bins": k, "alpha": alpha, "OOF log loss": log_loss(y, P, labels=GRADES),
                     "honest QWK (expected grade + cuts)": np.mean(q), "sd": np.std(q)})
        blanket_rows[f"{score}, {k} bins"] = {f: n / 5 for f, n in blankets.items()}  # share of the 5 folds
        print(pd.DataFrame(rows).round(4).iloc[-1].to_dict(), "| blanket:", dict(blankets), flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(blanket_rows).fillna(0).T.to_csv(OUT / "blankets.csv")


if __name__ == "__main__":
    main()
