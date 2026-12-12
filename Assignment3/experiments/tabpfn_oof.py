"""E7f: TabPFN (tabular foundation model, black box) in the zoo's format: outputs/e7/tabpfn_{clf,reg}_s<seed>.npz.

Features: the 11 columns + alc_int = floor(alcohol). Classifier score = expected grade under its class probabilities.
GPU:  gpu_run.sh 90 $PWD 'TABPFN_TOKEN="$(cat ../.tabpfn/token)" python -m experiments.tabpfn_oof 0'
"""
import sys
import time

import numpy as np
from tabpfn import TabPFNClassifier, TabPFNRegressor

from core.dataset import TARGET, folds, load
from core.models import ExpectedGrade
from experiments.zoo import OUT

MODELS = {"tabpfn_clf": lambda: ExpectedGrade(TabPFNClassifier(device="cuda", ignore_pretraining_limits=True)),
          "tabpfn_reg": lambda: TabPFNRegressor(device="cuda", ignore_pretraining_limits=True)}


def main(seeds):
    train, test = load()
    X = train.drop(columns=["id", TARGET]).assign(alc_int=lambda d: np.floor(d["alcohol"] + 1e-9))
    Xt = test.drop(columns="id").assign(alc_int=lambda d: np.floor(d["alcohol"] + 1e-9))
    y = train[TARGET]
    for seed in seeds:
        for name, make in MODELS.items():
            t = time.time()
            oof, tst = np.zeros(len(X)), np.zeros(len(Xt))
            for a, b in folds(seed).split(X, y):
                m = make().fit(X.iloc[a], y.iloc[a])
                oof[b] = m.predict(X.iloc[b])
                tst += m.predict(Xt) / 5
            np.savez(OUT / f"{name}_s{seed}.npz", oof=oof, test=tst)
            print(f"{name} s{seed}: rmse {np.sqrt(np.mean((oof - y) ** 2)):.4f}  {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [0])
