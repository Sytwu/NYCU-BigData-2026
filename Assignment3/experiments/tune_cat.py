"""E7f: Optuna search for the CatBoost classifier (alcohol -> floor(alcohol)), minimizing 5-fold OOF log loss.

Log loss rather than QWK: a proper score of the class probabilities, far less noisy than QWK after cut fitting.
Run from Assignment3/:  python -m experiments.tune_cat [n_trials]   -> prints the best parameters.
"""
import sys

import numpy as np
import optuna
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import cross_val_predict

from core.dataset import TARGET, folds, load


def main(n_trials):
    train, _ = load()
    X = train.drop(columns=["id", TARGET]).assign(alc_int=lambda d: np.floor(d["alcohol"] + 1e-9)).drop(columns="alcohol")
    y = train[TARGET]

    def objective(trial):
        clf = CatBoostClassifier(iterations=trial.suggest_int("iterations", 200, 2000, log=True),
                                 learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
                                 depth=trial.suggest_int("depth", 2, 8),
                                 l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 100, log=True),
                                 random_strength=trial.suggest_float("random_strength", 0.1, 10, log=True),
                                 bagging_temperature=trial.suggest_float("bagging_temperature", 0, 2),
                                 thread_count=4, verbose=0, random_seed=0)
        return log_loss(y, cross_val_predict(clf, X, y, cv=folds(0), method="predict_proba"))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials, callbacks=[lambda s, t: print(f"trial {t.number}: {t.value:.5f}", flush=True)])
    print("best", study.best_value, study.best_params)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
