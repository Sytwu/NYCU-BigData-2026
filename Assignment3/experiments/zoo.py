"""E7 model zoo: cache 5-fold OOF + test predictions for many models, so blends and cut-point studies need no refits.

Run from Assignment3/:  python -m experiments.zoo knn lgbm_bag ... [--seeds 0 1 2]
Writes outputs/e7/<model>_s<seed>.npz with oof (15000,) and test (10000,) = mean of the 5 fold models.
"""
import argparse
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVR
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler
from xgboost import XGBRegressor

from core.dataset import ROOT, TARGET, folds, load
from core.models import MODELS, ExpectedGrade
from experiments.vae import VAELatent

OUT = ROOT / "outputs" / "e7"


class FrankHall(RegressorMixin, BaseEstimator):
    """Ordinal regression as K-1 binary models "y > k"; predict() = lowest grade + sum_k P(y > k)."""
    def __init__(self, clf=None):
        self.clf = clf
    def fit(self, X, y):
        self.ks_ = np.unique(y)[:-1]
        self.clfs_ = [clone(self.clf).fit(X, (y > k).astype(int)) for k in self.ks_]
        return self
    def predict(self, X):
        return self.ks_[0] + sum(c.predict_proba(X)[:, 1] for c in self.clfs_)


class Bag(RegressorMixin, BaseEstimator):
    """Average of the same model with several random_state values (variance reduction)."""
    def __init__(self, make=None, n=5):
        self.make, self.n = make, n
    def fit(self, X, y):
        self.models_ = [self.make(s).fit(X, y) for s in range(self.n)]
        return self
    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models_], axis=0)


class TwoStage(RegressorMixin, BaseEstimator):
    """Mean quality per integer alcohol (a lookup table), plus a small model of what is left over."""
    def __init__(self, rest=None):
        self.rest = rest
    def fit(self, X, y):
        ai = np.floor(X["alcohol"] + 1e-9).clip(9, 12)
        self.table_ = pd.Series(np.asarray(y, float)).groupby(ai.to_numpy()).mean()
        self.rest_ = clone(self.rest).fit(X, y - self.table_[ai].to_numpy())
        return self
    def predict(self, X):
        return self.table_[np.floor(X["alcohol"] + 1e-9).clip(9, 12)].to_numpy() + self.rest_.predict(X)


class OrderedLogit(RegressorMixin, BaseEstimator):
    """Proportional-odds (cumulative logit) model: P(y <= k) = sigmoid(t_k - x.b); predict() = expected grade."""
    def fit(self, X, y):
        from statsmodels.miscmodels.ordinal_model import OrderedModel
        self.scaler_ = StandardScaler().fit(X)
        self.res_ = OrderedModel(np.asarray(y), self.scaler_.transform(X), distr="logit").fit(method="bfgs", disp=0, maxiter=500)
        self.classes_ = np.unique(y)
        return self
    def predict(self, X):
        return self.res_.predict(self.scaler_.transform(X)) @ self.classes_


def onehot_alc(X):
    """alcohol -> one column per integer part 10..12 (9 and below is the base level, 13+ joins 12), other features as is."""
    ai = np.floor(X["alcohol"] + 1e-9).clip(9, 12)
    return np.column_stack([X.drop(columns="alcohol").to_numpy()] + [(ai == k).to_numpy(float) for k in (10, 11, 12)])


def scaled(model, alcohol_weight=1.0):
    """Standardize, then stretch alcohol (the column with the signal) before a distance-based model."""
    w = np.ones(11); w[10] = alcohol_weight
    return make_pipeline(StandardScaler(), FunctionTransformer(lambda X: X * w), model)


def steps(model, keep=True, only=False):
    """Add alc_int = floor(alcohol): in hw3, quality is a step function of the integer part of alcohol."""
    def add(X):
        X = X.assign(alc_int=np.floor(X["alcohol"] + 1e-9))
        return X[["alc_int"]] if only else X if keep else X.drop(columns="alcohol")
    return make_pipeline(FunctionTransformer(add), model)


LGB = dict(n_estimators=200, learning_rate=0.01, num_leaves=15, min_child_samples=100, subsample=0.9, subsample_freq=1,
           colsample_bytree=0.7, reg_lambda=10.0, n_jobs=4, verbose=-1)
ZOO = MODELS | {
    "lgbm_bag": lambda: Bag(lambda s: LGBMRegressor(**LGB, random_state=s), 5),
    "xgb": lambda: XGBRegressor(n_estimators=400, learning_rate=0.02, max_depth=3, min_child_weight=50, subsample=0.8,
                                colsample_bytree=0.7, reg_lambda=10.0, n_jobs=4, random_state=0),
    "cat": lambda: CatBoostRegressor(iterations=800, learning_rate=0.03, depth=5, l2_leaf_reg=10, thread_count=4,
                                     verbose=0, random_seed=0),
    "cat_clf": lambda: ExpectedGrade(CatBoostClassifier(iterations=800, learning_rate=0.03, depth=5, l2_leaf_reg=10,
                                                        thread_count=4, verbose=0, random_seed=0)),
    "et": lambda: ExtraTreesRegressor(500, min_samples_leaf=50, max_features=0.5, n_jobs=4, random_state=0),
    "spline": lambda: make_pipeline(SplineTransformer(n_knots=8), Ridge(1.0)),
    "knn100": lambda: scaled(KNeighborsRegressor(100), 1.0),
    "knn200a3": lambda: scaled(KNeighborsRegressor(200), 3.0),
    "knn400a3": lambda: scaled(KNeighborsRegressor(400), 3.0),
    "fh_logit": lambda: FrankHall(make_pipeline(SplineTransformer(n_knots=8), LogisticRegression(C=1.0, max_iter=2000))),
    "fh_lgbm": lambda: FrankHall(LGBMClassifier(**LGB, random_state=0)),
    "lgbm_ai": lambda: steps(MODELS["lgbm"]()),
    "lgbm_ar": lambda: steps(MODELS["lgbm"](), keep=False),
    "xgb_ai": lambda: steps(ZOO["xgb"]()),
    "xgb_ar": lambda: steps(ZOO["xgb"](), keep=False),
    "ebm_clf_ai": lambda: steps(MODELS["ebm_clf"]()),
    "ebm_clf_ar": lambda: steps(MODELS["ebm_clf"](), keep=False),
    "cat_clf_ar": lambda: steps(ZOO["cat_clf"](), keep=False),
    "ebm_clf_aonly": lambda: steps(MODELS["ebm_clf"](), only=True),
    "lgbm_ai_bag": lambda: steps(Bag(lambda s: LGBMRegressor(**LGB, random_state=s), 5)),
    "two_lgbm": lambda: TwoStage(LGBMRegressor(**(LGB | dict(n_estimators=300)), random_state=0)),
    "two_ebm": lambda: TwoStage(ExplainableBoostingRegressor(random_state=0, n_jobs=4)),
    "fh_ebm_ai": lambda: steps(FrankHall(ExplainableBoostingClassifier(random_state=0, n_jobs=4))),
    "vae_lgbm": lambda: make_pipeline(VAELatent(), LGBMRegressor(**LGB, random_state=0)),
    "vae_only_lgbm": lambda: make_pipeline(VAELatent(only=True), LGBMRegressor(**LGB, random_state=0)),
    "vae_only_ebm_clf": lambda: make_pipeline(VAELatent(only=True), MODELS["ebm_clf"]()),
    "ologit": lambda: OrderedLogit(),
    "ologit_ai": lambda: make_pipeline(FunctionTransformer(onehot_alc), OrderedLogit()),
    # black boxes (E7f)
    "et_ai": lambda: steps(ExtraTreesRegressor(500, min_samples_leaf=50, max_features=0.5, n_jobs=4, random_state=0)),
    "hgb_clf_ai": lambda: steps(ExpectedGrade(HistGradientBoostingClassifier(learning_rate=0.03, max_iter=300, max_leaf_nodes=15,
                                                                              min_samples_leaf=100, l2_regularization=10, random_state=0))),
    "mlp_clf_ai": lambda: make_pipeline(FunctionTransformer(onehot_alc), StandardScaler(),
                                        ExpectedGrade(MLPClassifier((64, 64), alpha=1e-2, early_stopping=True, max_iter=300, random_state=0))),
    "svr_ai": lambda: make_pipeline(FunctionTransformer(onehot_alc), StandardScaler(), SVR(C=0.3, epsilon=0.5, cache_size=2000)),
    # best of 30 Optuna trials on OOF log loss (experiments/tune_cat.py)
    "cat_tuned": lambda: steps(ExpectedGrade(CatBoostClassifier(iterations=308, learning_rate=0.0668, depth=2, l2_leaf_reg=13.4,
                                                                random_strength=0.76, bagging_temperature=0.80, thread_count=4,
                                                                verbose=0, random_seed=0)), keep=False),
    "fh_ebm": lambda: FrankHall(ExplainableBoostingClassifier(random_state=0, n_jobs=4)),  # binary EBM keeps pair terms
}


def cache(name, seed):
    train, test = load()
    X, y, Xt = train.drop(columns=["id", TARGET]), train[TARGET], test.drop(columns="id")
    oof, tst = np.zeros(len(X)), np.zeros(len(Xt))
    for a, b in folds(seed).split(X, y):
        m = ZOO[name]().fit(X.iloc[a], y.iloc[a])
        oof[b] = m.predict(X.iloc[b])
        tst += m.predict(Xt) / 5
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{name}_s{seed}.npz", oof=oof, test=tst)
    return oof


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=ZOO)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    y = load()[0][TARGET].to_numpy()
    for name in args.models:
        for seed in args.seeds:
            t = time.time()
            oof = cache(name, seed)
            print(f"{name} s{seed}: rmse {np.sqrt(np.mean((oof - y) ** 2)):.4f}  {time.time() - t:.0f}s", flush=True)
