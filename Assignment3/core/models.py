"""Model registry: name -> callable returning a fresh sklearn-style regressor (fit / predict)."""
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression


class ExpectedGrade(RegressorMixin, BaseEstimator):
    """Wrap a classifier so predict() returns the expected quality under its class probabilities."""

    def __init__(self, clf=None):
        self.clf = clf

    def fit(self, X, y):
        self.clf_ = clone(self.clf).fit(X, y)
        return self

    def predict(self, X):
        return self.clf_.predict_proba(X) @ self.clf_.classes_


# n_jobs=4: the host is shared; EBM would otherwise start one process per core.
MODELS = {
    "linear": LinearRegression,
    # tuned in E5 (random search, 30 configs): few, slow boosting rounds; the signal is weak
    "lgbm": lambda: LGBMRegressor(n_estimators=200, learning_rate=0.01, num_leaves=15, min_child_samples=100,
                                  subsample=0.9, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0,
                                  random_state=0, n_jobs=4, verbose=-1),
    "ebm": lambda: ExplainableBoostingRegressor(random_state=0, n_jobs=4),
    # interactions=0: multiclass EBM cannot show pair terms, so keep it a pure additive (fully visualizable) model
    "ebm_clf": lambda: ExpectedGrade(ExplainableBoostingClassifier(interactions=0, random_state=0, n_jobs=4)),
}
