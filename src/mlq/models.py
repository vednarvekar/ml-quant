"""Model kinds for the cross-sectional ranker. Same inputs (rows = stock-days, day-major order).

gbm   LightGBM regression on the demeaned 5-day return (the current live model)
rank  LightGBM LambdaRank: learns the ORDER of stocks within each day directly (what we trade);
      labels = daily return quintile 0..4
mlp   small neural net (scikit-learn MLP, 64-32). Inputs are each feature's daily cross-sectional
      rank in [0, 1] (NaN -> 0.5), so no scaling or missing-value problems; label clipped at 1/99%.
      A second opinion that makes different mistakes than trees.
"""
import numpy as np
from lightgbm import LGBMRanker
from sklearn.neural_network import MLPRegressor

from mlq import ml_swing as ms


def day_quintile(y: np.ndarray, day: np.ndarray) -> np.ndarray:
    out = np.zeros(len(y), int)
    for d in np.unique(day):
        i = np.where(day == d)[0]
        r = np.argsort(np.argsort(y[i]))
        out[i] = (r * 5 // max(len(i), 1)).clip(0, 4)
    return out


def rank_features(X: np.ndarray) -> np.ndarray:
    """(T,N,F) -> per-day cross-sectional ranks in [0,1], NaN -> 0.5."""
    T, N, F = X.shape
    out = np.full_like(X, 0.5)
    for k in range(F):
        x = X[:, :, k]
        ok = np.isfinite(x)
        r = np.argsort(np.argsort(np.where(ok, x, np.inf), axis=1), axis=1).astype(float)
        n = ok.sum(axis=1, keepdims=True)
        out[:, :, k] = np.where(ok, r / np.maximum(n - 1, 1), 0.5)
    return out


class Model:
    def __init__(self, kind: str):
        self.kind = kind

    def fit(self, X, y, day):
        """X (rows,F), y (rows,), day (rows,) day index, rows sorted by day."""
        if self.kind == "gbm":
            self.m = ms.make_model().fit(X, y)
        elif self.kind == "rank":
            _, sizes = np.unique(day, return_counts=True)
            self.m = LGBMRanker(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=500,
                                subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0,
                                lambdarank_truncation_level=20, verbose=-1, n_jobs=4)
            self.m.fit(X, day_quintile(y, day), group=sizes)
        elif self.kind == "mlp":
            lo, hi = np.nanpercentile(y, [1, 99])
            self.m = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=2048, learning_rate_init=1e-3,
                                  max_iter=30, early_stopping=True, validation_fraction=0.1, n_iter_no_change=4,
                                  random_state=0)
            self.m.fit(X, np.clip(y, lo, hi) * 100)
        else:
            raise ValueError(self.kind)
        return self

    def predict(self, X):
        return self.m.predict(X)
