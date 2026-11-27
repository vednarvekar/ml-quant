import numpy as np

from mlq.models import Model, day_quintile, rank_features


def test_day_quintile_per_day():
    y = np.array([1, 2, 3, 4, 5, 50, 40, 30, 20, 10], float)
    d = np.array([0] * 5 + [1] * 5)
    np.testing.assert_array_equal(day_quintile(y, d), [0, 1, 2, 3, 4, 4, 3, 2, 1, 0])


def test_rank_features_range_and_nan():
    X = np.array([[[1.0], [3.0], [np.nan], [2.0]]])
    R = rank_features(X)[0, :, 0]
    np.testing.assert_allclose(R, [0.0, 1.0, 0.5, 0.5])


def test_models_learn_a_simple_signal():
    rng = np.random.default_rng(0)
    days, n = 300, 40
    X = rng.normal(size=(days * n, 3))
    y = 0.5 * X[:, 0] + rng.normal(size=days * n)
    day = np.repeat(np.arange(days), n)
    for kind in ("gbm", "rank", "mlp"):
        p = Model(kind).fit(X, y, day).predict(X)
        assert np.corrcoef(p, X[:, 0])[0, 1] > 0.5, kind
