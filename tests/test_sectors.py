import numpy as np

from mlq import sectors


def test_sector_rel_demeans_within_sector():
    x = np.array([[1.0, 3.0, 10.0, 20.0, 30.0, 5.0]])
    S = np.array([[0, 0, 1, 1, 1, -1]])
    M = np.ones_like(S, bool)
    rel, mu = sectors.sector_rel(x, S, M, min_n=2)
    np.testing.assert_allclose(rel[0, :5], [-1, 1, -10, 0, 10])
    np.testing.assert_allclose(mu[0, :5], [2, 2, 20, 20, 20])
    assert np.isnan(rel[0, 5])                      # unknown sector


def test_sector_rel_needs_min_members():
    x = np.array([[1.0, 3.0, 10.0]])
    S = np.array([[0, 0, 1]])
    rel, _ = sectors.sector_rel(x, S, np.ones_like(S, bool), min_n=2)
    assert np.isfinite(rel[0, :2]).all() and np.isnan(rel[0, 2])
