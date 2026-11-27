import numpy as np

from mlq.robust import block_bootstrap, pbo


def test_pbo_low_when_one_candidate_is_truly_better():
    rng = np.random.default_rng(0)
    R = rng.normal(0, 0.01, (3000, 5))
    R[:, 2] += 0.002
    p, picks = pbo(R)
    assert p < 0.1 and picks.argmax() == 2


def test_pbo_near_half_for_pure_noise():
    rng = np.random.default_rng(1)
    p, _ = pbo(rng.normal(0, 0.01, (3000, 8)))
    assert 0.25 < p < 0.75


def test_bootstrap_detects_better_strategy():
    rng = np.random.default_rng(2)
    common = rng.normal(0, 0.01, 3000)
    a, b = common + 0.001 + rng.normal(0, 0.003, 3000), common + rng.normal(0, 0.003, 3000)
    pr, lo, hi = block_bootstrap(a, b, n_rep=300)
    assert pr > 0.95 and lo > 0
