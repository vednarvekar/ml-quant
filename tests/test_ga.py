import numpy as np

from mlq import ga


def test_values_and_show():
    f = {"a": np.array([[1.0, 2.0, 3.0]]), "b": np.array([[2.0, 0.0, 1.0]])}
    e = ("add", ("rank", "a"), ("div", "a", "b"))
    v = ga.values(e, f)
    np.testing.assert_allclose(v[0, [0, 2]], [0.5, 4.0])
    assert np.isnan(v[0, 1])                                   # protected division
    assert ga.show(e) == "(rank(a) + (a / b))"
    assert ga.size(e) == 6 and ga.depth(e) == 2


def test_weekly_ic_perfect_and_reverse():
    x = np.tile(np.arange(30.0), (5, 1))
    assert np.allclose(ga.weekly_ic(x, x), 1.0)
    assert np.allclose(ga.weekly_ic(x, -x), -1.0)


def test_evolve_finds_planted_signal():
    rng = np.random.default_rng(0)
    W, N = 120, 300
    F = {k: rng.normal(size=(W, N)) for k in ("a", "b", "c", "d")}
    y = F["b"] - F["c"] + rng.normal(size=(W, N))
    out = rng.random((W, N)) < 0.85                           # like the real data: most cells outside universe
    F = {k: np.where(out, np.nan, v) for k, v in F.items()}
    y = np.where(out, np.nan, y)
    old = ga.POP, ga.GENS
    ga.POP, ga.GENS = 60, 6
    try:
        ranked, cache = ga.evolve(F, y, list(F), seed=1)
    finally:
        ga.POP, ga.GENS = old
    assert cache[repr(ranked[0])] > 0.3
