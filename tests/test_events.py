from datetime import date, timedelta

import numpy as np

from mlq import events


def _data(T=400, N=6, seed=0):
    rng = np.random.default_rng(seed)
    d0 = date(2020, 1, 1)
    dates = [d0 + timedelta(days=i) for i in range(T * 7 // 5 + 10) if (d0 + timedelta(days=i)).weekday() < 5][:T]
    C = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))
    V = rng.lognormal(10, 0.3, (T, N))
    idx = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, T)))
    return dates, C, V, idx


def test_quarter_windows():
    assert events.quarter_end_before(date(2024, 4, 15)) == date(2024, 3, 31)
    assert events.quarter_end_before(date(2024, 1, 1)) == date(2023, 12, 31)
    w = events.windows([date(2024, 4, 15), date(2024, 6, 15), date(2024, 7, 2)])
    assert w[0] > 0 and w[1] == -1 and w[2] > 0 and w[0] != w[2]


def test_detects_planted_results_day():
    dates, C, V, idx = _data()
    t = next(i for i, d in enumerate(dates) if d >= date(2020, 7, 20))   # inside the Jun-quarter window
    V[t, 2] *= 8
    C[t:, 2] *= 1.06                                                    # +6% jump on results day
    f = events.compute(dates, C, V, idx)
    assert f["ev_age"][t + 3, 2] == 3
    assert 0.03 < f["ev_ret"][t + 3, 2] < 0.10


def test_no_lookahead():
    """Features on day t must not change when later data is removed or altered."""
    dates, C, V, idx = _data(seed=1)
    for j in range(C.shape[1]):                                         # a few spikes everywhere
        for t in np.random.default_rng(j).choice(np.arange(80, 390), 6, replace=False):
            V[t, j] *= 6
    full = events.compute(dates, C, V, idx)
    for t in (120, 200, 333):
        cut = events.compute(dates[:t + 1], C[:t + 1], V[:t + 1], idx[:t + 1])
        for k in full:
            np.testing.assert_allclose(full[k][t], cut[k][t], equal_nan=True, err_msg=f"{k} day {t}")
