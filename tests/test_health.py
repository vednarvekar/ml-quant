from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np

from mlq.paper import health


def test_live_ic_grades_saved_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(health, "SCORES", tmp_path)
    T, N = 12, 30
    dates = [date(2026, 1, 1) + timedelta(days=i) for i in range(T)]
    syms = [f"S{j}" for j in range(N)]
    O = np.ones((T, N))
    O[7] = 1 + np.arange(N) / 100                       # open t+6 for t=1: higher j -> higher return
    ctx = SimpleNamespace(dates=dates, syms=syms)
    health.save_scores(str(dates[1]), {"gbm": {s: j for j, s in enumerate(syms)},
                                       "mlp": {s: -j for j, s in enumerate(syms)}})
    health.save_scores(str(dates[10]), {"gbm": {s: j for j, s in enumerate(syms)}})   # outcome unknown yet
    out = health.live_ic(ctx, O)
    assert out["gbm"] == [(str(dates[1]), 1.0)]
    assert out["mlp"][0][1] == -1.0


def test_labels():
    assert health.label(0.06) == "good" and health.label(0.01) == "weak" and health.label(-0.01) == "WRONG WAY"
