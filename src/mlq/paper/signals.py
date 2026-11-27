"""Signal generation for paper trading: same features, model and selection rules as the backtest.

Selection = top-k by predicted relative 5-day return among F&O names in the point-in-time universe,
with hysteresis (a current holding is kept while its rank is within `keep`). Equal weights.
"""
import json
from pathlib import Path

import numpy as np
from lightgbm import Booster

from mlq.config import DATA
from mlq.ml_swing import HOLD, build, make_model

MODEL_DIR = DATA / "paper"


def select_names(score: dict, held: set, k: int, keep: int) -> list:
    """score: sym -> predicted value (NaN ignored). Returns <= k symbols (hysteresis)."""
    ranked = [s for s, v in sorted(score.items(), key=lambda kv: -kv[1]) if np.isfinite(v)]
    if len(ranked) < k:
        return []
    rank = {s: i for i, s in enumerate(ranked)}
    chosen = sorted((s for s in held if rank.get(s, 10**9) < keep), key=lambda s: rank[s])[:k]
    chosen += [s for s in ranked if s not in chosen][:k - len(chosen)]
    return chosen


def select_ls(score: dict, held_long: set, held_short: set, k: int, keep: int):
    """Market-neutral book: top-k longs and bottom-k shorts with hysteresis on both sides.
    Returns (longs, shorts); both empty if there are too few scored names."""
    ranked = [s for s, v in sorted(score.items(), key=lambda kv: -kv[1]) if np.isfinite(v)]
    n = len(ranked)
    if n < 4 * k:
        return [], []
    rank = {s: i for i, s in enumerate(ranked)}
    keep_l = sorted((s for s in held_long if rank.get(s, 10**9) < keep), key=lambda s: rank[s])[:k]
    longs = keep_l + [s for s in ranked if s not in keep_l][:k - len(keep_l)]
    keep_s = sorted((s for s in held_short if rank.get(s, -1) >= n - keep and s not in longs),
                    key=lambda s: -rank[s])[:k]
    shorts = keep_s + [s for s in reversed(ranked) if s not in keep_s and s not in longs][:k - len(keep_s)]
    return longs, shorts


def weights_ls(longs: list, shorts: list) -> dict:
    k = max(len(longs), 1)
    return {**{s: 0.5 / k for s in longs}, **{s: -0.5 / k for s in shorts}}


def weights_for(names: list) -> dict:
    return {s: 1.0 / len(names) for s in names} if names else {}


def features(ctx, p):
    """Model v3 feature cube X (T,N,F) (21 daily + beta/size regime + futures OI/basis + delivery %),
    raw label, and the top-100 point-in-time universe mask M."""
    from mlq import fo_features as ff
    from mlq.ml_v2 import build_v2
    fo = ff.build(ctx)
    f, y_raw, _, M = build_v2(ctx, p, fo, use_mto=True)
    names = list(f)
    return np.stack([f[k] for k in names], axis=-1), y_raw, M, names


def fit_from(X, yd, M, embargo: int = 5):
    """Fit on every day whose label (open[t+1] -> open[t+1+HOLD]) is already known, minus embargo.
    Returns (model, index of the last training day)."""
    last = X.shape[0] - 2 - HOLD - embargo
    m = M[:last + 1] & ~np.isnan(yd[:last + 1])
    Xtr, ytr = X[:last + 1][m], yd[:last + 1][m]
    ok = ~np.isnan(Xtr).all(axis=1)
    mdl = make_model()
    mdl.fit(Xtr[ok], ytr[ok])
    return mdl, last


def mlp_model(X, yd, M, names, retrain_days: int):
    """Shadow scorer (docs/23): small neural net on daily feature ranks. Retrained as often as the live
    model; pickled next to it. Returns (model, rank-transformed X) for scoring with score_day."""
    import pickle

    from mlq.models import Model, rank_features
    R = rank_features(X)
    T = X.shape[0]
    fs = sorted(MODEL_DIR.glob("mlp_*.json"))
    meta = json.loads(fs[-1].read_text()) if fs else None
    fresh = meta and meta["features"] == names and meta["T_trained"] >= T - retrain_days
    if fresh:
        mdl = pickle.loads((MODEL_DIR / f"mlp_{meta['tag']}.pkl").read_bytes())
    else:
        last = T - 2 - HOLD - 5
        m = M[:last + 1] & ~np.isnan(yd[:last + 1])
        days = np.broadcast_to(np.arange(last + 1)[:, None], m.shape)[m]
        mdl = Model("mlp").fit(R[:last + 1][m], yd[:last + 1][m], days)
        tag = f"{T}"
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        (MODEL_DIR / f"mlp_{tag}.pkl").write_bytes(pickle.dumps(mdl))
        (MODEL_DIR / f"mlp_{tag}.json").write_text(json.dumps({"features": names, "T_trained": T, "tag": tag}))
        print(f"retrained shadow MLP on {int(m.sum())} rows", flush=True)
    return mdl, R


def save_model(mdl, names, trained_through, tag: str) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    f = MODEL_DIR / f"model_{tag}.txt"
    mdl.booster_.save_model(str(f))
    (MODEL_DIR / f"model_{tag}.json").write_text(
        json.dumps({"features": names, "trained_through": str(trained_through), "hold": HOLD}))
    return f


def load_model(tag: str):
    f = MODEL_DIR / f"model_{tag}.txt"
    meta = json.loads((MODEL_DIR / f"model_{tag}.json").read_text())
    return Booster(model_file=str(f)), meta


def latest_model_tag() -> str | None:
    fs = sorted(MODEL_DIR.glob("model_*.json"))
    return fs[-1].stem.replace("model_", "") if fs else None


def score_day(booster, X_t: np.ndarray, M_t: np.ndarray, fno: np.ndarray, syms: list) -> dict:
    """Predict for every tradable (universe & F&O) symbol with at least one feature."""
    sel = M_t & fno & ~np.isnan(X_t).all(axis=1)
    if not sel.any():
        return {}
    pred = booster.predict(X_t[sel])
    return dict(zip([s for s, k in zip(syms, sel) if k], pred.tolist()))
