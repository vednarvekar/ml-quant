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


SEC_FEATS = ("ret5_sec", "ret20_sec", "sec_mom20", "ret60_sec", "vol20_sec")   # v5 = v3 + these


def features(ctx, p, use_sec: bool = False):
    """Feature cube X (T,N,F): v3 (21 daily + beta/size regime + futures OI/basis + delivery %), plus the
    sector-relative features when use_sec (v5). Also the raw label and the top-100 universe mask M."""
    from mlq import fo_features as ff
    from mlq.ml_v2 import build_v2
    fo = ff.build(ctx)
    f, y_raw, _, M = build_v2(ctx, p, fo, use_mto=True, use_sec=use_sec)
    names = list(f)
    return np.stack([f[k] for k in names], axis=-1), y_raw, M, names


def get_model(X, yd, M, names, dates, retrain_days: int, prefix: str = "model"):
    """Load the newest saved model of this kind; retrain if none, older than retrain_days, or features changed."""
    tag = latest_model_tag(prefix)
    meta = json.loads((MODEL_DIR / f"{prefix}_{tag}.json").read_text()) if tag else None
    age = (len(dates) - 1 - next((k for k, d in enumerate(dates) if str(d) >= meta["trained_through"]),
                                 len(dates) - 1)) if meta else 10**9
    if age > retrain_days or meta["features"] != names:
        mdl, last = fit_from(X, yd, M)
        tag = str(dates[-1])
        save_model(mdl, names, dates[last], tag, prefix)
        print(f"retrained {prefix}, trained through {dates[last]}", flush=True)
    return load_model(tag, prefix)


def rank_avg(*scores: dict) -> dict:
    """Average of each model's rank (0..1) over the names every model scored (docs/24 blend)."""
    common = [s for s in scores[0] if all(s in sc and np.isfinite(sc[s]) for sc in scores)]
    if len(common) < 2:
        return {}
    out = np.zeros(len(common))
    for sc in scores:
        v = np.array([sc[s] for s in common])
        out += np.argsort(np.argsort(v)) / (len(common) - 1)
    return dict(zip(common, (out / len(scores)).tolist()))


def live_scores(ctx, p, fno: np.ndarray, retrain_days: int = 126):
    """Latest-day scores of every live model: {'gbm': v3, 'v5': v3+sector, 'blend': rank average of both}
    plus the v3 model's meta. Like the backtest, the blend ranks across the whole universe first and is
    restricted to tradable (fno) names afterwards."""
    X, yd, M, names = features(ctx, p, use_sec=True)
    keep = [j for j, n in enumerate(names) if n not in SEC_FEATS]
    names3, X3 = [names[j] for j in keep], X[..., keep]
    b3, meta3 = get_model(X3, yd, M, names3, ctx.dates, retrain_days, "model")
    b5, _ = get_model(X, yd, M, names, ctx.dates, retrain_days, "v5model")
    i, every = len(ctx.dates) - 1, np.ones(len(ctx.syms), bool)
    s3 = score_day(b3, X3[i], M[i], every, ctx.syms)
    s5 = score_day(b5, X[i], M[i], every, ctx.syms)
    blend = rank_avg(s3, s5)
    ok = {s for s, f in zip(ctx.syms, fno) if f}
    return {k: {s: v for s, v in sc.items() if s in ok} for k, sc in
            (("gbm", s3), ("v5", s5), ("blend", blend))}, meta3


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


def save_model(mdl, names, trained_through, tag: str, prefix: str = "model") -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    f = MODEL_DIR / f"{prefix}_{tag}.txt"
    mdl.booster_.save_model(str(f))
    (MODEL_DIR / f"{prefix}_{tag}.json").write_text(
        json.dumps({"features": names, "trained_through": str(trained_through), "hold": HOLD}))
    return f


def load_model(tag: str, prefix: str = "model"):
    f = MODEL_DIR / f"{prefix}_{tag}.txt"
    meta = json.loads((MODEL_DIR / f"{prefix}_{tag}.json").read_text())
    return Booster(model_file=str(f)), meta


def latest_model_tag(prefix: str = "model") -> str | None:
    fs = sorted(MODEL_DIR.glob(f"{prefix}_*.json"))
    return fs[-1].stem[len(prefix) + 1:] if fs else None


def score_day(booster, X_t: np.ndarray, M_t: np.ndarray, fno: np.ndarray, syms: list) -> dict:
    """Predict for every tradable (universe & F&O) symbol with at least one feature."""
    sel = M_t & fno & ~np.isnan(X_t).all(axis=1)
    if not sel.any():
        return {}
    pred = booster.predict(X_t[sel])
    return dict(zip([s for s, k in zip(syms, sel) if k], pred.tolist()))
