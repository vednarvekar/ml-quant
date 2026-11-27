"""Blend walk-forward prediction files: average of each model's daily cross-sectional rank (0..1).

Ranks (not raw scores) so models with different scales count equally. Every input is already
walk-forward, so the blend is too.

uv run python -m mlq.blend out.npy pred1.npy pred2.npy [...]
"""
import sys

import numpy as np


def day_rank(x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    r = np.argsort(np.argsort(np.where(ok, x, np.inf), axis=1), axis=1).astype(float)
    n = ok.sum(axis=1, keepdims=True)
    out = r / np.maximum(n - 1, 1)
    out[~ok] = np.nan
    return out


def blend(preds: list[np.ndarray]) -> np.ndarray:
    T = min(p.shape[0] for p in preds)
    R = np.stack([day_rank(p[:T]) for p in preds])
    both = np.isfinite(R).all(axis=0)
    return np.where(both, R.mean(axis=0), np.nan)


if __name__ == "__main__":
    out, files = sys.argv[1], sys.argv[2:]
    np.save(out, blend([np.load(f) for f in files]))
    print("saved", out)
