"""Book lab: same model predictions (v3, walk-forward), different ways to turn them into trades.

Scoring rule for every variant (fixed in advance, docs/25): market-neutral futures book, Rs 5cr,
rebalance every 5 days, 5 start days averaged, run at k = 5, 10, 15, 20 names per side; the
"grid book" = average daily return of those 4 runs. Reported: Sharpe 2013-now / 2022+, costs per
year, and P(better than base) from a 2000x paired 20-day block bootstrap of the grid books.

Variants
  base      equal weights, keep a holding while rank < 2k (the live rule)
  keep3/4   keep while rank < 3k / 4k          -> fewer trades
  ema3/10   score = average of the last 3 / 10 days' scores (causal) -> steadier picks
  invvol    weight each name by 1/(20-day volatility) within its side -> calmer names get more
  ema3+keep3 combination

uv run python -m mlq.book_lab [pred.npy]
"""
import sys

import numpy as np

from mlq import fo_features as ff
from mlq import ml_swing as ms
from mlq.config import DATA
from mlq.futures_bt import simulate_futures
from mlq.robust import block_bootstrap, sharpe
from mlq.swing import make_ctx

KS = (5, 10, 15, 20)
START = "2013-01-01"


def ema_scores(pred: np.ndarray, n: int) -> np.ndarray:
    """Mean of the last n days' cross-sectional ranks (NaN-aware). Uses only today and earlier."""
    from mlq.blend import day_rank
    r = day_rank(pred)
    out = np.full_like(r, np.nan)
    for t in range(len(r)):
        w = r[max(0, t - n + 1):t + 1]
        cnt = np.isfinite(w).sum(0)
        out[t] = np.where(np.isfinite(r[t]) & (cnt > 0), np.nansum(w, 0) / np.maximum(cnt, 1), np.nan)
    return out


def weights(score, first, R, k, keep, vol=None):
    """Long top-k / short bottom-k with hysteresis; equal or inverse-vol weights per side (0.5 each)."""
    T, N = score.shape
    W = np.zeros((T, N))
    cur, since, longs, shorts = np.zeros(N), 10**9, [], []
    for t in range(max(first - 1, 0), T):
        since += 1
        s = score[t]
        if since >= R and np.isfinite(s).sum() >= 4 * k:
            since = 0
            order = [j for j in np.argsort(-np.where(np.isfinite(s), s, -np.inf)) if np.isfinite(s[j])]
            rank = {j: r for r, j in enumerate(order)}
            n = len(order)
            kl = sorted((j for j in longs if rank.get(j, 10**9) < keep), key=rank.get)[:k]
            L = kl + [j for j in order if j not in kl][:k - len(kl)]
            ks = sorted((j for j in shorts if rank.get(j, -1) >= n - keep and j not in L), key=lambda j: -rank[j])[:k]
            S = ks + [j for j in reversed(order) if j not in ks and j not in L][:k - len(ks)]
            longs, shorts = L, S
            cur = np.zeros(N)
            for side, sign in ((L, 1), (S, -1)):
                if vol is None:
                    w = np.ones(len(side))
                else:
                    v = vol[t, side]
                    w = 1 / np.where(np.isfinite(v) & (v > 0), v, np.nanmedian(v))
                cur[side] = sign * 0.5 * w / w.sum()
        W[t] = cur
    return W


def main(pred_file):
    ctx = make_ctx()
    T, N = ctx.close.shape
    fo = ff.build(ctx)
    ox, cx, _ = ff.exdiv_prices(ctx)
    member = fo["member"]
    lots = ff.ffill_lots(np.where(member, fo["lot_hist"], np.nan))
    flags = fo["roll_flags"]
    iso = [d.isoformat() for d in ctx.dates]
    i0 = next(i for i, d in enumerate(iso) if d >= START)
    i22 = next(i for i, d in enumerate(iso) if d >= "2022-01-01") - i0
    sl = slice(i0 - 1, T)
    yrs = (T - i0) / 252
    pred = np.load(pred_file)
    if pred.shape[0] < T:
        pred = np.vstack([pred, np.full((T - pred.shape[0], N), np.nan)])
    pred = np.where(member & np.isfinite(pred[:T]), pred[:T], np.nan)
    vol = ms.roll_std(ctx.close / ms.shift(ctx.close, 1) - 1, 20)
    e3, e10 = ema_scores(pred, 3), ema_scores(pred, 10)
    variants = {
        "base": dict(score=pred, kk=2), "keep3": dict(score=pred, kk=3), "keep4": dict(score=pred, kk=4),
        "ema3": dict(score=e3, kk=2), "ema10": dict(score=e10, kk=2), "invvol": dict(score=pred, kk=2, vol=vol),
        "ema3+keep3": dict(score=e3, kk=3),
    }
    grid = {}
    for name, v in variants.items():
        runs, cost = [], 0.0
        for k in KS:
            rs = []
            for ph in range(5):
                W = weights(v["score"], i0 - ph, 5, k, v["kk"] * k, v.get("vol"))
                res = simulate_futures(ox[sl], cx[sl], W[sl], ctx.dates[sl], lots[sl], capital=50_000_000,
                                       roll_flags=flags[sl])
                rs.append(res.equity[1:] / res.equity[:-1] - 1)
                cost += (res.fees + res.slippage) / 50_000_000 / yrs / (5 * len(KS))
            runs.append(np.mean(rs, axis=0))
        g = np.mean(runs, axis=0)
        grid[name] = g
        per_k = "  ".join(f"k{k} {sharpe(r):.2f}/{sharpe(r[i22:]):.2f}" for k, r in zip(KS, runs))
        print(f"{name:<11} grid {sharpe(g):.2f}/{sharpe(g[i22:]):.2f}  costs {cost:.1%}/yr   [{per_k}]", flush=True)
    print("\nP(better than base), grid books, 2013-now / 2022+:")
    for name, g in grid.items():
        if name == "base":
            continue
        a = block_bootstrap(g, grid["base"])
        b = block_bootstrap(g[i22:], grid["base"][i22:])
        print(f"  {name:<11} {a[0]:.0%} [{a[1]:+.2f},{a[2]:+.2f}]   {b[0]:.0%} [{b[1]:+.2f},{b[2]:+.2f}]")
    np.save(DATA / "clean" / "book_lab_grid.npy", np.array([grid[n] for n in variants]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(DATA / "clean" / "ml_v3_bf_pred_raw.npy"))
