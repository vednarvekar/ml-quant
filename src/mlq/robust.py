"""Robustness lab: the strongest evidence we can get WITHOUT waiting for new days.

For every candidate prediction file (walk-forward, so each day was scored by a model trained only
on earlier days) we simulate the same market-neutral book (Rs 5cr, k=10, rebalance 5, futures,
lots, roll, fees; returns averaged over the 5 possible start days) on 2013-01 -> today, then:

1. Overfitting check (PBO, Bailey & Lopez de Prado CSCV): cut the timeline into 16 blocks; for every
   way of picking 8 blocks as "past" (12,870 ways), pick the candidate that looked best there and see
   where it ranks on the other 8. PBO = how often the "winner" ends up in the bottom half.
   < 0.2 good, ~0.5 = choosing by backtest is a coin flip.
2. Paired block bootstrap vs the live model (v3): resample 20-day chunks of history 2000 times
   (both strategies on the same chunks). P(better) = share of resamples where the candidate's Sharpe
   beats v3's, plus a 90% range for the Sharpe difference. Full period and 2022+.
3. Cost stress: Sharpe with slippage 5 / 10 / 15 bps per trade (real fills can be worse).

uv run python -m mlq.robust name=file.npy [name=file.npy ...]
"""
import sys
from itertools import combinations

import numpy as np

from mlq import fo_features as ff
from mlq.compare_ls import ls_weights
from mlq.futures_bt import simulate_futures
from mlq.swing import make_ctx

START = "2013-01-01"
ANN = np.sqrt(252)


def sharpe(r):
    r = r[np.isfinite(r)]
    sd = r.std(ddof=1)
    return float(r.mean() / sd * ANN) if sd > 0 else 0.0


def pbo(R: np.ndarray, n_blocks: int = 16) -> tuple[float, np.ndarray]:
    """R (T, K) daily returns of K candidates. Returns (PBO, how often each candidate was the IS pick)."""
    T, K = R.shape
    edges = np.linspace(0, T, n_blocks + 1).astype(int)
    blocks = [np.arange(edges[i], edges[i + 1]) for i in range(n_blocks)]
    # per-block sums let us get Sharpe of any block set fast: need mean and var -> sum, sum of squares
    s1 = np.array([R[b].sum(0) for b in blocks])
    s2 = np.array([(R[b] ** 2).sum(0) for b in blocks])
    n = np.array([len(b) for b in blocks])
    below, picks = 0, np.zeros(K)
    combos = list(combinations(range(n_blocks), n_blocks // 2))
    for c in combos:
        m = np.zeros(n_blocks, bool)
        m[list(c)] = True

        def sr(mask):
            N = n[mask].sum()
            mu = s1[mask].sum(0) / N
            var = s2[mask].sum(0) / N - mu ** 2
            return mu / np.sqrt(np.maximum(var, 1e-18))
        is_sr, oos_sr = sr(m), sr(~m)
        best = int(np.argmax(is_sr))
        picks[best] += 1
        rank = (oos_sr < oos_sr[best]).sum() / (K - 1)      # 0 = worst OOS, 1 = best OOS
        below += rank < 0.5
    return below / len(combos), picks / len(combos)


def block_bootstrap(a, b, n_rep=2000, block=20, seed=0):
    """P(Sharpe(a) > Sharpe(b)) and 90% range of the difference, same resampled chunks for both."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    T = len(a)
    rng = np.random.default_rng(seed)
    nb = T // block + 1
    d = np.empty(n_rep)
    for k in range(n_rep):
        st = rng.integers(0, T - block, nb)
        idx = (st[:, None] + np.arange(block)).ravel()[:T]
        d[k] = sharpe(a[idx]) - sharpe(b[idx])
    return float((d > 0).mean()), float(np.percentile(d, 5)), float(np.percentile(d, 95))


def main(args):
    sens = "--sens" in args
    cands = dict(a.split("=", 1) for a in args if "=" in a)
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

    def book(pred, slip=5.0, k=10, R=5):
        s = np.where(member & np.isfinite(pred), pred, np.nan)
        rs = []
        for ph in range(0, R, max(1, R // 5)):
            W = ls_weights(s, i0 - ph, R, k, 2 * k)
            e = simulate_futures(ox[sl], cx[sl], W[sl], ctx.dates[sl], lots[sl], capital=50_000_000,
                                 roll_flags=flags[sl], slippage_bps=slip).equity
            rs.append(e[1:] / e[:-1] - 1)
        return np.mean(rs, axis=0)

    if "--grid" in args:                      # score every candidate on the average of k = 5/10/15/20 books
        one = book

        def book(pred, slip=5.0, k=None, R=5):            # noqa: F811
            return np.mean([one(pred, slip, kk, R) for kk in (5, 10, 15, 20)], axis=0)
        print("GRID MODE: every number below is the average book over k = 5, 10, 15, 20", flush=True)

    R, names = [], list(cands)
    for nm in names:
        x = np.load(cands[nm])
        if x.shape[0] < T:
            x = np.vstack([x, np.full((T - x.shape[0], N), np.nan)])
        R.append(book(x[:T]))
        print(f"simulated {nm}: Sharpe {sharpe(R[-1]):.2f} (2022+ {sharpe(R[-1][i22:]):.2f})", flush=True)
    R = np.array(R).T
    p, picks = pbo(np.nan_to_num(R))
    print(f"\n1. OVERFITTING CHECK (PBO): {p:.2f}   (<0.2 good, 0.5 = coin flip)")
    for nm, f in zip(names, picks):
        print(f"   looked best in the 'past' half {f:.0%} of the time: {nm}")
    base = names.index("v3") if "v3" in names else 0
    print(f"\n2. BOOTSTRAP vs {names[base]} (P = chance the candidate is truly better)")
    for j, nm in enumerate(names):
        if j == base:
            continue
        pf, lo, hi = block_bootstrap(R[:, j], R[:, base])
        pr, lo2, hi2 = block_bootstrap(R[i22:, j], R[i22:, base])
        print(f"   {nm:<8} 2013-now P={pf:.0%} diff [{lo:+.2f},{hi:+.2f}]   2022+ P={pr:.0%} diff [{lo2:+.2f},{hi2:+.2f}]")
    print("\n3. COST STRESS (Sharpe 2013-now / 2022+), slippage per trade")
    for nm in names:
        x = np.load(cands[nm])
        if x.shape[0] < T:
            x = np.vstack([x, np.full((T - x.shape[0], N), np.nan)])
        row = []
        for slip in (5.0, 10.0, 15.0):
            r = R[:, names.index(nm)] if slip == 5.0 else book(x[:T], slip)
            row.append(f"{slip:.0f}bp {sharpe(r):.2f}/{sharpe(r[i22:]):.2f}")
        print(f"   {nm:<8} " + "   ".join(row), flush=True)
    if sens:
        print("\n4. SETTINGS STRESS (Sharpe 2013-now / 2022+): does the ranking win whatever book we build?")
        for k, R in ((5, 5), (15, 5), (20, 5), (10, 10)):
            row = []
            for nm in names:
                x = np.load(cands[nm])
                if x.shape[0] < T:
                    x = np.vstack([x, np.full((T - x.shape[0], N), np.nan)])
                r = book(x[:T], k=k, R=R)
                row.append(f"{nm} {sharpe(r):.2f}/{sharpe(r[i22:]):.2f}")
            print(f"   k={k:<2} rebalance {R:<2}: " + "   ".join(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
