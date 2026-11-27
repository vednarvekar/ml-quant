"""Pass/fail gate: does a NEW model's predictions beat the CURRENT one, on the same data?

Both inputs are walk-forward prediction files (each day scored by a model trained only on earlier
days). We compare, per period (2013-2021 holdout and 2022+ recent):
  1. weekly rank IC (how well the ranking matches the next 5-day relative return) and the paired
     t-stat of (new - base): the cleanest test of "is the new ranking better?"
  2. the market-neutral L/S book (Rs 5cr, k=10, rebalance 5, 5 start phases), Sharpe after costs.
PASS = paired IC t > 2 on the holdout AND IC not worse on 2022+ AND L/S Sharpe up in both periods.

uv run python -m mlq.gate data/clean/ml_v3_bf_pred_raw.npy data/clean/ml_v4_bf_pred_raw.npy
"""
import sys

import numpy as np
from scipy.stats import spearmanr

from mlq import fo_features as ff
from mlq.backtest import panel
from mlq.baselines import load_prices
from mlq.compare_ls import ls_weights
from mlq.evaluate import idx_returns, run_phases
from mlq.futures_bt import simulate_futures
from mlq.swing import make_ctx, week_end_idx

PERIODS = (("2013-2021", "2013-01-01", "2021-12-31"), ("2022+", "2022-01-01", "2099-12-31"))


def load(pf, T, N):
    x = np.load(pf)
    if x.shape[0] < T:
        x = np.vstack([x, np.full((T - x.shape[0], N), np.nan)])
    return x[:T]


def main(base_f, new_f):
    p = load_prices()
    ctx = make_ctx()
    T, N = ctx.close.shape
    _, _, O = panel(p, "open")
    y = np.full((T, N), np.nan)
    y[:-6] = O[6:] / O[1:-5] - 1                                 # open[t+1] -> open[t+6]
    preds = {"base": load(base_f, T, N), "new": load(new_f, T, N)}
    iso = [d.isoformat() for d in ctx.dates]
    weeks = week_end_idx(ctx.dates)

    fo = ff.build(ctx)
    ox, cx, _ = ff.exdiv_prices(ctx)
    member = fo["member"]
    lots = ff.ffill_lots(np.where(member, fo["lot_hist"], np.nan))
    flags = fo["roll_flags"]
    verdict = {}
    for name, a, b in PERIODS:
        i0 = next(i for i, d in enumerate(iso) if d >= a)
        i1 = max(i for i, d in enumerate(iso) if d <= b) + 1
        # 1. paired weekly IC on names both models scored
        ics = {"base": [], "new": []}
        for t in weeks:
            if not (i0 <= t < i1 - 6):
                continue
            ok = np.isfinite(preds["base"][t]) & np.isfinite(preds["new"][t]) & np.isfinite(y[t])
            if ok.sum() < 20:
                continue
            for k in ics:
                ics[k].append(spearmanr(preds[k][t][ok], y[t][ok])[0])
        ib, inew = np.array(ics["base"]), np.array(ics["new"])
        d = inew - ib
        tdiff = d.mean() / d.std(ddof=1) * np.sqrt(len(d))
        # 2. market-neutral book
        fac = {k: v[i0:i1] for k, v in idx_returns(ctx.dates).items()}
        sl = slice(i0 - 1, i1)

        def run(W):
            e = simulate_futures(ox[sl], cx[sl], W[sl], ctx.dates[sl], lots[sl], capital=50_000_000,
                                 roll_flags=flags[sl]).equity
            return e[1:] / e[:-1] - 1

        sh = {}
        for k, pr in preds.items():
            s = np.where(member & np.isfinite(pr), pr, np.nan)
            sh[k] = run_phases(f"{k} {name}", lambda ph, s=s: run(ls_weights(s, i0 - ph, 5, 10, 20)),
                               list(range(5)), fac).summary()
        print(f"\n== {name}  ({len(d)} weeks)")
        print(f"  rank IC   base {ib.mean():.4f} (t {ib.mean() / ib.std(ddof=1) * np.sqrt(len(ib)):.2f})"
              f"   new {inew.mean():.4f} (t {inew.mean() / inew.std(ddof=1) * np.sqrt(len(inew)):.2f})"
              f"   new-base {d.mean():+.4f}, paired t {tdiff:.2f}")
        for k in sh:
            print(f"  L/S {k:<5} {sh[k]}")
        verdict[name] = (tdiff, d.mean(), sh["new"]["sharpe_mean"] - sh["base"]["sharpe_mean"])
    h, r = verdict["2013-2021"], verdict["2022+"]
    ok = h[0] > 2 and r[1] >= 0 and h[2] > 0 and r[2] > 0
    print(f"\nGATE: {'PASS' if ok else 'FAIL'}  (holdout paired IC t {h[0]:.2f} > 2; 2022+ IC change "
          f"{r[1]:+.4f} >= 0; Sharpe change {h[2]:+.2f} / {r[2]:+.2f} > 0)")
    return ok


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
