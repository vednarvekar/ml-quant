# 22 - Sector features (model v5) and v3+v5 blend: both FAIL the gate (small, unproven gains)

Date: 2026-11-27. Code: `mlq/sectors.py`, `mlq/blend.py`, train `MLQ_BACKFILL=1 python -m mlq.ml_v2 v5`.

## What
- Sector per stock from NSE index lists (Total Market, Nifty 500, Microcap 250; 22 industries).
  Stocks not in today's lists get a statistical sector each month: the sector whose average return
  they correlated with most over the previous 250 days (>= 0.3, past data only).
  Coverage of top-100 members: 78% (2013), 84% (2016), 91% (2019), 96% (2022), 100% (2025).
- v5 = v3 + `ret5_sec, ret20_sec, ret60_sec` (stock vs its sector), `sec_mom20` (sector vs Nifty),
  `vol20_sec`. `sec_mom20` became the 4th most used feature.
- Blend = average of v3 and v5 daily ranks.

## Results (same data and settings as doc 21)
| | v3 (live) | v5 sector | blend v3+v5 |
|---|---|---|---|
| Rank IC 2013-2021 (paired t vs v3) | 0.0721 | 0.0691 (-0.75) | 0.0733 (+0.56) |
| Rank IC 2022+ (paired t vs v3) | 0.0579 | 0.0608 (+0.50) | 0.0610 (+1.10) |
| L/S Sharpe 2013-2021 | 1.22 | 1.26 | **1.35** |
| L/S Sharpe 2022+ [min-max over start days] | 0.44 [0.26-0.73] | 0.58 [0.20-0.97] | 0.46 [0.08-0.83] |
| Worst drawdown 2022+ | -18.6% | -14.5% | -14.9% |

## Reading
- Both are a little better almost everywhere (smaller drawdowns, steadier IC), but no gain is
  large enough to rule out luck (paired IC t well below 2). Live stays on v3.
- The 2022+ Sharpe range across start days (0.08 to 0.97) shows how much of any single number is
  luck of timing. Judge on rank IC, not on one Sharpe.
- Trials so far this round: v4, v5, blend (3). Every extra try raises the luck bar (doc 19).
- Keep `ml_v5_bf_pred_raw.npy` as a blend ingredient for step B (ranking objective + small NN).
