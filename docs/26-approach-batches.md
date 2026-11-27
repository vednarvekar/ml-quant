# 26 - Four approach batches (2026-11-28): the current v3 model is still the best

All judged by the fixed rule from doc 25: the average book over k = 5/10/15/20 (market-neutral
futures, Rs 5cr, rebalance 5, 5 start days), 2000x paired block bootstrap vs v3, PBO, cost stress.

## Batch 1 - portfolio construction (same v3 predictions; `mlq/book_lab.py`)
| variant | grid Sharpe 2013-now / 2022+ | costs % of capital/yr | P(better than base) |
|---|---|---|---|
| base (live) | 1.10 / 0.45 | 17.5% | - |
| keep while rank < 3k / 4k (fewer trades) | 1.01 / 0.37 ; 0.87 / 0.18 | 13.7% ; 10.9% | 5% ; 1% |
| score = 3-day / 10-day average | 0.68 / 0.04 ; 0.49 / -0.35 | 10.2% ; 6.6% | 0% |
| inverse-volatility weights | 1.13 / 0.52 | 18.3% | 70% / 83% (not proven) |
**Lesson:** the signal is short-lived. Trading less saves fees but loses more signal than it saves.

## Batch 2 - entry timing
Already tested in doc 19 (`mlq/exec_test.py`): the 09:15 open is the best fill; later fills give back
~0.25 Sharpe. Nothing to gain from timing.

## Batch 3 - global markets + FII positioning (v6; `mlq/macro_features.py`)
Nasdaq (lagged one US day), USD/INR, Brent, US VIX, FII index-futures net position, and per-stock
exposures (beta to US, beta to INR, FII change x beta). Rank IC 0.0635 / 0.0567 vs v3 0.0721 / 0.0579.
Grid Sharpe 0.82 / 0.06, P(better) 0%. **Fails.**

## Batch 4 - genetic formula search (`mlq/ga.py`)
Search 2013-2018, select on 2019-2021, 2022+ only reported. One formula kept:
`rank(deliv_pct) - ret5_rk + ret20 + mom12_1_rk + oi_x_ret5` (high delivery, short-term dip,
1- and 12-month momentum, OI building with the move).
Rank IC: search 0.062, select 0.046 (t 2.7), **2022+ 0.050 (t 4.9, never used to choose)**.
But as a traded book: grid Sharpe 0.31 / -0.01; blended with v3 0.55 / 0.26. **Fails.**
Why: its skill is spread across the middle of the ranking, not concentrated in the top/bottom names we
trade, and its short-term term flips every week (more turnover). Average IC is not tradable skill.

## Final comparison (grid, 5 candidates)
| | 2013-now | 2022+ | P(better than v3) | PBO |
|---|---|---|---|---|
| **v3 (live)** | **1.10** | **0.45** | - | |
| v3+v5 sector blend | 1.20 | 0.39 | 90% / 37% | 0.00 over this set |
| v6 macro | 0.82 | 0.06 | 0% | |
| GA formula | 0.31 | -0.01 | 0% | |
| v3 + GA | 0.55 | 0.26 | 0% | |

## Verdict after 12+ tried ideas
- v3 stays live. Its edge is real (stable rank IC, strong 2024-26 per doc 23/health report) but thin
  after costs: at 10 bp slippage the 2022+ grid Sharpe is ~0.
- More variants on the same price/volume data are not paying. What would change the picture:
  1. **Cheaper execution per trade** (limit orders at the open auction, a lower-fee plan): the one
     lever every test agrees on. Needs live quote data to measure fill rates.
  2. **Genuinely new information**: reported fundamentals and results dates with history (paid feed),
     or corporate-announcement text, which the price data does not contain.
  3. **A GA whose fitness is the traded top/bottom spread net of turnover**, not average IC
     (batch 4's failure mode), searched and selected with the same split.
