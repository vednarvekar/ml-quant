# 27 - Experiment log: every approach tried, how it was tested, exact results

One page for everything tried so far (2026-11-09 -> 2026-11-28). Details and code are in the doc
named in each row. Nothing here is real-money evidence; all of it is historical simulation.

## How to read the numbers
| Term | Plain meaning | Good value |
|---|---|---|
| **Rank IC** | How well the model's ranking of shares matched what actually happened over the next 5 days (-1 to +1) | > 0.05 good, 0.02-0.05 weak, < 0 wrong way |
| **t** | How sure we are the number is not luck | > 2 = probably real |
| **Sharpe** | Profit per unit of up-and-down risk, per year, after fees | < 0 loses, 0.5 ~ index fund, 1.0 good, 2.0+ rare |
| **Max DD** | Worst fall from a peak | smaller is better |
| **P(better)** | Share of 2000 reshuffled histories where the idea beat the live model | > 95% convincing |
| **PBO** | Chance that "the best backtest" is just lucky | < 0.2 safe, 0.5 = coin flip |
| **Holdout 2013-2021** | Years never used to choose any setting | the fairest test |
| **2022+** | The recent market (settings were picked here first, so less clean) | |

Unless stated otherwise the traded book is: market-neutral stock futures, Rs 5 crore, long the top-k
and short the bottom-k ranked F&O stocks, rebalance every 5 trading days, whole lots, margin, monthly
roll, fees and 5 bp slippage, results averaged over the 5 possible start days.

## Part 1 - Baselines and first models (docs 16, 17)
| # | Approach | How it was tested | Exact result | Verdict |
|---|---|---|---|---|
| 1 | Simple factor rules (equal weight, trend, momentum 12-1, low-vol, reversal, combos) | Daily engine, monthly rebalance, 2022-2026 | Sharpe 0.16-0.71; best: long/short momentum 0.71, combo 0.66, EW top-100 0.64; Nifty 0.60 | Nothing statistically convincing |
| 2 | Intraday rules (opening range breakout, gap fade, 30-min momentum, VWAP fade; 14 variants) | 5-min engine, 40 liquid names, 2022-2026, MIS | Gross +6 to +9 bp/trade, net **-7 to -21 bp/trade**, Sharpe -0.7 to -7.6 | **Fail**: costs ~16 bp > edge |
| 3 | Intraday ML trade ranking (LightGBM, features known at 09:45) | Walk-forward every 63 days | Rank IC 0.038 (t 7.5); gross +7.6 bp/trade at k=1; Sharpe -0.7 at 5 bp slippage, +0.12 at 1 bp | **Fail** at retail costs |
| 4 | Swing ML ranking v1 (LightGBM, 21 daily features) | Walk-forward, retrain every 126 days | Rank IC 0.039 (t 4.3) in 2022+; long-only top-20 Sharpe 0.73-0.82; L/S -0.02 | Real skill, eaten by turnover |
| 5 | Turnover cuts on v1 (hysteresis, 20-day rebalance, trend gate; 24 variants) | Same window | Sharpe 0.90-1.00, turnover 59x -> 19x/yr | Helped, but differences < 0.15 are noise |
| 6 | Same portfolios as stock futures (lower STT) | Lot-aware futures engine | Sharpe 1.15-1.36 before lot sizes; after a look-ahead fix and real lots: 0.67-1.17 | Edge survives lots; needs big capital |

## Part 2 - Audit fixes, model v2/v3, holdout (docs 18, 19, 20)
| # | Approach | How it was tested | Exact result | Verdict |
|---|---|---|---|---|
| 7 | v2: top-100 universe + futures OI/basis features | Bias-free futures test 2022-2026 | Rank IC 0.045 (t 4.2); L/S Sharpe 0.09 | Weak |
| 8 | **v3: v2 + delivery %** (the live model) | Same | Rank IC **0.058 (t 5.5)**; L/S k=10 Sharpe **0.70**, alpha t 1.66; long-only Rs 1cr 0.88 vs Midcap index 0.91 | Best so far; long-only does not beat index |
| 9 | Longer labels (10, 20 days) | Same | IC 0.041 (10d), 0.020 (20d); 20-day L/S Sharpe -0.3 to -0.5 | **Fail**: signal lives at 5 days |
| 10 | Realistic fills (5-minute data instead of the 09:15 open) | `exec_test`, 2022+ | L/S Sharpe 0.70 -> 0.47 when filled at 10:00 | Open fill is best; expect ~0.45 live |
| 11 | Holdout 2013-2021 with v3 (frozen) | Walk-forward, 9 unseen years | L/S Sharpe 0.76 (t 2.67); after filling missing delisted stocks: **1.22 (alpha t 4.38)**; random L/S -1.06 | Real historical edge |
| 12 | Same model on 2022+ with full coverage | Same | Sharpe 0.42, alpha t 1.29 | Edge much weaker recently |

## Part 3 - Upgrade attempts, 2026-11-27/28 (docs 21-26)
All compared to v3 retrained on the same data. Pass/fail gate (`mlq/gate.py`): paired IC t > 2 on
the holdout, IC not worse since 2022, Sharpe up in both periods.

| # | Approach | How it was built | Exact result (vs v3) | Verdict |
|---|---|---|---|---|
| 13 | **Results-day drift (v4)** | Results day = biggest volume spike (>= 2.5x) inside the SEBI results window; 7 features (surprise move, its size in volatility units, days since, drift since) | IC 0.0713 vs 0.0721 holdout (paired t -0.36), 0.0617 vs 0.0579 2022+; Sharpe 1.06 vs 1.22 / 0.43 vs 0.44. Standalone surprise IC +0.02-0.03 (t < 2), no growth at 20-40 days | **Fail** (doc 21) |
| 14 | Upstox fundamentals API | Probed with read-only token | Only the last 4 quarters available | Not usable for backtests |
| 15 | **Sector-relative features (v5)** | 22 NSE industries (+ statistical sector for delisted names); stock vs sector returns, sector momentum | IC 0.0691 (paired t -0.75) / 0.0608; Sharpe 1.26 / 0.58 | **Fail** gate, small gain (doc 22) |
| 16 | Blend v3+v5 (average of ranks) | Rank average | IC 0.0733 / 0.0610 (paired t 0.56 / 1.10); Sharpe 1.35 / 0.46 | **Fail** gate (doc 22) |
| 17 | LambdaRank (LightGBM learns order directly) | Quintile labels per day | IC 0.024 / 0.023; Sharpe 0.01 / 0.60 | **Fail** (doc 23) |
| 18 | Small neural net (MLP 64-32) | Inputs = daily feature ranks | IC 0.034 / 0.053; Sharpe 0.19 / 0.61 | **Fail** (doc 23) |
| 19 | Blend of 4 (v3, v5, rank, MLP) | Rank average | IC 0.066 / 0.066; Sharpe 1.05 / 0.90 | **Fail**: helps one period, hurts the other (doc 23) |
| 20 | Robustness lab on 6 candidates | 2000x block bootstrap, PBO over 12,870 splits, slippage 5/10/15 bp | v3+v5: P(better) 97% / 98%; MLP 2% / 52%; PBO 0.38. v3 at 10 bp: 0.72 / **-0.11** | Costs are the main risk (doc 24) |
| 21 | Overfitting controls for v3+v5 | (a) v3 + v3 retrained with another seed; (b) v5 with **shuffled fake sectors**; (c) k = 5/15/20 and rebalance 10 | (a) 1.06/0.43, (b) 1.08/0.52 vs real 1.21/0.67 at k=10; but since 2022 the blend **loses** at k=5 (0.29 vs 0.44), k=15 (0.24 vs 0.42), k=20 (0.21 vs 0.49) | **Overfit to k=10**; live reverted to v3 (doc 25) |
| 22 | Hold longer (keep while rank < 3k / 4k) | Grid book k = 5/10/15/20 | Sharpe 1.01/0.37 and 0.87/0.18 vs base 1.10/0.45; costs 13.7% / 10.9% vs 17.5% of capital/yr; P(better) 5% / 1% | **Fail** (doc 26) |
| 23 | Smooth scores (3-day / 10-day average) | Grid book | 0.68/0.04 and 0.49/-0.35; P(better) 0% | **Fail**: signal is short-lived |
| 24 | Inverse-volatility weights | Grid book | 1.13/0.52; P(better) 70% / 83% | Small, not proven |
| 25 | Later entry times | From #10 | Every fill after 09:15 is worse | Not repeated |
| 26 | **Global markets + FII positioning (v6)** | Nasdaq (lagged 1 US day), USD/INR, Brent, US VIX, FII index-futures net; per-stock beta to US / INR | IC 0.0635 / 0.0567; grid Sharpe 0.82 / 0.06; P(better) 0% | **Fail** (doc 26) |
| 27 | **Genetic formula search** | Search 2013-2018, select 2019-2021, 2022+ only reported. Kept: `rank(deliv_pct) - ret5_rk + ret20 + mom12_1_rk + oi_x_ret5` | IC 0.062 search, 0.046 select (t 2.7), **0.050 in 2022+ (t 4.9)**; but traded grid Sharpe 0.31 / -0.01, with v3 0.55 / 0.26 | **Fail**: good average ranking, not in the top/bottom names traded |
| 28 | Final grid comparison | 5 candidates, grid k = 5/10/15/20 | v3 1.10/0.45; v3+v5 1.20/0.39 (P 90% / 37%); v6 0.82/0.06; GA 0.31/-0.01; v3+GA 0.55/0.26 | **v3 stays live** |

## Running tools built along the way
| Tool | What it does |
|---|---|
| `mlq.gate` | pass/fail test of a new model vs the current one |
| `mlq.robust` | bootstrap, overfitting (PBO), cost stress, settings grid (`--grid`, `--sens`) |
| `mlq.book_lab` | same predictions, different ways of building the portfolio |
| `mlq.ga` | genetic formula search with search/select/report split |
| `mlq.paper.health` | grades the live model's ranking on every new day |

## What the whole log says
1. The v3 ranking skill is real and steady (IC ~0.06, strong again in 2024-26).
2. After costs the profit is thin; at 10 bp slippage it is about zero since 2022. Costs, not the model, decide the result.
3. About 28 ideas tested; the more we test on the same data, the more any "winner" can be luck. Every promotion now needs: the settings-grid average, fake controls, and the bootstrap.
4. Every result above assumes Rs 5 crore (futures, whole lots). For a Rs 1-5k account none of it applies directly: fixed fees per order (~Rs 40 round trip) are 1-4% of each trade, far above the ~0.45% edge.
