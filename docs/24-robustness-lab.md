# 24 - Robustness lab: which candidate is really better? (no waiting for new days)

Date: 2026-11-28. Code: `mlq/robust.py`. Book: market-neutral L/S, Rs 5cr, k=10, rebalance 5,
futures with lots/roll/fees, daily returns averaged over the 5 start days, 2013-01 -> 2026-11.

| Candidate | Sharpe 2013-now | 2022+ | P(better than v3) 2013-now / 2022+ | 90% range of Sharpe gain |
|---|---|---|---|---|
| v3 (live) | 1.01 | 0.30 | - | - |
| v5 sector | 1.15 | 0.70 | 82% / 92% | -0.12..+0.38 / -0.07..+0.88 |
| mlp | 0.23 | 0.31 | 2% / 52% | clearly worse overall |
| **v3+v5 blend** | **1.21** | **0.67** | **97% / 98%** | **+0.03..+0.38 / +0.08..+0.70** |
| v3+mlp | 0.90 | 0.54 | 30% / 78% | |
| v3+v5+mlp | 1.12 | 0.70 | 80% / 93% | |

Overfitting check (PBO over these 6): **0.38**. Picking "the best backtest" among them is better than
a coin flip but not safe; v3+v5 was the past-half winner in 51% of 12,870 splits.

## Cost stress (Sharpe 2013-now / 2022+)
| slippage per trade | 5 bp | 10 bp | 15 bp |
|---|---|---|---|
| v3 | 1.01 / 0.30 | 0.72 / **-0.11** | 0.42 / -0.50 |
| v3+v5 | 1.21 / 0.67 | 0.92 / 0.25 | 0.61 / -0.20 |

## Conclusions
1. **v3+v5 blend is the best-supported upgrade**: better in 97-98% of resampled histories, the
   gain's 90% range stays above zero in both periods. (The strict IC gate in doc 22 was not passed:
   the gain shows in the traded book more than in average rank IC.)
2. **The neural net is not worth a shadow account**: it loses to v3 in 98% of resamples since 2013.
3. **Costs are the biggest risk, bigger than the model.** Since 2022 the live model is break-even or
   losing at 10 bp slippage. Next lever: execution (entry timing / limit orders from the 5-minute
   data, fewer trades), not more model variants.
