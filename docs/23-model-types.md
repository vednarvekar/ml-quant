# 23 - Other model types (step B): LambdaRank, small MLP, 4-model blend: all FAIL the gate

Date: 2026-11-28. Code: `mlq/models.py` (`gbm`, `rank`, `mlp`), `MLQ_BACKFILL=1 python -m mlq.ml_v2 v3 model=rank|mlp`.
All use the same v3 features, so only the model changes.

| | v3 LightGBM (live) | LambdaRank | MLP 64-32 | blend v3+v5+rank+mlp |
|---|---|---|---|---|
| Rank IC 2013-2021 | **0.072** | 0.024 | 0.034 | 0.066 |
| Rank IC 2022+ | 0.058 | 0.023 | 0.053 | **0.066** |
| L/S Sharpe 2013-2021 | **1.22** | 0.01 | 0.19 | 1.05 |
| L/S Sharpe 2022+ | 0.44 | 0.60 | 0.61 | **0.90** |
| Worst DD 2022+ | -19% | -13% | -15% | **-11%** |

## Reading
- LambdaRank is clearly worse: quintile labels throw away most of the return information.
- The MLP is weak in the early years (small training sets) but close to LightGBM since 2022
  (IC 0.053, and the steadiest week-to-week). Neural nets need more data; it may keep improving.
- The blend looks best since 2022 (Sharpe 0.90) but is worse on 2013-2021. An idea that helps in one
  period and hurts in the other is not robust, so it fails.
- **The model type is not the bottleneck. Plain LightGBM is still the best single choice.**

## Luck count
Trials on the same data this round: v4, v5, blend v3+v5, rank, mlp, blend4 = 6. More re-testing on
2013-2026 only raises the luck bar. Next evidence must come from **new days** (paper trading) or
**new information** (fundamentals feed), not from more model variants.
