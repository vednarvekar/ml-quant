# 21 - Results-day features (model v4): FAILED the gate

Date: 2026-11-27. Code: `mlq/events.py`, gate: `mlq/gate.py`, train: `MLQ_BACKFILL=1 python -m mlq.ml_v2 v4`.

## Idea
Post-results drift: shares that surprise on results day tend to keep moving. No legal historical
results feed exists for us (NSE/BSE block scripts; the Upstox fundamentals API returns only the
last 4 quarters), so results days are detected from our own data: the biggest volume spike
(>= 2.5x the 60-day average) inside the SEBI results window (62 days after quarter end). The
market-adjusted move around it is the "surprise". Strictly causal (tested in `tests/test_events.py`).

7 features added to v3: `ev_ret, ev_z, ev_z_rk, ev_vol, ev_age, ev_drift, ev_pending`.

## Result (same data, both models retrained walk-forward)
| | v3 (current) | v4 (+results day) |
|---|---|---|
| Weekly rank IC 2013-2021 | 0.0721 | 0.0713 (paired t -0.36) |
| Weekly rank IC 2022+ | 0.0579 | 0.0617 (paired t 1.79) |
| L/S Sharpe 2013-2021 | **1.22** | 1.06 |
| L/S Sharpe 2022+ | **0.44** | 0.43 |

**GATE: FAIL.** No gain on the holdout, worse book. Live trading stays on v3.

Standalone check of the surprise signal (fresh events, IC vs forward return):
5-day +0.023 / +0.030 (t ~1.6-1.8), 20-day ~0.01, 40-day ~0.01-0.03 (t < 1).
In our large-cap universe the price-based surprise is weak and does not grow with horizon:
the market prices results quickly in these names.

## What would still be worth trying
- Real reported numbers (profit growth vs last year) once enough history exists: the Upstox
  fundamentals API can be saved every quarter from now on; or a paid feed (e.g. EODHD) with
  history back to 2013 and real announcement dates.
- Smaller/midcap names, where drift is known to be stronger (needs a bigger universe).
