# 25 - Overfitting controls: the v3+sector "doubling" since 2022 is NOT robust

Date: 2026-11-28. Same lab as doc 24 (`mlq/robust.py --sens`).

## Where the gain seemed to come from (before costs, k=10)
| | sector bets | picking within sectors | total |
|---|---|---|---|
| v3, 2022+ | +0.0%/yr | +7.9%/yr | +7.9%/yr |
| v3+v5, 2022+ | +2.0%/yr | +9.1%/yr | +11.0%/yr |
Costs (~4%/yr) are fixed, so a 39% gross gain looked like a doubling after costs.

## Controls (k=10, rebalance 5)
| | Sharpe 2013-now / 2022+ | P(better than v3) 2013-now / 2022+ |
|---|---|---|
| v3 | 1.01 / 0.30 | - |
| v3 + v3 retrained with another seed (pure averaging) | 1.06 / 0.43 | 74% / 82% |
| v3 + v5 with **shuffled fake sectors** | 1.08 / 0.52 | 79% / 92% |
| v3 + v5 real sectors | 1.21 / 0.67 | 97% / 98% |
PBO over these 4: 0.23. At this one setting, real sectors beat both controls.

## Settings stress: the deciding test
| book | v3 | v3+v5 | v3+seed | v3+fake sectors |
|---|---|---|---|---|
| k=5, R=5 | 1.09 / **0.44** | 1.19 / 0.29 | 1.08 / 0.45 | 1.15 / 0.77 |
| k=10, R=5 (the one we picked) | 1.01 / 0.30 | 1.21 / **0.67** | 1.06 / 0.43 | 1.08 / 0.52 |
| k=15, R=5 | 1.05 / **0.42** | 1.09 / 0.24 | 1.08 / 0.40 | 1.10 / 0.46 |
| k=20, R=5 | 1.02 / **0.49** | 1.01 / 0.21 | 0.82 / 0.28 | 0.99 / 0.41 |
| k=10, R=10 | 0.87 / 0.12 | 0.93 / -0.09 | 0.88 / 0.03 | 0.94 / 0.25 |
| **average** | **1.01 / 0.35** | **1.09 / 0.26** | 0.98 / 0.32 | 1.05 / 0.48 |

## Verdict
- The 2022+ "doubling" exists at k=10 only; at every other book size the blend is WORSE than v3 since
  2022. v3 at k=10 happened to be unlucky (0.30 vs 0.42-0.49 elsewhere) and the blend lucky.
- Over 2013-now the blend is ~+0.08 better on average: small, and the fake-sector control gets most of it.
- **Live stays on v3.** The blend runs as a side paper account (`ls_5cr_blend`) only.
- Lesson, now a rule: judge every candidate on the AVERAGE over a grid of book settings
  (k = 5/10/15/20, rebalance 5/10) plus the controls, never on one setting.
- What is robust across every test so far: costs decide the outcome (doc 24). That is the next lever.
