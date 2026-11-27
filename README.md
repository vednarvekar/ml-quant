# ml-quant

Research platform for systematic trading of Indian equities (NSE) with small ML models, built around the Upstox API. Python for research now, Rust execution engine later.

**Status:** research + manual trading from evening suggestions (`mlq.suggest`, places no orders). Daily paper trading runs again (task `mlq-paper-daily`, weekdays 19:30): live LightGBM v3 accounts plus a side account with the v3+sector blend (`ls_5cr_blend`, docs 24-25); `data/paper/health.md` grades every model's ranking on new days. Upgrade attempts and the pass/fail gate: docs 21-23. Nothing here is a proven money-maker yet. Honest numbers: [docs/19-audit-response.md](docs/19-audit-response.md), [docs/20-holdout-2013-2021.md](docs/20-holdout-2013-2021.md).

## Layout
- `docs/` - plan and findings. Start with [docs/README.md](docs/README.md).
- `src/mlq/upstox/` - Upstox V3 historical downloader (daily 2005+, 5-minute 2022+).
- `src/mlq/` data: `nse_bhav`, `nse_fo`, `nse_mto` (NSE archives), `clean`, `adjust`, `adjust_5m`, `review`, `universe`, `context`, `rebuild`.
- `src/mlq/` research: `costs`, `backtest`, `intraday`, `futures`, `futures_bt`, `validation`, `registry`, `evaluate`, `swing`, `swing_portfolio`, `baselines`, `ml_swing`, `ml_v2` (current model), `compare_v2`, `compare_ls`, `exec_test`, `holdout`.
- `src/mlq/suggest.py` - evening suggestions for manual cash trades: what to sell/hold/buy at the next open, sized to your budget, with fees. `--review` scores past picks.
- `src/mlq/paper/` - daily paper trader (`run`, `status`); not scheduled any more.
- `scripts/paper_daily.ps1` - Windows scheduled-task wrapper.
- `tests/` - unit tests.

## Quick start
```bash
uv sync
cp .env.example .env                        # Upstox analytics token (read-only)
uv run python -m mlq.upstox.bulk            # download history
uv run python -m mlq.rebuild                # clean -> adjust -> universe -> calendar
uv run pytest
uv run python -m mlq.suggest --update --budget 300000   # evening: tomorrow's trades (10 stocks; prints a fee verdict)
uv run python -m mlq.paper.health           # is the model's ranking skill still there?
uv run python -m mlq.gate base.npy new.npy  # pass/fail test for a model upgrade
uv run python -m mlq.suggest --review       # how past suggestions did
```
Data, tokens and `.env` are git-ignored; never commit them.

Removed research dead-ends (intraday rule families, intraday ML, old v1 comparison and futures runner) live in git history before commit `abca7e8`.
