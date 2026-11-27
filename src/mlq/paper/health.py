"""Model health: is the ranking skill still there, or fading?

Every evening run_live saves the full score list of each live/shadow model (data/paper/scores/).
Five trading days later we know what actually happened, so we can grade each saved day:
rank IC = how well the scores ordered the stocks by their next 5-day return (open t+1 -> t+6).
  > 0.05 good (backtest level) | 0 to 0.05 weak | < 0 wrong way round
Also shows the same number per half-year from the walk-forward history, so the long-run trend is
visible next to the new days.

uv run python -m mlq.paper.health          (also runs at the end of every paper run)
"""
import json

import numpy as np
from scipy.stats import spearmanr

from mlq.config import DATA

HOME = DATA / "paper"
SCORES = HOME / "scores"
ALERT_WEEKS = 12            # alert if the average of the last 12 graded decisions is below zero


def save_scores(date_str: str, scores_by: dict):
    SCORES.mkdir(parents=True, exist_ok=True)
    (SCORES / f"{date_str}.json").write_text(json.dumps(
        {k: {s: round(float(v), 6) for s, v in sc.items()} for k, sc in scores_by.items()}))


def live_ic(ctx, O) -> dict:
    """model -> list of (date, IC) for saved days whose 5-day outcome is known."""
    di = {str(d): i for i, d in enumerate(ctx.dates)}
    col = {s: j for j, s in enumerate(ctx.syms)}
    out = {}
    for f in sorted(SCORES.glob("*.json")):
        t = di.get(f.stem)
        if t is None or t + 6 >= len(ctx.dates):
            continue
        ret = O[t + 6] / O[t + 1] - 1
        for model, sc in json.loads(f.read_text()).items():
            s = [x for x in sc if x in col and np.isfinite(ret[col[x]])]
            if len(s) >= 20:
                ic = spearmanr([sc[x] for x in s], [ret[col[x]] for x in s])[0]
                out.setdefault(model, []).append((f.stem, float(ic)))
    return out


def history_ic(ctx, O) -> list:
    """Half-year mean weekly IC of the walk-forward v3 predictions (if the file exists)."""
    from mlq.swing import week_end_idx
    f = DATA / "clean" / "ml_v3_pred_raw.npy"
    if not f.exists():
        return []
    pred = np.load(f)
    T = min(pred.shape[0], O.shape[0])
    y = np.full_like(O, np.nan)
    y[:-6] = O[6:] / O[1:-5] - 1
    buckets = {}
    for t in week_end_idx(ctx.dates):
        if t >= T or t + 6 >= O.shape[0]:
            continue
        ok = np.isfinite(pred[t]) & np.isfinite(y[t])
        if ok.sum() >= 20:
            d = ctx.dates[t]
            buckets.setdefault(f"{d.year}-H{1 if d.month <= 6 else 2}", []).append(spearmanr(pred[t][ok], y[t][ok])[0])
    return [(k, float(np.mean(v)), len(v)) for k, v in sorted(buckets.items())]


def label(ic: float) -> str:
    return "good" if ic >= 0.05 else "weak" if ic >= 0 else "WRONG WAY"


def report(ctx, O) -> str:
    lines = ["# Model health", "",
             "Rank IC: how well the model's order matched what happened over the next 5 days.",
             "> 0.05 good | 0-0.05 weak | < 0 wrong way round. One day is noisy; look at averages.", ""]
    live = live_ic(ctx, O)
    lines.append("## New days (forward test)")
    if not live:
        lines.append("- nothing graded yet (needs 6 trading days after the first saved scores)")
    for model, xs in live.items():
        v = np.array([x for _, x in xs])
        last = v[-ALERT_WEEKS:]
        lines.append(f"- **{model}**: {len(v)} days graded, average {v.mean():+.3f} ({label(v.mean())}), "
                     f"last {len(last)}: {last.mean():+.3f}, latest {xs[-1][0]} {xs[-1][1]:+.3f}")
        if len(last) >= ALERT_WEEKS and last.mean() < 0:
            lines.append(f"  - ALERT: {model} has ranked the wrong way round on average for {ALERT_WEEKS} days")
    hist = history_ic(ctx, O)
    if hist:
        lines += ["", "## History (walk-forward, current model type), average weekly IC per half-year"]
        for k, m, n in hist:
            bar = "#" * max(0, int(round(m * 200)))
            lines.append(f"- {k}: {m:+.3f} {bar} ({label(m)}, {n} weeks)")
    return "\n".join(lines)


def main():
    from mlq.backtest import panel
    from mlq.baselines import load_prices
    from mlq.swing import make_ctx
    ctx = make_ctx()
    _, _, O = panel(load_prices(), "open")
    txt = report(ctx, O)
    (HOME / "health.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
