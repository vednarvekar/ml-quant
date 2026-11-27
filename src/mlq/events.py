"""Results-day ("earnings announcement") features built only from our own daily prices and volume.

Why: no legal historical results feed exists for us (NSE/BSE APIs block scripts; the Upstox
fundamentals API keeps only the last 4 quarters). But SEBI LODR makes companies publish quarterly
results within 45 days of quarter end (60 for the March quarter), and a results day is almost always
the biggest volume spike in that window. The market-adjusted price move around it measures the
surprise (the "earnings announcement return", which predicts post-results drift about as well as
reported-EPS surprise does).

Strictly causal: on day t we only use the biggest spike seen in the current window UP TO t, so a
later, bigger spike can replace the event, but nothing from after t is ever used.

Features (NaN when no event in the last MAX_AGE trading days):
  ev_ret      market-adjusted return from the close before the event to the close after it
  ev_z        ev_ret divided by the stock's 20-day daily volatility (surprise in "normal days")
  ev_vol      log volume spike on the event day (how big the news was)
  ev_age      trading days since the event
  ev_drift    market-adjusted return since the day after the event (drift so far)
  ev_pending  1 while inside a results window with no spike yet (results still to come), else 0
"""
from datetime import date

import numpy as np

from mlq import ml_swing as ms
from mlq.backtest import panel

WIN_DAYS = 62     # calendar days after quarter end that count as results season
SPIKE = 2.5       # volume / its own 60-day (geometric) average needed to call it a results day
MAX_AGE = 63      # trading days an event stays informative (~3 months = until the next quarter)


def quarter_end_before(d: date) -> date:
    """Last calendar quarter end strictly before d."""
    for m, dd in ((12, 31), (9, 30), (6, 30), (3, 31)):
        q = date(d.year, m, dd)
        if q < d:
            return q
    return date(d.year - 1, 12, 31)


def windows(dates) -> np.ndarray:
    """Per day: an integer id of its results window, or -1 when outside every window."""
    out = np.full(len(dates), -1)
    for i, d in enumerate(dates):
        q = quarter_end_before(d)
        if (d - q).days <= WIN_DAYS:
            out[i] = q.year * 10 + q.month // 3
    return out


def build(ctx, p) -> dict:
    _, _, V = panel(p, "volume")
    return compute(ctx.dates, ctx.close, V, ctx.idx_close)


def compute(dates, C, V, idx_close) -> dict:
    """dates (T,), close C (T,N), volume V (T,N), market index close (T,) -> feature dict."""
    T, N = C.shape
    lv = np.log(np.where(V > 0, V.astype(float), np.nan))
    base = ms.roll_mean(ms.shift(lv, 1), 60)
    spike = lv - base                                             # log(volume / 60-day average)
    mkt = idx_close / np.concatenate([[np.nan], idx_close[:-1]]) - 1
    rex = C / ms.shift(C, 1) - 1 - mkt[:, None]                   # market-adjusted daily return
    cum = np.nancumsum(np.nan_to_num(rex), axis=0)                # cumulative, for window sums
    vol20 = ms.roll_std(C / ms.shift(C, 1) - 1, 20)

    win = windows(dates)
    thr = np.log(SPIKE)
    ev = np.full(N, -1)                    # index of the current event per stock (-1 = none)
    best = np.full(N, -np.inf)             # biggest spike so far in the current window
    cur_win = None
    f = {k: np.full((T, N), np.nan) for k in ("ev_ret", "ev_z", "ev_vol", "ev_age", "ev_drift")}
    f["ev_pending"] = np.zeros((T, N))
    cols = np.arange(N)
    for t in range(T):
        w = win[t]
        if w != cur_win:                   # new window (or leaving one): reset the running max
            cur_win, best = w, np.full(N, -np.inf)
        if w >= 0:
            s = np.where(np.isfinite(spike[t]), spike[t], -np.inf)
            new = (s > best) & (s >= thr)
            best = np.where(s > best, s, best)
            ev = np.where(new, t, ev)
            f["ev_pending"][t] = (best < thr).astype(float)
        has = (ev >= 0) & (t - ev <= MAX_AGE) & (ev >= 1)
        if not has.any():
            continue
        e = np.where(has, ev, 1)
        e1 = np.minimum(e + 1, t)          # close after the event, but never beyond today
        r = cum[e1, cols] - cum[e - 1, cols]
        f["ev_ret"][t] = np.where(has, r, np.nan)
        f["ev_z"][t] = np.where(has, r / np.maximum(vol20[e - 1, cols], 1e-4), np.nan)
        f["ev_vol"][t] = np.where(has, spike[e, cols], np.nan)
        f["ev_age"][t] = np.where(has, t - e, np.nan)
        f["ev_drift"][t] = np.where(has, cum[t] - cum[e1, cols], np.nan)
    return f
