"""Global markets + foreign-investor positioning features (data we had downloaded but never used).

Timing (no look-ahead): US markets close AFTER India. A US value dated D is only used for an Indian
decision on a LATER date (strictly earlier US date than the Indian date). NSE participant OI for day D
is published that evening, like the bhavcopy, so it can be used at the close of D.

Market-wide (same value for every stock): us_ret1, us_ret5 (Nasdaq), inr_chg5 (USD/INR), brent_chg5,
us_vix, fii_net (FII index-futures long-short ratio), fii_chg5.
Per stock (who is exposed to it): beta_us (60-day beta to the previous US day's return),
us_x = beta_us * us_ret1, beta_inr, inr_x = beta_inr * inr_chg5, fii_x_beta = fii_chg5 * beta60.
"""
import numpy as np
import polars as pl

from mlq import ml_swing as ms
from mlq.config import DATA


def _lagged(name: str, col: str, dates) -> np.ndarray:
    """Value of a FRED series as of the last US date strictly before each Indian date."""
    d = pl.read_parquet(DATA / "raw" / "fred" / f"{name}.parquet").drop_nulls().sort("date")
    ds, vs = d["date"].to_list(), d[col].to_numpy().astype(float)
    out, j = np.full(len(dates), np.nan), -1
    for i, x in enumerate(dates):
        while j + 1 < len(ds) and ds[j + 1] < x:
            j += 1
        if j >= 0:
            out[i] = vs[j]
    return out


def fii_net(dates) -> np.ndarray:
    rows = []
    for f in sorted((DATA / "raw" / "nse_participant_oi").glob("2*.parquet")):
        d = pl.read_parquet(f)
        if not {"client_type", "future_index_long", "future_index_short", "date"} <= set(d.columns):
            continue                                   # older file layout: skip the day (carried forward)
        d = d.filter(pl.col("client_type") == "FII")
        if d.height and d["future_index_long"][0] is not None and d["future_index_short"][0] is not None:
            rows.append((d["date"][0], int(d["future_index_long"][0]), int(d["future_index_short"][0])))
    m = {a: (lo - sh) / max(lo + sh, 1) for a, lo, sh in rows}
    out = np.array([m.get(x, np.nan) for x in dates], float)
    for i in range(1, len(out)):                      # carry forward over missing files
        if not np.isfinite(out[i]):
            out[i] = out[i - 1]
    return out


def build(ctx, beta60: np.ndarray) -> dict:
    T, N = ctx.close.shape
    C = ctx.close
    r1 = C / ms.shift(C, 1) - 1
    from mlq.ml_v2 import rolling_beta
    nq = _lagged("nasdaq", "nasdaq", ctx.dates)
    inr = _lagged("usdinr", "usdinr", ctx.dates)
    brent = _lagged("brent", "brent", ctx.dates)
    uv = _lagged("us_vix", "us_vix", ctx.dates)
    chg = lambda x, k: x / np.concatenate([np.full(k, np.nan), x[:-k]]) - 1          # noqa: E731
    us1, inr1 = chg(nq, 1), chg(inr, 1)
    fn = fii_net(ctx.dates)
    rep = lambda x: np.repeat(x[:, None], N, axis=1)                                # noqa: E731
    f = {"us_ret1": rep(us1), "us_ret5": rep(chg(nq, 5)), "inr_chg5": rep(chg(inr, 5)),
         "brent_chg5": rep(chg(brent, 5)), "us_vix": rep(uv), "fii_net": rep(fn),
         "fii_chg5": rep(fn - np.concatenate([np.full(5, np.nan), fn[:-5]]))}
    f["beta_us"] = rolling_beta(r1, us1, 60)
    f["us_x"] = f["beta_us"] * f["us_ret1"]
    f["beta_inr"] = rolling_beta(r1, inr1, 60)
    f["inr_x"] = f["beta_inr"] * f["inr_chg5"]
    f["fii_x_beta"] = f["fii_chg5"] * beta60
    return f
