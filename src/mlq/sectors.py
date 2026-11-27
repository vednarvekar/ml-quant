"""Sector (NSE "Industry") for every stock on every day.

Source: NSE public index constituent files (nsearchives, static CSVs with an Industry column):
Nifty Total Market (750), Nifty 500, Microcap 250 -> data/raw/nse_lists/.
Companies not in today's lists (delisted, merged, shrunk) get a statistical sector: once a month,
the sector whose average daily return their own return correlated with most over the past
250 trading days (known-sector stocks only; past data only, so no look-ahead). Needs a
correlation >= MIN_CORR, else -1 (unknown).

uv run python -m mlq.sectors        # download lists + coverage report
"""
import os

import httpx
import numpy as np
import polars as pl

from mlq.config import DATA

LISTS = DATA / "raw" / "nse_lists"
FILES = ("ind_niftytotalmarket_list", "ind_nifty500list", "ind_niftymicrocap250_list")
LOOKBACK, MIN_CORR, MIN_OBS = 250, 0.3, 120


def download():
    LISTS.mkdir(parents=True, exist_ok=True)
    with httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, timeout=30, follow_redirects=True) as c:
        for n in FILES:
            r = c.get(f"https://nsearchives.nseindia.com/content/indices/{n}.csv")
            r.raise_for_status()
            (LISTS / f"{n}.csv").write_bytes(r.content)


def known_industry() -> dict:
    """symbol -> NSE industry (current symbols; the price data already uses latest names)."""
    out = {}
    for n in FILES:
        f = LISTS / f"{n}.csv"
        if f.exists():
            d = pl.read_csv(f)
            out.update(dict(zip(d["Symbol"].to_list(), d["Industry"].to_list())))
    return out


def sector_matrix(ctx) -> tuple[np.ndarray, list]:
    """S (T,N) int sector id per day (-1 unknown) and the list of sector names."""
    C = ctx.close
    T, N = C.shape
    ind = known_industry()
    names = sorted(set(ind.values()))
    sid = np.array([names.index(ind[s]) if s in ind else -1 for s in ctx.syms])
    placebo = os.environ.get("MLQ_SECTOR_PLACEBO")            # control test: shuffle which stock is in
    if placebo:                                               # which sector (same sector sizes)
        known = np.where(sid >= 0)[0]
        sid[known] = np.random.default_rng(int(placebo)).permutation(sid[known])
    S = np.repeat(sid[None, :], T, axis=0)
    r = C[1:] / C[:-1] - 1
    r = np.vstack([np.full((1, N), np.nan), r])
    unk = np.where(sid < 0)[0]
    month_starts = [t for t in range(LOOKBACK, T) if ctx.dates[t].month != ctx.dates[t - 1].month]
    bounds = month_starts + [T]
    for a, b in zip(month_starts, bounds[1:]):
        w = r[a - LOOKBACK:a]                                  # past 250 days only
        sec = np.full((LOOKBACK, len(names)), np.nan)
        for k in range(len(names)):
            cols = sid == k
            if cols.any():
                sec[:, k] = np.nanmean(w[:, cols], axis=1)
        for j in unk:
            x = w[:, j]
            ok = np.isfinite(x) & np.isfinite(sec).all(axis=1)
            if ok.sum() < MIN_OBS:
                S[a:b, j] = -1
                continue
            xc = x[ok] - x[ok].mean()
            sc = sec[ok] - sec[ok].mean(axis=0)
            corr = (xc @ sc) / (np.sqrt((xc ** 2).sum() * (sc ** 2).sum(axis=0)) + 1e-12)
            k = int(np.argmax(corr))
            S[a:b, j] = k if corr[k] >= MIN_CORR else -1
    S[:LOOKBACK, unk] = -1
    return S, names


def sector_rel(x: np.ndarray, S: np.ndarray, M: np.ndarray, min_n: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """x minus its sector's mean among universe members (per day), and the sector mean itself.
    NaN where the stock's sector is unknown or has fewer than min_n members that day."""
    T, N = x.shape
    rel, smean = np.full((T, N), np.nan), np.full((T, N), np.nan)
    for k in np.unique(S[S >= 0]):
        inS = S == k
        m = inS & M & np.isfinite(x)
        cnt = m.sum(axis=1)
        mu = np.where(cnt >= min_n, np.nansum(np.where(m, x, 0.0), axis=1) / np.maximum(cnt, 1), np.nan)
        smean = np.where(inS, mu[:, None], smean)
        rel = np.where(inS, x - mu[:, None], rel)
    return rel, smean


def main():
    download()
    from mlq.swing import make_ctx
    ctx = make_ctx()
    S, names = sector_matrix(ctx)
    M = np.array([ctx.members(t, 100) for t in range(len(ctx.dates))])
    have = (S >= 0) & M
    print(f"{len(names)} sectors: {names}")
    for y in (2013, 2016, 2019, 2022, 2025):
        rows = [t for t, d in enumerate(ctx.dates) if d.year == y]
        print(f"{y}: top-100 members with a sector {have[rows].sum() / M[rows].sum():.0%}")


if __name__ == "__main__":
    main()
