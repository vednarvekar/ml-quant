"""Genetic search for new ranking formulas ("alpha mining"), with a strict split against luck.

Formulas combine our existing per-stock features with + - * / rank neg abs, e.g.
rank(ret5) * (deliv_rel20 - volratio). Fitness = mean weekly rank IC vs the next 5-day relative
return, minus a size penalty.
  SEARCH  2013-2018 only (the GA never sees later years)
  SELECT  2019-2021: keep formulas with IC > 0.02 and t > 2 there, and not ~duplicates (|corr| < 0.7)
  REPORT  2022+ is printed for the kept ones but never used to choose
Kept formulas -> data/clean/ga_formulas.json; `values(expr, f)` computes one over the full history,
so they can be added as model features (v7) and judged by the usual grid/bootstrap tests.

uv run python -m mlq.ga [seed]
"""
import json
import sys

import numpy as np

from mlq.config import DATA

OPS2 = ("add", "sub", "mul", "div")
OPS1 = ("rank", "neg", "abs")
POP, GENS, MAX_DEPTH, PENALTY = 300, 20, 4, 0.0004
OUT = DATA / "clean" / "ga_formulas.json"


def cs_rank(x):
    ok = np.isfinite(x)
    r = np.argsort(np.argsort(np.where(ok, x, np.inf), axis=-1), axis=-1).astype(float)
    n = ok.sum(axis=-1, keepdims=True)
    out = r / np.maximum(n - 1, 1)
    out[~ok] = np.nan
    return out


def values(e, f: dict):
    """Evaluate expression tree e on feature dict f (arrays of equal shape)."""
    if isinstance(e, str):
        return f[e]
    op = e[0]
    if op in OPS1:
        a = values(e[1], f)
        return cs_rank(a) if op == "rank" else -a if op == "neg" else np.abs(a)
    a, b = values(e[1], f), values(e[2], f)
    with np.errstate(all="ignore"):
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        return np.where(np.abs(b) > 1e-9, a / np.where(np.abs(b) > 1e-9, b, 1.0), np.nan)


def size(e):
    return 1 if isinstance(e, str) else 1 + sum(size(c) for c in e[1:])


def show(e):
    if isinstance(e, str):
        return e
    if e[0] in OPS1:
        return f"{e[0]}({show(e[1])})"
    return f"({show(e[1])} {dict(add='+', sub='-', mul='*', div='/')[e[0]]} {show(e[2])})"


def rand_tree(rng, names, depth):
    if depth <= 0 or rng.random() < 0.3:
        return names[rng.integers(len(names))]
    if rng.random() < 0.3:
        return (OPS1[rng.integers(len(OPS1))], rand_tree(rng, names, depth - 1))
    return (OPS2[rng.integers(len(OPS2))], rand_tree(rng, names, depth - 1), rand_tree(rng, names, depth - 1))


def subtrees(e, path=()):
    yield path, e
    if not isinstance(e, str):
        for i, c in enumerate(e[1:], 1):
            yield from subtrees(c, path + (i,))


def replace(e, path, new):
    if not path:
        return new
    lst = list(e)
    lst[path[0]] = replace(e[path[0]], path[1:], new)
    return tuple(lst)


def depth(e):
    return 0 if isinstance(e, str) else 1 + max(depth(c) for c in e[1:])


def weekly_ic(x, y):
    """x, y (W, N) with NaNs -> per-week Spearman IC (NaN when < 20 names)."""
    ok = np.isfinite(x) & np.isfinite(y)
    rx, ry = cs_rank(np.where(ok, x, np.nan)), cs_rank(np.where(ok, y, np.nan))
    rx, ry = np.where(ok, rx, np.nan), np.where(ok, ry, np.nan)
    mx, my = np.nanmean(rx, 1, keepdims=True), np.nanmean(ry, 1, keepdims=True)
    num = np.nansum((rx - mx) * (ry - my), 1)
    den = np.sqrt(np.nansum((rx - mx) ** 2, 1) * np.nansum((ry - my) ** 2, 1))
    ic = num / np.where(den > 0, den, np.nan)
    ic[ok.sum(1) < 20] = np.nan
    return ic


def stat(ic):
    ic = ic[np.isfinite(ic)]
    return (float(ic.mean()), float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)))) if len(ic) > 10 else (0.0, 0.0)


def evolve(F, y, names, seed=0):
    rng = np.random.default_rng(seed)
    cache, exprs = {}, {}
    need = 0.5 * np.isfinite(y).sum()                    # formula must cover half the scored stock-weeks

    def fit(e):
        k = repr(e)
        exprs[k] = e
        if k not in cache:
            v = values(e, F)
            m, _ = stat(weekly_ic(v, y)) if (np.isfinite(v) & np.isfinite(y)).sum() > need else (0.0, 0.0)
            cache[k] = m - PENALTY * size(e)
        return cache[k]

    pop = [rand_tree(rng, names, MAX_DEPTH) for _ in range(POP)]
    for g in range(GENS):
        scored = sorted(pop, key=fit, reverse=True)
        elite = scored[:POP // 5]
        kids = list(elite)
        while len(kids) < POP:
            a = elite[rng.integers(len(elite))]
            if rng.random() < 0.5:                                   # crossover
                b = elite[rng.integers(len(elite))]
                pa, _ = list(subtrees(a))[rng.integers(size(a))]
                _, sb = list(subtrees(b))[rng.integers(size(b))]
                c = replace(a, pa, sb)
            else:                                                    # mutation
                pa, _ = list(subtrees(a))[rng.integers(size(a))]
                c = replace(a, pa, rand_tree(rng, names, 2))
            if depth(c) <= MAX_DEPTH + 1:
                kids.append(c)
        pop = kids
        print(f"gen {g + 1:>2}: best train IC {fit(scored[0]):.4f}  {show(scored[0])[:90]}", flush=True)
    for e in pop:
        fit(e)
    ranked = sorted(cache, key=cache.get, reverse=True)
    return [exprs[k] for k in ranked], cache


def main(seed=0):
    import os
    os.environ.setdefault("MLQ_BACKFILL", "1")
    from mlq import fo_features as ff
    from mlq.baselines import load_prices
    from mlq.ml_v2 import build_v2
    from mlq.swing import make_ctx, week_end_idx
    p, ctx = load_prices(), make_ctx()
    f, y_raw, _, M = build_v2(ctx, p, ff.build(ctx), use_mto=True)
    names = [k for k in f if not k.startswith(("vix", "mkt_", "size_regime"))]   # per-stock features only
    iso = [d.isoformat() for d in ctx.dates]
    wk = np.array([t for t in week_end_idx(ctx.dates) if t + 6 < len(iso) and iso[t] >= "2013-01-01"])
    per = {"search": wk[[iso[t] < "2019" for t in wk]], "select": wk[[("2019" <= iso[t] < "2022") for t in wk]],
           "report": wk[[iso[t] >= "2022" for t in wk]]}
    sub = lambda idx: {k: np.where(M[idx], f[k][idx], np.nan) for k in names}      # noqa: E731
    y = lambda idx: np.where(M[idx], y_raw[idx], np.nan)                            # noqa: E731
    Fs = sub(per["search"])
    ranked, cache = evolve(Fs, y(per["search"]), names, seed)
    Fv, Fr = sub(per["select"]), sub(per["report"])
    kept, kept_vals = [], []
    for e in ranked[:200]:
        k = repr(e)
        vs = values(e, Fv)
        m, t = stat(weekly_ic(vs, y(per["select"])))
        if m <= 0.02 or t <= 2:
            continue
        flat = np.nan_to_num(cs_rank(vs)).ravel()
        if any(abs(np.corrcoef(flat, o)[0, 1]) > 0.7 for o in kept_vals):
            continue
        mr, tr = stat(weekly_ic(values(e, Fr), y(per["report"])))
        kept.append({"expr": e, "show": show(e), "search_ic": round(cache[k], 4), "select_ic": round(m, 4),
                     "select_t": round(t, 2), "report_ic_2022": round(mr, 4), "report_t_2022": round(tr, 2)})
        kept_vals.append(flat)
        if len(kept) == 8:
            break
    print(f"\nkept {len(kept)} formulas (chosen on 2019-2021 only):")
    for x in kept:
        print(f"  search {x['search_ic']:+.4f} | select {x['select_ic']:+.4f} (t {x['select_t']}) | "
              f"2022+ {x['report_ic_2022']:+.4f} (t {x['report_t_2022']})  {x['show']}")
    OUT.write_text(json.dumps(kept, indent=1))


def save_pred(i: int = 0):
    """Score every day with kept formula i (universe only) -> data/clean/ml_ga{i}_bf_pred_raw.npy.
    A fixed formula needs no training, so every day is out-of-sample for the years after 2021."""
    import os
    os.environ.setdefault("MLQ_BACKFILL", "1")
    from mlq import fo_features as ff
    from mlq.baselines import load_prices
    from mlq.ml_v2 import build_v2
    from mlq.swing import make_ctx
    p, ctx = load_prices(), make_ctx()
    f, _, _, M = build_v2(ctx, p, ff.build(ctx), use_mto=True)
    e = json.loads(OUT.read_text())[i]["expr"]
    v = values(e, {k: np.where(M, x, np.nan) for k, x in f.items()})
    out = DATA / "clean" / f"ml_ga{i}_bf_pred_raw.npy"
    np.save(out, np.where(M, v, np.nan))
    print("saved", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "save":
        save_pred(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
