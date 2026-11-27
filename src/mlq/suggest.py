"""Evening trade suggestions for MANUAL trading (cash/delivery, long only). Places no orders.

Run after the market closes. It scores the point-in-time top-100 with model v3 (same model as the
backtests and the paper trader), then prints what to sell, hold and buy at the NEXT open, sized to
your budget in whole shares, with the full fee for each round trip. You place the orders yourself
and record them in data/suggest/holdings.csv so the next run knows what you own.

uv run python -m mlq.suggest                       # suggestions from data already on disk
uv run python -m mlq.suggest --update              # refresh data first (~10-15 min)
uv run python -m mlq.suggest --budget 300000 --k 10   # budget in Rs, number of stocks to hold
uv run python -m mlq.suggest --review              # how past suggestions did (5-day returns)

holdings.csv columns: sym,qty,buy_price,buy_date   (one row per stock you own; delete when sold)

Rules (same as the tested strategy, shorts dropped because delivery cannot short):
- hold up to k names; keep a holding while its rank is within `keep`, otherwise sell
- decisions only every `rebalance` trading days after a buy (5 = the model's horizon)
- a name is only suggested if at least one share fits the money available for it
"""
import argparse
import csv
import json
import math
from dataclasses import dataclass, replace
from datetime import date

import numpy as np

from mlq.config import DATA
from mlq.costs import DEFAULT, leg_cost

HOME = DATA / "suggest"
HOLDINGS = HOME / "holdings.csv"
LOG = HOME / "log.csv"
MAX_STALE_DAYS = 4


@dataclass
class Holding:
    sym: str
    qty: int
    buy_price: float
    buy_date: str


RATES = DEFAULT
# What a top pick earned over the top-100 median per 5-day trade in backtests, BEFORE fees (noisy).
EDGE = 0.0045


def min_trade_value(edge: float = EDGE) -> float:
    """Smallest Rs value per stock at which the round-trip fee is below the expected edge."""
    for v in range(1_000, 2_000_001, 500):
        if round_trip_fee(v, 1) / v < edge:
            return float(v)
    return float("inf")


def verdict(budget: float, k: int) -> list[str]:
    """Plain-language check: is this budget big enough for the fees? (Long-only; see docs/19.)"""
    per = budget / max(k, 1)
    fee = round_trip_fee(per, 1) / per if per > 0 else float("inf")
    need = min_trade_value()
    lines = [f"  Money per stock: Rs {per:,.0f}. Fees per buy+sell: {fee:.2%}. "
             f"Expected edge per 5-day trade: about {EDGE:.2%} (before fees)."]
    if fee >= EDGE:
        lines.append(f"  VERDICT: fees are bigger than the expected edge -> expect to LOSE money. Fees drop below the "
                     f"edge from about Rs {need:,.0f} per stock (Rs {need * k:,.0f} for {k} stocks).")
    else:
        lines.append("  VERDICT: fees are below the expected edge, but the edge is small and unproven.")
    if k < 10:
        lines.append(f"  Holding only {k} stock(s) is close to a coin flip each week; the small edge needs 10+ stocks.")
    lines.append("  Reminder: in backtests the long-only version did NOT beat a Midcap 100 index fund (docs/19).")
    return lines


def set_rates(brokerage: float | None = None, dp: float | None = None):
    """Override the per-order delivery brokerage and per-sell DP charge (Rs, DP incl. GST)."""
    global RATES
    kw = {}
    if brokerage is not None:
        kw["brk_delivery_flat"] = brokerage
    if dp is not None:
        kw["dp_sell_delivery"] = dp
    RATES = replace(DEFAULT, **kw)


def round_trip_fee(price: float, qty: int) -> float:
    """Rupee fees to buy and later sell qty shares in delivery at about the same price."""
    v = price * qty
    return leg_cost(v, "buy", "delivery", RATES) + leg_cost(v, "sell", "delivery", RATES)


def read_holdings(path=HOLDINGS) -> list[Holding]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [Holding(r["sym"].strip().upper(), int(r["qty"]), float(r["buy_price"]), r["buy_date"].strip())
                for r in csv.DictReader(f) if r.get("sym", "").strip()]


def ensure_holdings_file(path=HOLDINGS):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("sym,qty,buy_price,buy_date\n", encoding="utf-8")


def plan(ranked: list[str], price: dict, held: list[Holding], days_held: dict, budget: float,
         k: int, keep: int, rebalance: int) -> dict:
    """Pure decision logic. ranked: symbols best-first. price: sym -> last close.
    days_held: sym -> trading days since buy. Returns {'sell', 'hold', 'buy'} lists of dicts."""
    rank = {s: i for i, s in enumerate(ranked)}
    sell, hold = [], []
    for h in held:
        r = rank.get(h.sym)
        young = days_held.get(h.sym, 0) < rebalance
        if young or (r is not None and r < keep):
            why = (f"held {days_held.get(h.sym, 0)} of {rebalance} days" if young
                   else f"still ranked #{r + 1} (keep while within top {keep})")
            hold.append({"sym": h.sym, "qty": h.qty, "rank": None if r is None else r + 1, "why": why})
        else:
            why = "no longer scored (left the top-100)" if r is None else f"dropped to #{r + 1}"
            sell.append({"sym": h.sym, "qty": h.qty, "rank": None if r is None else r + 1, "why": why})
    kept = {x["sym"] for x in hold}
    invested = sum(h.qty * price.get(h.sym, h.buy_price) for h in held if h.sym in kept)
    cash = max(budget - invested, 0.0)
    slots = k - len(hold)
    buy = []
    for s in ranked:
        if slots <= 0:
            break
        if s in kept or s not in price or not np.isfinite(price[s]) or price[s] <= 0:
            continue
        alloc = cash / slots
        qty = int(alloc // price[s])
        if qty < 1:
            continue
        fee = round_trip_fee(price[s], qty)
        buy.append({"sym": s, "qty": qty, "rank": rank[s] + 1, "price": price[s], "value": qty * price[s],
                    "fee": fee, "fee_pct": fee / (qty * price[s])})
        cash -= qty * price[s]
        slots -= 1
    return {"sell": sell, "hold": hold, "buy": buy, "cash_left": cash}


def busdays_since(d0: str, dates: list) -> int:
    return sum(1 for d in dates if str(d) > d0)


def score_today(update: bool):
    """Return (dates, syms, close, open, ranked symbols, score dict) for the latest day on disk."""
    from mlq.backtest import panel
    from mlq.baselines import load_prices
    from mlq.paper import signals
    from mlq.swing import make_ctx
    if update:
        from mlq.paper import update as upd
        print(upd.refresh_data(), flush=True)
        upd.rebuild_offline()
    p = load_prices()
    ctx = make_ctx()
    _, _, O = panel(p, "open")
    X, yd, M, names = signals.features(ctx, p)
    tag = signals.latest_model_tag()
    meta = json.loads((signals.MODEL_DIR / f"model_{tag}.json").read_text()) if tag else None
    age = (len(ctx.dates) - 1 - next((k for k, d in enumerate(ctx.dates) if str(d) >= meta["trained_through"]),
                                     len(ctx.dates) - 1)) if meta else 10**9
    if age > 126 or (meta and meta["features"] != names):
        print("retraining model (none, older than 126 trading days, or features changed) ...", flush=True)
        mdl, last = signals.fit_from(X, yd, M)
        tag = str(ctx.dates[-1])
        signals.save_model(mdl, names, ctx.dates[last], tag)
    booster, meta = signals.load_model(tag)
    i = len(ctx.dates) - 1
    sc = signals.score_day(booster, X[i], M[i], np.ones(len(ctx.syms), bool), ctx.syms)
    ranked = [s for s, v in sorted(sc.items(), key=lambda kv: -kv[1]) if np.isfinite(v)]
    return ctx, O, ranked, sc, meta


def append_log(rows: list[dict]):
    if not rows:
        return
    HOME.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def review():
    """Score logged BUY suggestions: return from the next open to the open 5 trading days later,
    versus the median of the top-100 over the same days (what the model is trained to beat)."""
    if not LOG.exists():
        print("no suggestions logged yet")
        return
    from mlq.backtest import panel
    from mlq.baselines import load_prices
    from mlq.swing import make_ctx
    p = load_prices()
    ctx = make_ctx()
    _, _, O = panel(p, "open")
    di = {str(d): i for i, d in enumerate(ctx.dates)}
    col = {s: j for j, s in enumerate(ctx.syms)}
    with open(LOG, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["action"] == "BUY"]
    seen, out = set(), []
    for r in rows:
        key = (r["date"], r["sym"])
        if key in seen or r["date"] not in di or r["sym"] not in col:
            continue
        seen.add(key)
        t = di[r["date"]]
        if t + 6 >= len(ctx.dates):
            out.append((r["date"], r["sym"], None, None))
            continue
        ret = O[t + 6] / O[t + 1] - 1
        m = ctx.members(t, 100)
        out.append((r["date"], r["sym"], float(ret[col[r["sym"]]]), float(np.nanmedian(np.where(m, ret, np.nan)))))
    done = [x for x in out if x[2] is not None and np.isfinite(x[2])]
    print(f"{'decided':<12}{'stock':<14}{'5-day ret':>10}{'top-100 median':>16}{'beat by':>9}")
    for d, s, r, m in out:
        if r is None:
            print(f"{d:<12}{s:<14}{'pending':>10}")
        else:
            print(f"{d:<12}{s:<14}{r:>10.2%}{m:>16.2%}{r - m:>9.2%}")
    if done:
        ex = np.array([r - m for _, _, r, m in done])
        print(f"\n{len(done)} finished picks: average beat {ex.mean():+.2%}, beat the median in "
              f"{(ex > 0).mean():.0%} of picks. Fewer than ~40 picks says almost nothing.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--update", action="store_true", help="refresh data before scoring")
    ap.add_argument("--budget", type=float, default=1000.0, help="total money for this strategy (Rs)")
    ap.add_argument("--k", type=int, default=10, help="number of stocks to hold (10+ recommended)")
    ap.add_argument("--keep", type=int, default=10, help="keep a holding while its rank is within this")
    ap.add_argument("--rebalance", type=int, default=5, help="trading days between decisions")
    ap.add_argument("--review", action="store_true", help="score past suggestions")
    ap.add_argument("--brokerage", type=float, help="your delivery brokerage per order, Rs "
                    "(default: Upstox standard Rs 20; use 0 if your plan has zero delivery brokerage)")
    ap.add_argument("--dp", type=float, help="your DP charge per sell, Rs incl. GST (default 23.6)")
    a = ap.parse_args()
    set_rates(a.brokerage, a.dp)
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # NaN-heavy feature maths
    if a.review:
        review()
        return
    ensure_holdings_file()
    ctx, O, ranked, sc, meta = score_today(a.update)
    D = ctx.dates[-1]
    i = len(ctx.dates) - 1
    price = {s: float(ctx.close[i, j]) for j, s in enumerate(ctx.syms) if np.isfinite(ctx.close[i, j])}
    held = read_holdings()
    days = {h.sym: busdays_since(h.buy_date, ctx.dates) for h in held}
    res = plan(ranked, price, held, days, a.budget, a.k, a.keep, a.rebalance)

    stale = (date.today() - D).days > MAX_STALE_DAYS
    print(f"\nSUGGESTIONS for the next open, from data through {D} (model trained through "
          f"{meta['trained_through']}). No orders are placed.\n")
    if stale:
        print(f"WARNING: data is {(date.today() - D).days} days old. Run with --update before trading.\n")
    print("\n".join(verdict(a.budget, a.k)) + "\n")
    for x in res["sell"]:
        print(f"  SELL {x['qty']} x {x['sym']}  ({x['why']})")
    for x in res["hold"]:
        print(f"  HOLD {x['qty']} x {x['sym']}  ({x['why']})")
    for x in res["buy"]:
        be = x["fee_pct"]
        print(f"  BUY  {x['qty']} x {x['sym']}  rank #{x['rank']}, last close Rs {x['price']:,.2f}, "
              f"cost Rs {x['value']:,.0f}; fees for the round trip about Rs {x['fee']:.0f} "
              f"({be:.1%}): the stock must rise {be:.1%} just to break even")
    if not (res["sell"] or res["hold"] or res["buy"]):
        print("  nothing to do: no top-ranked stock fits the budget (a single share costs more than "
              f"Rs {a.budget:,.0f} / {a.k})")
    print(f"\n  fees assumed: brokerage Rs {RATES.brk_delivery_flat:g}/order, DP Rs {RATES.dp_sell_delivery:g}/sell, "
          "STT 0.1% each side, stamp, exchange, GST (change with --brokerage / --dp)")
    print(f"  money not used: Rs {res['cash_left']:,.0f}")
    print("\n  Top 10 by model score today:", ", ".join(f"#{n + 1} {s} (Rs {price.get(s, float('nan')):,.0f})"
                                                     for n, s in enumerate(ranked[:10])))
    big = [x for x in res["buy"] if x["fee_pct"] > 0.01]
    if big:
        print("\n  NOTE: fees above 1% per round trip. In backtests the top pick beat the top-100 median by "
              "only about 0.4-0.5% per 5-day trade before fees (and noisily), so at this size fees are "
              "larger than the expected gain. Treat it as practice, not as a way to make money, until "
              "the budget is much larger.")
    print(f"\n  After you trade, edit {HOLDINGS} (sym,qty,buy_price,buy_date).")
    append_log([{"date": str(D), "action": act.upper(), "sym": x["sym"], "qty": x["qty"],
                 "rank": x.get("rank") or "", "close": round(price.get(x["sym"], math.nan), 2),
                 "budget": a.budget, "k": a.k}
                for act in ("sell", "hold", "buy") for x in res[act]])


if __name__ == "__main__":
    main()
