from mlq.suggest import Holding, plan, round_trip_fee

PRICE = {"A": 100.0, "B": 400.0, "C": 900.0, "D": 50.0, "E": 2000.0}


def test_buy_top_affordable_whole_shares():
    r = plan(["E", "C", "A"], PRICE, [], {}, 1000, k=1, keep=10, rebalance=5)
    assert r["buy"][0]["sym"] == "C" and r["buy"][0]["qty"] == 1     # E (Rs 2000) does not fit
    assert abs(r["cash_left"] - 100) < 1e-9


def test_split_budget_across_k():
    r = plan(["A", "B", "D"], PRICE, [], {}, 1000, k=2, keep=10, rebalance=5)
    assert [(x["sym"], x["qty"]) for x in r["buy"]] == [("A", 5), ("B", 1)]


def test_hold_while_young_even_if_rank_drops():
    h = [Holding("A", 5, 100, "2026-11-18")]
    r = plan(["B", "C", "D"], PRICE, h, {"A": 2}, 1000, k=1, keep=2, rebalance=5)
    assert [x["sym"] for x in r["hold"]] == ["A"] and not r["sell"] and not r["buy"]


def test_sell_when_out_of_keep_and_rebuy():
    h = [Holding("A", 5, 100, "2026-11-10")]
    ranked = ["B", "C", "D", "A"]
    r = plan(ranked, PRICE, h, {"A": 6}, 1000, k=1, keep=2, rebalance=5)
    assert r["sell"][0]["sym"] == "A" and r["buy"][0]["sym"] == "B"


def test_keep_within_hysteresis():
    h = [Holding("A", 5, 100, "2026-11-10")]
    r = plan(["B", "A", "C"], PRICE, h, {"A": 6}, 1000, k=1, keep=2, rebalance=5)
    assert r["hold"][0]["sym"] == "A" and not r["buy"]


def test_fee_is_large_for_tiny_trade():
    assert round_trip_fee(900, 1) / 900 > 0.03          # flat brokerage + DP charge dominate
    assert round_trip_fee(900, 1000) / 900_000 < 0.005
