from mlq.paper.signals import rank_avg


def test_rank_avg_averages_ranks_on_common_names():
    a = {"A": 10.0, "B": 20.0, "C": 30.0, "X": 1.0}
    b = {"A": 0.3, "B": 0.2, "C": 0.1}
    out = rank_avg(a, b)
    assert set(out) == {"A", "B", "C"}                    # X only in one model -> dropped
    assert out == {"A": 0.5, "B": 0.5, "C": 0.5}           # opposite orders cancel


def test_rank_avg_agreeing_models_keep_order():
    a = {"A": 1.0, "B": 2.0, "C": 3.0}
    out = rank_avg(a, {k: v * 7 for k, v in a.items()})
    assert sorted(out, key=out.get) == ["A", "B", "C"]
