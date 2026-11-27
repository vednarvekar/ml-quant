from datetime import date

import polars as pl

from mlq import macro_features as mf


def test_us_value_only_used_on_later_indian_dates(tmp_path, monkeypatch):
    (tmp_path / "raw" / "fred").mkdir(parents=True)
    pl.DataFrame({"date": [date(2024, 1, 2), date(2024, 1, 3)], "nasdaq": [100.0, 110.0]}).write_parquet(
        tmp_path / "raw" / "fred" / "nasdaq.parquet")
    monkeypatch.setattr(mf, "DATA", tmp_path)
    v = mf._lagged("nasdaq", "nasdaq", [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)])
    assert v[0] != v[0]            # NaN: the US close of Jan 2 happens after India's Jan 2 close
    assert v[1] == 100.0           # India Jan 3 sees US Jan 2
    assert v[2] == 110.0
