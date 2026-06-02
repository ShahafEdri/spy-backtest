import pandas as pd
import pytest

from data.fetcher import fetch_spy


def test_fetch_returns_dataframe():
    df = fetch_spy("2020-01-01", "2020-06-01")
    assert isinstance(df, pd.DataFrame)


def test_required_columns():
    df = fetch_spy("2020-01-01", "2020-06-01")
    assert set(["Open", "High", "Low", "Close", "Volume"]).issubset(df.columns)


def test_no_nan_close():
    df = fetch_spy("2020-01-01", "2020-06-01")
    assert df["Close"].isna().sum() == 0


def test_close_positive():
    df = fetch_spy("2020-01-01", "2020-06-01")
    assert (df["Close"] > 0).all()


def test_no_weekends():
    df = fetch_spy("2020-01-01", "2020-06-01")
    assert (df.index.dayofweek < 5).all()


def test_datetimeindex_timezone_naive():
    df = fetch_spy("2020-01-01", "2020-06-01")
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tz is None


def test_cache_used_on_second_call(tmp_path, monkeypatch):
    import data.fetcher as fetcher_mod

    monkeypatch.setattr(fetcher_mod, "CACHE_DIR", tmp_path)
    df1 = fetcher_mod.fetch_spy("2020-01-01", "2020-03-01")
    df2 = fetcher_mod.fetch_spy("2020-01-01", "2020-03-01")
    pd.testing.assert_frame_equal(df1, df2)


def test_force_refresh(tmp_path, monkeypatch):
    import data.fetcher as fetcher_mod

    monkeypatch.setattr(fetcher_mod, "CACHE_DIR", tmp_path)
    df1 = fetcher_mod.fetch_spy("2020-01-01", "2020-03-01")
    df2 = fetcher_mod.fetch_spy("2020-01-01", "2020-03-01", force_refresh=True)
    pd.testing.assert_frame_equal(df1, df2)
