import logging
import warnings
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent / "cache"


def fetch_spy(
    start: str,
    end: str,
    interval: str = "1d",
    force_refresh: bool = False,
) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"SPY_{start}_{end}_{interval}.parquet"

    if cache_path.exists() and not force_refresh:
        df = pd.read_parquet(cache_path)
        return _validate(df, interval)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download("SPY", start=start, end=end, interval=interval, auto_adjust=True, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)

    df.to_parquet(cache_path)
    return _validate(df, interval)


def _validate(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    df = df.dropna(subset=["Close"])

    if interval == "1d":
        df = df[df.index.dayofweek < 5]

    if (df["Close"] <= 0).any():
        raise ValueError("Close price must be > 0 for all rows")

    if interval == "1d" and len(df) > 1:
        gaps = df.index.to_series().diff().dt.days.dropna()
        max_gap_days = 7  # 5 trading days ≈ 7 calendar days
        large_gaps = gaps[gaps > max_gap_days]
        if not large_gaps.empty:
            logger.warning(
                "Data has %d gap(s) larger than 5 consecutive trading days: %s",
                len(large_gaps),
                large_gaps.index.tolist(),
            )

    return df
