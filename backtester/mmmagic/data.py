"""Data loading and (optional, local-machine) fetching.

Bundled data lives in backtester/data/*.csv.gz with normalized columns:
    time (ISO-8601 UTC), open, high, low, close, volume

The fetch_* helpers are for running the bot on your own machine where
Binance / Yahoo endpoints are reachable — they let you extend the sweep to
current data and more symbols/timeframes. Each writes the same normalized
CSV format into the data dir. (These hosts are typically blocked inside
restricted CI/cloud sandboxes; the bundled data keeps the bot runnable
anywhere.)
"""
from __future__ import annotations

import io
import json
import time as _time
import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

RESAMPLE_MAP = {"5min": "5min", "15m": "15min", "30m": "30min", "1h": "1h",
                "2h": "2h", "4h": "4h", "1d": "1D", "3d": "3D", "1w": "1W"}


def list_datasets() -> list[str]:
    return sorted(p.name.replace(".csv.gz", "") for p in DATA_DIR.glob("*.csv.gz"))


def load(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.csv.gz"
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.set_index("time").sort_index()
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    rule = RESAMPLE_MAP.get(rule, rule)
    out = df.resample(rule).agg(open=("open", "first"), high=("high", "max"),
                                low=("low", "min"), close=("close", "last"),
                                volume=("volume", "sum"))
    return out.dropna(subset=["open", "high", "low", "close"])


def save(df: pd.DataFrame, name: str) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.csv.gz"
    df.reset_index().rename(columns={"index": "time"}).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Local-machine fetchers (require open network access to these hosts)
# ---------------------------------------------------------------------------

def fetch_binance(symbol: str = "BTCUSDT", interval: str = "1h",
                  limit_batches: int = 10) -> pd.DataFrame:
    """Public Binance klines, paginated backwards. ~1000 bars per batch."""
    url = "https://api.binance.com/api/v3/klines"
    frames, end = [], None
    for _ in range(limit_batches):
        q = f"?symbol={symbol}&interval={interval}&limit=1000"
        if end:
            q += f"&endTime={end}"
        with urllib.request.urlopen(url + q, timeout=30) as r:
            rows = json.loads(r.read())
        if not rows:
            break
        frames.append(rows)
        end = rows[0][0] - 1
        _time.sleep(0.2)
    rows = [r for batch in reversed(frames) for r in batch]
    df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume",
                                     *[f"x{i}" for i in range(6)]])
    df["time"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    return df.set_index("time")[["open", "high", "low", "close", "volume"]].astype(float)


YAHOO_RANGES = {"15m": "60d", "30m": "60d", "1h": "730d", "1d": "max"}


def fetch_yahoo(symbol: str = "AAPL", interval: str = "1d") -> pd.DataFrame:
    """Yahoo Finance chart API (no key). Intraday depth is limited by Yahoo:
    15m/30m -> 60 days, 1h -> 2 years, 1d -> full history."""
    if interval not in YAHOO_RANGES:
        raise ValueError(f"interval must be one of {list(YAHOO_RANGES)}")
    rng = YAHOO_RANGES[interval]
    yh_int = "60m" if interval == "1h" else interval
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           f"?interval={yh_int}&range={rng}&events=split&includeAdjustedClose=true")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (mmmagic-backtester)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        payload = json.loads(r.read())
    res = payload.get("chart", {}).get("result")
    if not res:
        raise ValueError(f"Yahoo returned no data for {symbol}: "
                         f"{payload.get('chart', {}).get('error')}")
    res = res[0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"time": pd.to_datetime(res["timestamp"], unit="s", utc=True),
                       "open": q["open"], "high": q["high"], "low": q["low"],
                       "close": q["close"], "volume": q["volume"]}).dropna()
    df = df.set_index("time").astype(float)
    # daily data is raw prices: back-adjust splits so old bars are comparable
    splits = res.get("events", {}).get("splits", {})
    if interval == "1d" and splits:
        for s in splits.values():
            ratio = s["denominator"] / s["numerator"]  # e.g. 1/4 for a 4:1 split
            ts = pd.to_datetime(s["date"], unit="s", utc=True)
            mask = df.index < ts
            df.loc[mask, ["open", "high", "low", "close"]] *= ratio
            df.loc[mask, "volume"] /= ratio
    return df


def fetch_stooq_daily(symbol: str = "aapl.us") -> pd.DataFrame:
    """Free daily stock data from stooq.com (no key needed)."""
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    with urllib.request.urlopen(url, timeout=30) as r:
        df = pd.read_csv(io.BytesIO(r.read()))
    df.columns = [c.lower() for c in df.columns]
    df["time"] = pd.to_datetime(df["date"], utc=True)
    df["volume"] = df.get("volume", 0)
    return df.set_index("time")[["open", "high", "low", "close", "volume"]].astype(float)
