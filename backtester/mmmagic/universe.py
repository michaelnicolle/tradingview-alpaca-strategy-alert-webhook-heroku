"""Symbol universes: S&P 500, NASDAQ-listed, and Binance spot pairs.

Stock lists are bundled CSVs (backtester/universe/), sourced from the
open datasets/s-and-p-500-companies and datasets/nasdaq-listings projects —
these change slowly, so a static snapshot is fine for backtesting.
The Binance list is fetched live from exchangeInfo and cached in memory.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

import pandas as pd

UNIVERSE_DIR = Path(__file__).resolve().parent.parent / "universe"

_binance_cache: dict = {"ts": 0.0, "symbols": []}
_lock = threading.Lock()


def _load_csv(name: str) -> list[dict]:
    df = pd.read_csv(UNIVERSE_DIR / f"{name}.csv")
    return [{"symbol": r.symbol, "name": r.name} for r in df.itertuples()]


def sp500() -> list[dict]:
    return _load_csv("sp500")


def nasdaq() -> list[dict]:
    return _load_csv("nasdaq")


def binance(quote: str = "USDT", ttl: float = 3600.0) -> list[dict]:
    """All TRADING spot pairs with the given quote asset, e.g. BTCUSDT."""
    with _lock:
        if time.time() - _binance_cache["ts"] < ttl and _binance_cache["symbols"]:
            return _binance_cache["symbols"]
    req = urllib.request.Request(
        "https://api.binance.com/api/v3/exchangeInfo",
        headers={"User-Agent": "mmmagic-backtester"})
    with urllib.request.urlopen(req, timeout=30) as r:
        info = json.loads(r.read())
    syms = [{"symbol": s["symbol"], "name": f"{s['baseAsset']}/{s['quoteAsset']}"}
            for s in info["symbols"]
            if s.get("status") == "TRADING" and s.get("quoteAsset") == quote
            and s.get("isSpotTradingAllowed", True)]
    syms.sort(key=lambda x: x["symbol"])
    with _lock:
        _binance_cache.update(ts=time.time(), symbols=syms)
    return syms


def get(universe: str) -> list[dict]:
    if universe == "sp500":
        return sp500()
    if universe == "nasdaq":
        return nasdaq()
    if universe == "binance":
        return binance()
    raise ValueError(f"unknown universe {universe!r}")
