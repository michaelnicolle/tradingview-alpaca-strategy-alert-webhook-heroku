"""Pine-Script-faithful indicator implementations.

Each function mirrors the corresponding Pine v5 `ta.*` built-in closely
enough that signals generated here match TradingView after a warmup
period (recursive filters converge; we discard the first WARMUP bars of
any backtest, see engine.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    # Pine seeds the recursion with the first value of the series.
    return s.ewm(span=n, adjust=False).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    # Pine's ta.rma (Wilder). Seeded with the SMA of the first n values.
    alpha = 1.0 / n
    out = s.copy().astype(float)
    seed = s.rolling(n).mean()
    vals = s.to_numpy(dtype=float)
    res = np.full(len(vals), np.nan)
    prev = np.nan
    seed_vals = seed.to_numpy()
    for i in range(len(vals)):
        if np.isnan(prev):
            if not np.isnan(seed_vals[i]):
                prev = seed_vals[i]
                res[i] = prev
        else:
            prev = alpha * vals[i] + (1 - alpha) * prev
            res[i] = prev
    out[:] = res
    return out


def wma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)


def hma(s: pd.Series, n: int) -> pd.Series:
    half = max(1, n // 2)
    root = max(1, int(np.sqrt(n)))
    return wma(2 * wma(s, half) - wma(s, n), root)


def vwma(s: pd.Series, vol: pd.Series, n: int) -> pd.Series:
    return (s * vol).rolling(n).mean() / vol.rolling(n).mean()


def swma(s: pd.Series) -> pd.Series:
    w = np.array([1, 2, 2, 1], dtype=float) / 6.0
    return s.rolling(4).apply(lambda x: np.dot(x, w), raw=True)


def alma(s: pd.Series, n: int, offset: float = 0.85, sigma: float = 6.0) -> pd.Series:
    # Pine ta.alma: gaussian-weighted window, offset toward recent bars.
    m = offset * (n - 1)
    sd = n / sigma
    i = np.arange(n)
    w = np.exp(-((i - m) ** 2) / (2 * sd * sd))
    w /= w.sum()
    vals = s.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    if len(vals) >= n:
        # np.convolve with reversed weights == dot(window, w) per position
        conv = np.convolve(vals, w[::-1], mode="valid")
        out[n - 1:] = conv
    res = pd.Series(out, index=s.index)
    # propagate NaNs from input (rare; keeps warmup honest)
    return res


def stoch(close: pd.Series, high: pd.Series, low: pd.Series, n: int) -> pd.Series:
    ll = low.rolling(n).min()
    hh = high.rolling(n).max()
    rng = hh - ll
    return 100 * (close - ll) / rng.where(rng != 0)


def rsi(s: pd.Series, n: int) -> pd.Series:
    delta = s.diff()
    up = rma(delta.clip(lower=0), n)
    down = rma((-delta).clip(lower=0), n)
    out = 100 - 100 / (1 + up / down.where(down != 0))
    out = out.where(down != 0, 100.0)
    out = out.where(up != 0, other=out)  # up==0 handled by formula (rsi->0)
    return out


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift()
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def xsa(src: pd.Series, length: int, wei: float) -> pd.Series:
    """The Magic Q custom smoother from the MMMagic script (China-style XSA)."""
    vals = src.to_numpy(dtype=float)
    n = len(vals)
    sumf = np.zeros(n)
    out = np.full(n, np.nan)
    for i in range(n):
        prev_sum = sumf[i - 1] if i > 0 else 0.0
        drop = vals[i - length] if i - length >= 0 else 0.0
        drop = 0.0 if np.isnan(drop) else drop
        cur = 0.0 if np.isnan(vals[i]) else vals[i]
        sumf[i] = prev_sum - drop + cur
        ma = sumf[i] / length if i - length >= 0 else np.nan
        prev_out = out[i - 1] if i > 0 else np.nan
        if np.isnan(prev_out):
            out[i] = ma
        elif not np.isnan(vals[i]):
            out[i] = (vals[i] * wei + prev_out * (length - wei)) / length
        else:
            out[i] = prev_out
    return pd.Series(out, index=src.index)


def crossover(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a > b) & (a.shift() <= b.shift())


def crossunder(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a < b) & (a.shift() >= b.shift())


def get_ma(s: pd.Series, n: int, kind: str, vol: pd.Series | None = None) -> pd.Series:
    kind = kind.upper()
    if kind == "SMA":
        return sma(s, n)
    if kind == "EMA":
        return ema(s, n)
    if kind in ("SMMA", "RMA", "SMMA (RMA)"):
        return rma(s, n)
    if kind == "WMA":
        return wma(s, n)
    if kind == "VWMA":
        if vol is None:
            raise ValueError("VWMA needs volume")
        return vwma(s, vol, n)
    if kind == "HMA":
        return hma(s, n)
    if kind == "ALMA":
        return alma(s, n)
    if kind == "SWMA":
        return swma(s)
    raise ValueError(f"unknown MA type {kind}")
