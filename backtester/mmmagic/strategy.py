"""MMMagic signal generation — a faithful port of mmmagic_strategy.pinescript.

compute_signals() is run once per (symbol, timeframe); the cheap boolean
combination of confluence filters happens per config in build_entries().
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import indicators as ta


@dataclass
class MMMagicParams:
    ob: int = 80
    os: int = 20
    # Stoch RSI
    rsi_len: int = 14
    stoch_len: int = 14
    smooth_k: int = 6
    smooth_d: int = 3
    # DSS
    pds: int = 24
    ema_len: int = 10
    trigger_len: int = 5
    # Guppy
    guppy_rsi_len: int = 14
    guppy_ma: str = "ALMA"
    guppy_lens: tuple = tuple(range(14, 30))  # 14..29
    # Magic Q
    magicq_len: int = 27
    # Risk
    atr_len: int = 14
    atr_mult: float = 2.0
    rr_mult: float = 2.0
    risk_perc: float = 1.0


def compute_signals(df: pd.DataFrame, p: MMMagicParams | None = None) -> pd.DataFrame:
    """df: columns open, high, low, close, volume; DatetimeIndex."""
    p = p or MMMagicParams()
    c, h, l, o = df["close"], df["high"], df["low"], df["open"]
    out = pd.DataFrame(index=df.index)

    # ---- Stoch RSI
    r = ta.rsi(c, p.rsi_len)
    k = ta.sma(ta.stoch(r, r, r, p.stoch_len), p.smooth_k)
    d = ta.sma(k, p.smooth_d)
    out["stoch_k"], out["stoch_d"] = k, d
    out["stoch_bull"] = k > d
    out["stoch_bear"] = k < d

    # ---- MMMagic DSS
    pre = ta.ema(ta.stoch(c, h, l, p.pds), p.ema_len)
    dss = ta.ema(ta.stoch(pre, pre, pre, p.pds), p.ema_len)
    trig = ta.ema(dss, p.trigger_len)
    out["dss"], out["trigger"] = dss, trig
    out["dss_long"] = ta.crossover(dss, trig) & (trig < p.os)
    out["dss_short"] = ta.crossunder(dss, trig) & (trig > p.ob)

    # ---- RSI Guppy stack (16 MAs on RSI)
    gsrc = ta.rsi(c, p.guppy_rsi_len)
    mas = [ta.get_ma(gsrc, n, p.guppy_ma, vol=df.get("volume")) for n in p.guppy_lens]
    bull = pd.Series(True, index=df.index)
    bear = pd.Series(True, index=df.index)
    for a, b in zip(mas, mas[1:]):
        bull &= a > b
        bear &= a < b
    out["guppy_bull"], out["guppy_bear"] = bull, bear

    # ---- Magic Q (banker fund flow)
    ll = l.rolling(p.magicq_len).min()
    hh = h.rolling(p.magicq_len).max()
    sto_base = (c - ll) / (hh - ll).where((hh - ll) != 0) * 100
    fund = (3 * ta.xsa(sto_base, 5, 1) - 2 * ta.xsa(ta.xsa(sto_base, 5, 1), 3, 1) - 50) * 1.032 + 50
    typ = (2 * c + h + l + o) / 5
    lol, hoh = l.rolling(34).min(), h.rolling(34).max()
    bbl = ta.ema((typ - lol) / (hoh - lol).where((hoh - lol) != 0) * 100, 13)
    out["magicq_bull"] = fund >= bbl
    out["magicq_bear"] = ~out["magicq_bull"]

    # ---- Risk inputs
    out["atr"] = ta.atr(df, p.atr_len)
    return out


@dataclass
class Config:
    """One strategy variant in the grid."""
    name: str
    mode: str = "trend"           # "trend" | "meanrev"
    use_guppy: bool = False
    use_magicq: bool = False
    use_stochrsi: bool = False


DEFAULT_CONFIGS = [
    Config("meanrev_raw", mode="meanrev"),
    Config("tf_guppy", use_guppy=True),
    Config("tf_magicq", use_magicq=True),
    Config("tf_guppy_magicq", use_guppy=True, use_magicq=True),
    Config("tf_stochrsi", use_stochrsi=True),
]


def build_entries(sig: pd.DataFrame, cfg: Config) -> tuple[pd.Series, pd.Series]:
    """Combine the primary DSS trigger with the config's confluence gates."""
    long_ok = pd.Series(True, index=sig.index)
    short_ok = pd.Series(True, index=sig.index)
    if cfg.mode == "trend":
        if cfg.use_guppy:
            long_ok &= sig["guppy_bull"]
            short_ok &= sig["guppy_bear"]
        if cfg.use_magicq:
            long_ok &= sig["magicq_bull"]
            short_ok &= sig["magicq_bear"]
        if cfg.use_stochrsi:
            long_ok &= sig["stoch_bull"]
            short_ok &= sig["stoch_bear"]
    return (sig["dss_long"] & long_ok).fillna(False), (sig["dss_short"] & short_ok).fillna(False)
