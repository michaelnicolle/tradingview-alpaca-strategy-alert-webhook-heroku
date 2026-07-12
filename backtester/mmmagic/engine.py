"""Bar-by-bar backtest engine matching the Pine strategy's execution model.

Semantics mirrored from mmmagic_strategy.pinescript:
  * signals evaluated on confirmed bar close; entry fills at that close
    (process_orders_on_close=true)
  * ATR stop and R:R limit target attached at entry, active from the NEXT bar
  * pyramiding=0; an opposite entry signal reverses the position
  * risk-% sizing off current equity

Deliberate deviations (documented, all conservative):
  * if stop AND target are both inside one bar, the STOP fills first
  * gap through a stop fills at the bar's open, not the stop price
  * position notional is capped at equity (no leverage)
  * per-side fee applied (Pine default was 0)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WARMUP = 150  # bars discarded so recursive indicators fully converge


@dataclass
class Trade:
    side: str
    entry_time: object
    entry: float
    qty: float
    stop: float
    target: float
    exit_time: object = None
    exit: float = 0.0
    reason: str = ""
    pnl: float = 0.0
    r_multiple: float = 0.0
    bars_held: int = 0


def run_backtest(df: pd.DataFrame, long_sig: pd.Series, short_sig: pd.Series,
                 atr_series: pd.Series, *, initial_capital: float = 10_000.0,
                 risk_perc: float = 1.0, atr_mult: float = 2.0, rr_mult: float = 2.0,
                 fee_perc: float = 0.05, fractional: bool = True) -> dict:
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    idx = df.index
    ls = long_sig.to_numpy(bool)
    ss = short_sig.to_numpy(bool)
    atr = atr_series.to_numpy(float)
    fee = fee_perc / 100.0

    equity = initial_capital
    equity_curve = np.full(len(c), np.nan)
    trades: list[Trade] = []
    pos: Trade | None = None
    entry_i = -1

    def close_trade(t: Trade, i: int, px: float, reason: str):
        nonlocal equity, pos
        gross = (px - t.entry) * t.qty if t.side == "long" else (t.entry - px) * t.qty
        fees = (t.entry + px) * t.qty * fee
        t.pnl = gross - fees
        risk = abs(t.entry - t.stop) * t.qty
        t.r_multiple = t.pnl / risk if risk > 0 else 0.0
        t.exit, t.exit_time, t.reason = px, idx[i], reason
        t.bars_held = i - entry_i
        equity += t.pnl
        trades.append(t)
        pos = None

    def open_trade(side: str, i: int):
        nonlocal pos, entry_i
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            return
        stop_dist = a * atr_mult
        px = c[i]
        qty = (equity * risk_perc / 100.0) / stop_dist
        qty = min(qty, equity / px)  # no leverage
        if not fractional:
            qty = float(int(qty))
        if qty <= 0:
            return
        if side == "long":
            stop, target = px - stop_dist, px + stop_dist * rr_mult
        else:
            stop, target = px + stop_dist, px - stop_dist * rr_mult
        pos = Trade(side, idx[i], px, qty, stop, target)
        entry_i = i

    start = min(WARMUP, len(c) - 1)
    for i in range(start, len(c)):
        # 1) manage open position intrabar (orders live from bar after entry)
        if pos is not None and i > entry_i:
            if pos.side == "long":
                if o[i] <= pos.stop:
                    close_trade(pos, i, o[i], "stop_gap")
                elif l[i] <= pos.stop:
                    close_trade(pos, i, pos.stop, "stop")
                elif h[i] >= pos.target:
                    close_trade(pos, i, pos.target, "target")
            else:
                if o[i] >= pos.stop:
                    close_trade(pos, i, o[i], "stop_gap")
                elif h[i] >= pos.stop:
                    close_trade(pos, i, pos.stop, "stop")
                elif l[i] <= pos.target:
                    close_trade(pos, i, pos.target, "target")

        # 2) entries / reversals on this bar's close
        if ls[i] or ss[i]:
            want = "long" if ls[i] else "short"
            if pos is not None and pos.side != want:
                close_trade(pos, i, c[i], "reverse")
            if pos is None:
                open_trade(want, i)

        # mark-to-market equity
        mtm = equity
        if pos is not None:
            unreal = (c[i] - pos.entry) * pos.qty if pos.side == "long" else (pos.entry - c[i]) * pos.qty
            mtm += unreal
        equity_curve[i] = mtm

    # force-close any open position at the last bar for clean accounting
    if pos is not None:
        close_trade(pos, len(c) - 1, c[-1], "end_of_data")
        equity_curve[-1] = equity

    return {"trades": trades, "equity_curve": pd.Series(equity_curve, index=idx),
            "final_equity": equity, "initial_capital": initial_capital}
