"""Performance metrics for a backtest result."""
from __future__ import annotations

import numpy as np
import pandas as pd


def summarize(result: dict, df: pd.DataFrame, holdout_frac: float = 0.3) -> dict:
    trades = result["trades"]
    ec = result["equity_curve"].dropna()
    init = result["initial_capital"]

    out: dict = {"n_trades": len(trades)}
    if not trades:
        out.update(win_rate=np.nan, profit_factor=np.nan, expectancy_r=np.nan,
                   net_return_pct=0.0, max_dd_pct=0.0, buyhold_pct=np.nan,
                   avg_bars_held=np.nan, oos_expectancy_r=np.nan, oos_n=0)
        return out

    pnls = np.array([t.pnl for t in trades])
    rs = np.array([t.r_multiple for t in trades])
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]

    out["win_rate"] = round(100 * len(wins) / len(pnls), 1)
    gp, gl = wins.sum(), -losses.sum()
    out["profit_factor"] = round(gp / gl, 2) if gl > 0 else np.inf
    out["expectancy_r"] = round(rs.mean(), 3)
    out["net_return_pct"] = round(100 * (result["final_equity"] / init - 1), 1)

    peak = ec.cummax()
    out["max_dd_pct"] = round(100 * ((ec - peak) / peak).min(), 1)

    c = df["close"].dropna()
    out["buyhold_pct"] = round(100 * (c.iloc[-1] / c.iloc[0] - 1), 1)
    out["avg_bars_held"] = round(float(np.mean([t.bars_held for t in trades])), 1)

    # out-of-sample check: trades whose ENTRY falls in the last `holdout_frac`
    # of the data window (time-based split)
    tspan = df.index[-1] - df.index[0]
    cutoff = df.index[-1] - tspan * holdout_frac
    oos = [t for t in trades if t.entry_time >= cutoff]
    out["oos_n"] = len(oos)
    out["oos_expectancy_r"] = round(float(np.mean([t.r_multiple for t in oos])), 3) if oos else np.nan
    return out
