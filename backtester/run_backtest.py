#!/usr/bin/env python3
"""MMMagic grid backtester.

Sweeps every bundled dataset across timeframes and strategy configs, writes
results/summary.csv and results/report.md.

Usage:
    python run_backtest.py                 # full grid
    python run_backtest.py --min-trades 15 # ranking threshold
    python run_backtest.py --datasets BTCUSD_daily SPY_daily
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mmmagic import data as D
from mmmagic import strategy as S
from mmmagic.engine import run_backtest, WARMUP
from mmmagic.metrics import summarize

RESULTS = Path(__file__).resolve().parent / "results"

# Which resampled timeframes make sense for each dataset's native resolution.
TF_BY_NATIVE = {
    "1m":  ["5min", "15m", "1h"],
    "5m":  ["15m", "30m", "1h", "2h", "4h"],
    "15m": ["15m", "30m", "1h", "4h"],
    "30m": ["30m", "1h", "2h"],
    "1h":  ["1h", "2h", "4h", "1d"],
    "4h":  ["4h", "1d"],
    "1d":  ["1d", "3d", "1w"],
}
MIN_BARS = WARMUP + 60  # need warmup + a meaningful trading window

FEES = {"crypto": 0.10, "stock": 0.02}  # per-side %, taker-ish vs commission+slippage


def native_tf(name: str) -> str:
    return name.rsplit("_", 1)[-1]


def asset_class(name: str) -> str:
    # datasets fetched via the web UI carry an explicit market marker
    if "-bin_" in name:
        return "crypto"
    if "-us_" in name:
        return "stock"
    return "crypto" if any(k in name.upper() for k in
                           ("BTC", "ETH", "XRP", "LTC", "ADA", "XLM", "XMR",
                            "TRX", "ZEC", "DASH", "ETC", "NXT")) else "stock"


def run_grid(dataset_names: list[str]) -> pd.DataFrame:
    rows = []
    for name in dataset_names:
        raw = D.load(name)
        nat = native_tf(name)
        fee = FEES[asset_class(name)]
        for tf in TF_BY_NATIVE.get(nat, [nat]):
            df = raw if tf == nat else D.resample(raw, tf)
            if len(df) < MIN_BARS:
                continue
            sig = S.compute_signals(df)
            for cfg in S.DEFAULT_CONFIGS:
                longs, shorts = S.build_entries(sig, cfg)
                res = run_backtest(df, longs, shorts, sig["atr"], fee_perc=fee,
                                   fractional=asset_class(name) == "crypto")
                m = summarize(res, df)
                rows.append({"dataset": name, "asset": asset_class(name),
                             "timeframe": tf, "config": cfg.name, "bars": len(df),
                             **m})
                print(f"  {name:22s} {tf:5s} {cfg.name:18s} "
                      f"trades={m['n_trades']:4d} win%={m['win_rate']!s:6s} "
                      f"PF={m['profit_factor']!s:6s} expR={m['expectancy_r']!s:7s} "
                      f"ret%={m['net_return_pct']!s:8s} dd%={m['max_dd_pct']}")
    return pd.DataFrame(rows)


def write_report(df: pd.DataFrame, min_trades: int) -> None:
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "summary.csv", index=False)

    ranked = df[df["n_trades"] >= min_trades].copy()
    ranked = ranked.sort_values("expectancy_r", ascending=False)

    lines = ["# MMMagic Grid Backtest Report", ""]
    lines.append(f"Grid: {df['dataset'].nunique()} datasets x timeframes x "
                 f"{df['config'].nunique()} configs = {len(df)} runs. "
                 f"Ranking requires >= {min_trades} trades.")
    lines.append("")
    lines.append("## Top 15 by expectancy (R per trade)")
    lines.append("")
    cols = ["dataset", "timeframe", "config", "n_trades", "win_rate",
            "profit_factor", "expectancy_r", "oos_expectancy_r", "oos_n",
            "net_return_pct", "max_dd_pct", "buyhold_pct"]
    lines.append(ranked[cols].head(15).to_markdown(index=False))
    lines.append("")
    lines.append("## Bottom 10 (what NOT to trade)")
    lines.append("")
    lines.append(ranked[cols].tail(10).to_markdown(index=False))
    lines.append("")
    lines.append("## Aggregates")
    lines.append("")
    for dim in ("config", "timeframe", "asset"):
        agg = (df[df["n_trades"] >= min_trades]
               .groupby(dim)
               .agg(runs=("n_trades", "size"), trades=("n_trades", "sum"),
                    mean_expectancy_r=("expectancy_r", "mean"),
                    mean_win_rate=("win_rate", "mean"),
                    mean_pf=("profit_factor", lambda s: s.replace([float("inf")], pd.NA).mean()))
               .round(3).reset_index())
        lines.append(f"### By {dim}")
        lines.append("")
        lines.append(agg.to_markdown(index=False))
        lines.append("")
    (RESULTS / "report.md").write_text("\n".join(lines))
    print(f"\nWrote {RESULTS/'summary.csv'} and {RESULTS/'report.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--min-trades", type=int, default=15)
    args = ap.parse_args()

    names = args.datasets or D.list_datasets()
    if not names:
        sys.exit("No datasets found in backtester/data/. See data/README.md.")
    print(f"Running grid over {len(names)} datasets: {', '.join(names)}\n")
    df = run_grid(names)
    write_report(df, args.min_trades)


if __name__ == "__main__":
    main()
