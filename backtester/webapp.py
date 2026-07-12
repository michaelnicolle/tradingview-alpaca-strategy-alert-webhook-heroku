#!/usr/bin/env python3
"""MMMagic backtesting dashboard.

A small Flask app around the backtester: run single backtests with custom
risk parameters, or fire the full grid sweep in the background and get a
ranked table. Nothing is persisted — every run is computed fresh in memory.

Run locally:
    pip install -r requirements.txt
    python webapp.py                       # http://localhost:5050

Production (Railway/Heroku, root directory = backtester/):
    gunicorn -w 1 --threads 8 webapp:app

Optional env:
    DISCORD_WEBHOOK_URL  — if set, sweep completions post the top-10 table
    PORT                 — listen port (default 5050)
"""
from __future__ import annotations

import os
import threading
import traceback
from collections import OrderedDict

from flask import Flask, jsonify, render_template, request

from mmmagic import data as D
from mmmagic import strategy as S
from mmmagic.engine import run_backtest as engine_run
from mmmagic.metrics import summarize
from run_backtest import FEES, TF_BY_NATIVE, asset_class, native_tf

app = Flask(__name__)

# ---------------------------------------------------------------------------
# signal cache: computing indicators is the slow part; combining configs is
# cheap. Keyed by (dataset, timeframe, ob, os). Bounded LRU-ish.
# ---------------------------------------------------------------------------
_CACHE_MAX = 32
_sig_cache: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()


def get_frames(dataset: str, tf: str, ob: int, os_: int):
    key = (dataset, tf, ob, os_)
    with _cache_lock:
        if key in _sig_cache:
            _sig_cache.move_to_end(key)
            return _sig_cache[key]
    raw = D.load(dataset)
    df = raw if tf == native_tf(dataset) else D.resample(raw, tf)
    sig = S.compute_signals(df, S.MMMagicParams(ob=ob, os=os_))
    with _cache_lock:
        _sig_cache[key] = (df, sig)
        while len(_sig_cache) > _CACHE_MAX:
            _sig_cache.popitem(last=False)
    return df, sig


CONFIGS = {c.name: c for c in S.DEFAULT_CONFIGS}


def _params(body: dict) -> dict:
    return {
        "ob": int(body.get("ob", 80)),
        "os": int(body.get("os", 20)),
        "risk_perc": float(body.get("risk_perc", 1.0)),
        "atr_mult": float(body.get("atr_mult", 2.0)),
        "rr_mult": float(body.get("rr_mult", 2.0)),
        "fee_perc": body.get("fee_perc"),  # None -> per-asset default
    }


def run_one(dataset: str, tf: str, config: str, p: dict) -> dict:
    df, sig = get_frames(dataset, tf, p["ob"], p["os"])
    if len(df) < 210:
        raise ValueError(f"{dataset}@{tf}: only {len(df)} bars (need 210+)")
    cfg = CONFIGS[config]
    longs, shorts = S.build_entries(sig, cfg)
    fee = p["fee_perc"]
    fee = FEES[asset_class(dataset)] if fee in (None, "") else float(fee)
    res = engine_run(df, longs, shorts, sig["atr"], risk_perc=p["risk_perc"],
                     atr_mult=p["atr_mult"], rr_mult=p["rr_mult"], fee_perc=fee,
                     fractional=asset_class(dataset) == "crypto")
    m = summarize(res, df)
    m = {k: (None if v != v else (None if v in (float("inf"), -float("inf")) else v))
         for k, v in m.items()}  # NaN/inf -> null for JSON
    return {"df": df, "res": res, "metrics": m, "fee": fee}


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------

@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/meta")
def meta():
    datasets = {}
    for name in D.list_datasets():
        nat = native_tf(name)
        datasets[name] = {"timeframes": TF_BY_NATIVE.get(nat, [nat]),
                          "asset": asset_class(name),
                          "default_fee": FEES[asset_class(name)]}
    return jsonify({"datasets": datasets, "configs": list(CONFIGS)})


@app.route("/api/backtest", methods=["POST"])
def api_backtest():
    body = request.get_json(force=True)
    try:
        out = run_one(body["dataset"], body["timeframe"], body["config"], _params(body))
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    df, res = out["df"], out["res"]
    ec = res["equity_curve"].dropna()
    step = max(1, len(ec) // 600)
    ec_ds = ec.iloc[::step]
    c = df["close"].reindex(ec_ds.index)
    bh = res["initial_capital"] * c / c.iloc[0]  # normalized to the same start bar
    trades = [{"side": t.side, "entry_time": str(t.entry_time), "entry": round(t.entry, 6),
               "exit_time": str(t.exit_time), "exit": round(t.exit, 6),
               "reason": t.reason, "r": round(t.r_multiple, 2),
               "pnl": round(t.pnl, 2), "bars": t.bars_held}
              for t in res["trades"]]
    return jsonify({
        "metrics": out["metrics"], "fee_used": out["fee"],
        "equity": {"t": [str(x) for x in ec_ds.index],
                   "strategy": [round(float(v), 2) for v in ec_ds],
                   "buyhold": [round(float(v), 2) for v in bh]},
        "trades": trades[-200:], "bars": len(df),
        "span": f"{df.index[0].date()} → {df.index[-1].date()}",
    })


# ---------------------------------------------------------------------------
# background sweep
# ---------------------------------------------------------------------------
_sweep = {"status": "idle", "done": 0, "total": 0, "rows": [], "error": None}
_sweep_lock = threading.Lock()


def _do_sweep(p: dict, min_trades: int):
    try:
        names = D.list_datasets()
        cells = [(n, tf, cfg) for n in names
                 for tf in TF_BY_NATIVE.get(native_tf(n), [native_tf(n)])
                 for cfg in CONFIGS]
        with _sweep_lock:
            _sweep.update(total=len(cells), done=0, rows=[])
        rows = []
        for n, tf, cfg in cells:
            try:
                out = run_one(n, tf, cfg, p)
                rows.append({"dataset": n, "timeframe": tf, "config": cfg,
                             **out["metrics"]})
            except ValueError:
                pass  # too few bars at this timeframe
            with _sweep_lock:
                _sweep["done"] += 1
        ranked = [r for r in rows if (r["n_trades"] or 0) >= min_trades
                  and r["expectancy_r"] is not None]
        ranked.sort(key=lambda r: r["expectancy_r"], reverse=True)
        with _sweep_lock:
            _sweep.update(status="done", rows=ranked)
        _notify_discord(ranked[:10], p)
    except Exception:
        with _sweep_lock:
            _sweep.update(status="error", error=traceback.format_exc(limit=3))


def _notify_discord(top: list, p: dict):
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url or not top:
        return
    try:
        import requests
        lines = [f"MMMagic sweep done (risk {p['risk_perc']}%, ATRx{p['atr_mult']}, RR {p['rr_mult']}). Top cells:"]
        for r in top:
            lines.append(f"• {r['dataset']} {r['timeframe']} {r['config']}: "
                         f"{r['expectancy_r']}R ({r['n_trades']} trades, "
                         f"win {r['win_rate']}%, OOS {r['oos_expectancy_r']}R)")
        requests.post(url, json={"username": "mmmagic-backtester",
                                 "content": "\n".join(lines)[:1900]}, timeout=10)
    except Exception:
        pass  # notifications are best-effort


@app.route("/api/sweep", methods=["POST"])
def api_sweep():
    body = request.get_json(force=True) or {}
    with _sweep_lock:
        if _sweep["status"] == "running":
            return jsonify({"error": "sweep already running"}), 409
        _sweep.update(status="running", error=None)
    t = threading.Thread(target=_do_sweep,
                         args=(_params(body), int(body.get("min_trades", 15))),
                         daemon=True)
    t.start()
    return jsonify({"ok": True})


@app.route("/api/sweep/status")
def sweep_status():
    with _sweep_lock:
        return jsonify(dict(_sweep))


# ---------------------------------------------------------------------------
# symbol universes + fresh data
# (needs open network — local machine or Railway; sandboxes may block these)
# ---------------------------------------------------------------------------
from mmmagic import universe as U


@app.route("/api/symbols")
def api_symbols():
    uni = request.args.get("universe", "sp500")
    try:
        return jsonify({"universe": uni, "symbols": U.get(uni)})
    except Exception as e:
        return jsonify({"error": f"couldn't load {uni} symbols "
                        f"({e.__class__.__name__}: {e})"}), 502


@app.route("/api/fetch", methods=["POST"])
def api_fetch():
    body = request.get_json(force=True)
    uni = body.get("universe", "binance")
    sym = body.get("symbol", "").strip().upper()
    interval = body.get("interval", "1d")
    if not sym:
        return jsonify({"error": "pick a symbol first"}), 400
    try:
        if uni == "binance":
            df = D.fetch_binance(sym, interval, int(body.get("batches", 5)))
            name = f"{sym}-bin_{interval}"
        else:  # sp500 / nasdaq -> Yahoo Finance
            df = D.fetch_yahoo(sym, interval)
            name = f"{sym.replace('.', '-')}-us_{interval}"
        if len(df) < 210:
            return jsonify({"error": f"{sym}@{interval}: Yahoo/Binance returned only "
                            f"{len(df)} bars — too few to backtest (need 210+). "
                            "Try a smaller interval or a longer-listed symbol."}), 400
        D.save(df, name)
        with _cache_lock:
            _sig_cache.clear()
        return jsonify({"ok": True, "dataset": name, "bars": len(df),
                        "span": f"{df.index[0]} → {df.index[-1]}"})
    except Exception as e:
        return jsonify({"error": f"fetch failed ({e.__class__.__name__}: {e}). "
                        "This host may block market-data APIs — run locally or "
                        "on Railway (EU/Singapore region for Binance)."}), 502


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5050)), debug=False)
