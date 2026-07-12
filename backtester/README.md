# MMMagic Backtesting Bot

Automated grid backtester for the MMMagic strategy (`../mmmagic_strategy.pinescript`),
sweeping **crypto and stock datasets × timeframes × strategy configs** to find
where the strategy actually has an edge — measured, not eyeballed.

## What it does

1. **Pine-faithful port** — `mmmagic/indicators.py` + `mmmagic/strategy.py`
   reimplement the exact TradingView math: DSS double-smoothed stochastic
   (P=24, EMA=10, trigger=5), Stoch RSI (14/14/6/3), the 16-band ALMA RSI-Guppy
   stack, and the Magic Q banker-fund-flow (XSA smoother). Signals are evaluated
   on confirmed bar closes only.
2. **Realistic execution** — `mmmagic/engine.py` matches the Pine strategy's
   model (fill at signal-bar close, ATR×2 stop, 2R target, 1% equity risk
   sizing, reversal on opposite signal) with conservative tie-breaks: stop
   fills before target inside a bar, gaps fill at the open, no leverage, and
   per-side fees (0.10% crypto / 0.02% stocks).
3. **Grid sweep** — `run_backtest.py` runs every bundled dataset across all
   sensible timeframes (resampled from native resolution) and 5 configs:

   | config | mode | confluence gate |
   |---|---|---|
   | `meanrev_raw` | mean-reversion | none (raw DSS cross in OS/OB zone) |
   | `tf_guppy` | trend-following | RSI-Guppy stack agrees |
   | `tf_magicq` | trend-following | Magic Q agrees |
   | `tf_guppy_magicq` | trend-following | both agree |
   | `tf_stochrsi` | trend-following | Stoch RSI K/D agrees |

4. **Honest metrics** — win rate, profit factor, expectancy in R-multiples,
   max drawdown, buy & hold comparison, plus a **30% time-based out-of-sample
   split** (`oos_expectancy_r`) so lucky cells are visible.

## Usage

### Web dashboard (recommended)

```bash
pip install -r requirements.txt
python webapp.py            # -> http://localhost:5050
```

One page, no database, nothing persisted:

- **Run backtest** — pick dataset / timeframe / config, tweak risk %, ATR stop,
  R:R, fees, OB/OS; get metrics cards, equity-vs-buy-&-hold chart and the
  trade list in a second or two.
- **Run full sweep** — one click runs the entire grid (every dataset ×
  timeframe × config) in the background with a progress bar, then shows the
  ranked table with out-of-sample expectancy. That's the automation: no
  manual per-cell testing.
- **Fetch fresh data** — pulls current Binance/stooq candles into the dataset
  list (works on your machine or Railway EU/Singapore; most sandboxes block
  market-data hosts).
- If `DISCORD_WEBHOOK_URL` is set, completed sweeps post the top-10 table to
  Discord — pair it with a Railway cron hitting `POST /api/sweep` for fully
  hands-off re-runs.

### Deploying to Railway

1. New Project → Deploy from GitHub repo → this repo.
2. Service settings → **Root Directory** = `backtester`.
3. **Start command**: `gunicorn -w 1 --threads 8 webapp:app`
   (1 worker so the in-memory sweep state is shared; threads keep polling
   responsive during a sweep).
4. Region: **EU/Singapore** if you want the Binance fetcher (US IPs are
   geo-blocked by Binance).
5. Optional: set `DISCORD_WEBHOOK_URL` for sweep notifications.

The filesystem is ephemeral there — fetched datasets and results vanish on
redeploy, which is fine per design (bundled datasets are in the image).

### CLI (headless / cron)

```bash
python run_backtest.py                    # full grid -> results/
python run_backtest.py --datasets SPY_1d BTCUSD_1d
python run_backtest.py --min-trades 20    # stricter ranking threshold
```

Outputs: `results/summary.csv` (every run) and `results/report.md` (ranked
tables + aggregates).

## Bundled data (16 datasets)

| dataset | span | source |
|---|---|---|
| SPY/QQQ/AAPL/IBM `_1d` | 1998–2021 | QuantConnect Lean sample data (split-adjusted here; splits auto-detected) |
| ORCL/NVDA/YHOO `_1d` | 1995–2015 | backtrader sample data (pre-adjusted) |
| BTCUSD `_1d` | 2014–2018 | QuantConnect Lean (Coinbase) |
| BTCUSDT/XRPUSDT `-2025_5m` | Nov–Dec 2025 | freqtrade test data (Binance) |
| ETH/LTC/XLM/XMR-BTC `-2018_5m` | Jan 2018 | freqtrade test data (Binance) |
| BTC `-2017_30m`, `-2017_1m` | Nov 2017–Jan 2018 | freqtrade test data |

All normalized to `time,open,high,low,close,volume` CSV (gzip). To add
**current** data on your own machine (these hosts are blocked in most CI
sandboxes), use the fetchers in `mmmagic/data.py`:

```python
from mmmagic import data as D
D.save(D.fetch_binance("BTCUSDT", "1h", limit_batches=10), "BTCUSDT_1h")
D.save(D.fetch_stooq_daily("aapl.us"), "AAPL-current_1d")
```

## Headline findings (initial run, 255 runs / 9,133 trades)

- **Raw MMMagic is not profitable everywhere** — the all-cell average
  expectancy is slightly negative in every config. Edge exists only in
  specific timeframe/filter pockets.
- **Higher timeframes win.** Weekly is the only timeframe with positive
  average expectancy (+0.08R); 30m is the worst (−0.24R); 15m intraday
  crypto loses consistently after fees.
- **Magic Q is the most useful single filter** on daily/weekly charts
  (e.g. NVDA 1w +0.73R, BTC 1d +0.26R with positive out-of-sample).
- **Out-of-sample degradation is common** — several top in-sample cells flip
  negative OOS. Treat any cell without positive OOS expectancy as noise.

See `results/report.md` for full tables.

## Limitations

- Signal parity with TradingView was verified mathematically, not
  tick-by-tick against TradingView exports; recursive-filter warmup (first
  150 bars) is discarded to eliminate seed differences.
- The 5m crypto windows are short (10–20 days each); intraday conclusions
  are directional, not definitive. Re-run with deeper local data before
  trusting an intraday cell.
- No slippage model beyond fees; no funding costs on shorts.
