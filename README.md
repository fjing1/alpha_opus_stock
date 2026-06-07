# alpha_opus_stock

A research platform for finding alpha in **US equities**, scoped for a small,
**long-only** account using **free data**. Medium frequency: daily signals,
holding days→weeks.

> The platform's *integrity* is the edge. Most "discovered alpha" is a
> survivorship / lookahead / cost bug. This codebase is built to refuse to lie
> to you about that.

## Quickstart

```bash
uv sync                       # create venv + install deps

# Run on synthetic data (no network needed) — proves the engine end-to-end:
uv run python -m alpha.run --synthetic --signal momentum

# Run on real S&P 500 data (downloads via yfinance, cached to data/):
uv run python -m alpha.run --signal momentum --top-n 50 --start 2015-01-01

# Phase 2 — compare signals, blends, and a market-regime overlay:
uv run python -m alpha.run --synthetic --signal composite      # static blend
uv run python -m alpha.research --synthetic                    # full comparison

# Phase 3 — robustness: parameter sweep, deflated Sharpe, decay, regime tuning:
uv run python -m alpha.robustness --synthetic

# Validate the backtester is honest:
uv run pytest -q
```

Outputs a metrics table to the console and a tearsheet PNG to `reports/`.

## Layout

```
src/alpha/
  data/      download.py  universe.py  synthetic.py  loader.py   # ingest, survivorship-aware universe
  signals/   base.py  momentum.py  lowvol.py  reversal.py  composite.py
  backtest/  engine.py  portfolio.py  costs.py  regime.py    # t+1 lag, costs, exposure overlay
  eval/      metrics.py  ic.py  walkforward.py  robustness.py  tearsheet.py
  run.py     research.py  robustness.py                         # single-signal / comparison / robustness CLIs
tests/       test_engine.py  test_signals.py  test_phase2.py  test_phase3.py
```

## Honesty guarantees (and known limits)

- **t+1 execution**: a signal computed from data through close of day *t* only
  affects returns from *t+1*. Enforced in `backtest/engine.py`.
- **Costs**: turnover × cost_bps is charged on every rebalance.
- **Survivorship**: `data/universe.py` reconstructs *point-in-time* S&P 500
  membership from Wikipedia's change log, so a stock only counts when it was
  actually in the index. **Limitation:** free data still lacks prices for many
  *delisted* names, so true survivorship-free coverage is not yet possible — treat
  absolute returns with skepticism and prefer relative (vs equal-weight) results.
- **Benchmarks**: strategies are compared to SPY *and* to an equal-weight index of
  the same universe — the latter isolates whether *ranking* adds value.

## Roadmap

- [x] Phase 0 — data foundation (universe, prices, storage)
- [x] Phase 1 — honest cross-sectional backtester + tearsheet
- [x] Phase 2 — signal research (composite rank-blend, IC-weighted walk-forward
      blend, 200-day market-regime exposure overlay; `alpha.research` comparison)
- [x] Phase 3 — robustness (parameter sweep + plateau, deflated Sharpe / multiple
      testing, breakeven cost, signal-decay curve, per-year stability, hysteresis
      & dual-MA regime rules; `alpha.robustness` CLI)
- [ ] Phase 4 — paper trading (Alpaca)
