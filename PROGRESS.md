# Project Progress — `alpha_opus_stock`

_Last updated: 2026-06-07_

A long-only, US-equity alpha research platform built on free data. **The
platform's integrity is the edge** — most "discovered alpha" is a survivorship /
lookahead / cost bug, so this codebase is built to refuse to lie to us about that.

---

## ⏯️ Resume here (TL;DR)

Phases **0–3 are built, tested (17 passing), committed and pushed** to
`github.com/fjing1/alpha_opus_stock` (`main`, commit `a30d73d`). Everything so far
was validated **only on synthetic data** because this dev sandbox blocks external
network (yfinance / Wikipedia / push-over-HTTPS are all proxy-blocked; SSH push
works).

**Single most valuable next action:** run the real-data backtests in a normal
terminal — `uv run python -m alpha.research` and `uv run python -m alpha.robustness`
— so the breakeven cost, signal-decay curve, and regime filter become real numbers
instead of synthetic artifacts. Then decide Phase 4.

---

## Scope decisions (locked)

| Dimension | Choice |
|---|---|
| Goal | Research platform first; deploy capital later once trusted |
| Capital / style | Small (<$50k), **long-only, no shorting** → stock *selection* |
| Data | **Free only** (yfinance / Stooq) → price/volume signals, not fundamentals |
| Universe | US equities (S&P 500, survivorship-aware) |
| Frequency | Medium — daily signals, holding days→weeks |
| Benchmark | SPY **and** equal-weight of own universe (isolates ranking skill) |

---

## What's built

### Phase 0 — Data foundation
- `data/universe.py` — survivorship-aware S&P 500 universe reconstructed from
  Wikipedia's change log (PIT membership panel).
- `data/download.py` — yfinance adjusted prices → cached Parquet panels.
- `data/synthetic.py` — offline GBM price generator with a baked-in momentum
  factor (for tests + offline demos).
- `data/loader.py` — shared dataset loader (synthetic or real).

### Phase 1 — Honest backtester
- `backtest/engine.py` — vectorized cross-sectional long-only top-N engine.
  **t+1 execution**, drift between rebalances, turnover costs, optional exposure
  overlay. `equal_weight_index` benchmark.
- `backtest/portfolio.py`, `backtest/costs.py` — top-N construction, linear cost.
- `eval/metrics.py` — CAGR / Sharpe / Sortino / MaxDD / Calmar / alpha-beta.
- `eval/ic.py` — information coefficient + decile spread.
- `eval/tearsheet.py` — console table + equity/drawdown PNG.
- `run.py` — single-signal CLI.
- Signals: `momentum` (12-1), `lowvol`, `reversal`.

### Phase 2 — Signal research
- `signals/composite.py` — blend signals by cross-sectional rank (static weights).
- `eval/walkforward.py` — **causal IC-weighted adaptive blend**: weights from
  trailing IC, shifted by the forward horizon so only realized history is used.
- `backtest/regime.py` — 200-day market-trend exposure overlay (+ proxy index
  when SPY unavailable).
- `research.py` — comparison CLI (individual vs static vs adaptive vs +regime).
- Demo result: adaptive blend *learned* 96.8% momentum / 3.2% lowvol / 0% reversal
  on synthetic data, with no hand-holding.

### Phase 3 — Robustness
- `eval/robustness.py`:
  - `sweep_signal` + `plateau_summary` — plateau vs lucky-cell.
  - `probabilistic_sharpe_ratio` / `expected_max_sharpe` / `deflated_sharpe_ratio`
    — multiple-testing-corrected significance (Bailey & López de Prado).
  - `breakeven_cost` — bps of cost the alpha can absorb.
  - `signal_decay` — IC across holding horizons.
  - `subperiod_stats` — per-year stability.
- `backtest/regime.py` — added **hysteresis band** + **dual-MA** rules; on
  synthetic data they cut regime flips from 109 → ~22 (whipsaw fix).
- `robustness.py` — Phase-3 CLI (sweep, DSR, breakeven, decay, per-year, regime
  comparison, heatmap PNG).

---

## Current status

- ✅ 17 honesty tests passing (`uv run pytest -q`): lookahead/t+1, cost, signal
  causality, walk-forward causality, multiple-testing math, regime hysteresis.
- ✅ Committed (`a30d73d`) and pushed to `origin/main`.
- ⚠️ **Only validated on synthetic data** in this environment.

---

## Honest caveats (all resolve only with real data)

1. **Synthetic artifacts:** breakeven cost printed `>160 bps`, IC *rises* with
   horizon (no decay), and every regime overlay *hurt* — because synthetic data
   has an unrealistically strong, persistent momentum factor and no real crashes.
2. **Survivorship:** free data lacks prices for many delisted names, so coverage
   is "membership-aware," not fully survivorship-free. Prefer relative (vs EW)
   results over absolute returns.
3. **Dev sandbox network:** external hosts are proxy-blocked here; run real-data
   commands in your own terminal.

---

## How to run

```bash
uv sync                                              # install deps

# Offline (synthetic) — works anywhere:
uv run pytest -q                                     # honesty tests
uv run python -m alpha.run --synthetic --signal momentum
uv run python -m alpha.research --synthetic
uv run python -m alpha.robustness --synthetic

# Real data (run in a normal terminal with network):
uv run python -m alpha.run --signal momentum --top-n 50 --start 2015-01-01
uv run python -m alpha.research --start 2015-01-01
uv run python -m alpha.robustness --start 2015-01-01
```

Outputs: console tables + PNGs in `reports/` (gitignored).

---

## Backlog / next steps

**Priority 1 — Reality check (do this first):**
- [ ] Run `alpha.research` and `alpha.robustness` on real S&P 500 data; capture
      the real breakeven cost, decay curve, per-year table, and whether the
      regime filter helps across 2018/2020/2022 drawdowns.
- [ ] Sanity-check the Wikipedia membership reconstruction against a known date.

**Phase 4 — Paper trading (not started):**
- [ ] Daily signal → target-weight order list.
- [ ] Alpaca paper-account integration + reconciliation.
- [ ] Scheduled daily run + monitoring/logging.

**Phase 3+ deepening (optional):**
- [ ] Factor-neutralize returns (regress out size/market) to isolate genuine alpha.
- [ ] True walk-forward OOS report (train/test split tables, not just adaptive weights).
- [ ] More realistic costs (per-name spread, impact for smaller caps).
- [ ] More signals (quality/low-vol variants, 52-week-high, residual momentum).
- [ ] Parameter-stability heatmaps per signal, not just momentum.

---

## Pointers

- Repo: `github.com/fjing1/alpha_opus_stock`
- Entry CLIs: `alpha.run`, `alpha.research`, `alpha.robustness`
- Core invariant to never break: **t+1 execution + causal signals** (see
  `backtest/engine.py` docstring and `tests/test_engine.py::test_lag_prevents_lookahead`).
