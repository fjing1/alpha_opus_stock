"""Phase-3 robustness tests: sweeps, multiple-testing stats, regime hysteresis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.backtest.regime import trend_filter
from alpha.data.synthetic import synthetic_prices
from alpha.eval.robustness import (
    breakeven_cost,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    plateau_summary,
    probabilistic_sharpe_ratio,
    signal_decay,
    sweep_signal,
)
from alpha.signals import Momentum


def test_sweep_shape_and_momentum_plateau():
    """The sweep covers every combo and momentum is positive across most cells
    (a plateau), not just one lucky setting — on momentum-driven synthetic data."""
    close, _ = synthetic_prices(n_days=1500, n_assets=60, seed=31)
    sig_grid = {"lookback": [126, 252], "skip": [0, 21]}
    bt_grid = {"top_n": [20, 40], "rebalance_days": [21], "cost_bps": [10.0]}
    df = sweep_signal(close, lambda **kw: Momentum(**kw), sig_grid, bt_grid)
    assert len(df) == 2 * 2 * 2 * 1 * 1
    plat = plateau_summary(df, "Sharpe")
    assert plat["frac_positive"] >= 0.75
    assert plat["best"] > 0.4


def test_psr_increases_with_track_length():
    """Same per-period Sharpe, more observations -> more confident (higher PSR)."""
    rng = np.random.default_rng(0)
    short = pd.Series(rng.normal(0.0005, 0.01, 250))
    long = pd.Series(rng.normal(0.0005, 0.01, 3000))
    assert probabilistic_sharpe_ratio(long) > probabilistic_sharpe_ratio(short)


def test_expected_max_sharpe_grows_with_trials():
    """The luckiest of many noise trials beats the luckiest of few."""
    sharpes = np.linspace(-0.1, 0.1, 50)  # spread of per-period Sharpes
    assert expected_max_sharpe(sharpes, n_trials=100) > expected_max_sharpe(sharpes, n_trials=3)


def test_deflated_sharpe_penalizes_search():
    """Benchmarking against the expected max of N trials lowers significance:
    DSR should be no greater than the naive single-test PSR."""
    rng = np.random.default_rng(1)
    best = pd.Series(rng.normal(0.0006, 0.01, 2000))
    trial_sharpes = rng.normal(0.0, 0.03, 40)  # per-period Sharpes of the search
    psr = probabilistic_sharpe_ratio(best, 0.0)
    dsr = deflated_sharpe_ratio(best, trial_sharpes, n_trials=40)
    assert dsr <= psr + 1e-9


def test_hysteresis_band_reduces_flips():
    """A band adds hysteresis: small oscillations around the MA stop toggling
    exposure, so the banded filter flips strictly fewer times than the plain one."""
    dates = pd.bdate_range("2020-01-01", periods=400)
    px = pd.Series(100.0 + 2.0 * np.sin(np.arange(400) / 3.0), index=dates)  # ±2 around 100
    plain = trend_filter(px, window=20, band=0.0)
    banded = trend_filter(px, window=20, band=0.03)  # ±3% dead zone > oscillation
    plain_flips = int((plain.diff().abs() > 0).sum())
    banded_flips = int((banded.diff().abs() > 0).sum())
    assert plain_flips > 5
    assert banded_flips < plain_flips


def test_breakeven_cost_and_decay():
    """Momentum tolerates some cost before alpha dies, and its IC is positive at
    a short horizon on momentum-driven data."""
    close, _ = synthetic_prices(n_days=1500, n_assets=60, seed=32)
    scores = Momentum().compute(close)
    be = breakeven_cost(close, scores, top_n=30)
    assert be["alpha_at_zero_cost"] > 0
    assert be["breakeven_bps"] > 0
    decay = signal_decay(scores, close, horizons=[5, 21, 126])
    assert decay[21] > 0
