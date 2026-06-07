"""Phase-2 honesty tests: composite, regime overlay, walk-forward weights."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.backtest import run_backtest
from alpha.backtest.regime import trend_filter
from alpha.data.synthetic import synthetic_prices
from alpha.eval.walkforward import adaptive_composite_scores
from alpha.signals import CompositeSignal, LowVolatility, Momentum, ShortTermReversal


def _all_signals():
    return [Momentum(), LowVolatility(), ShortTermReversal()]


def test_composite_is_causal():
    """Blended composite score at date t must not change if the future is cut."""
    close, _ = synthetic_prices(n_days=900, n_assets=30, seed=21)
    comp = CompositeSignal(_all_signals())
    cut = 600
    full = comp.compute(close)
    trunc = comp.compute(close.iloc[: cut + 1])
    a, b = full.iloc[: cut + 1], trunc
    mask = a.notna() & b.notna()
    diff = (a[mask] - b[mask]).abs().to_numpy()
    assert (np.nanmax(diff) if diff.size else 0.0) < 1e-12


def test_exposure_overlay_bounds():
    """exposure=1 everywhere == no overlay; exposure=0 everywhere == all cash."""
    close, _ = synthetic_prices(n_days=800, n_assets=40, seed=22)
    scores = Momentum().compute(close)

    base = run_backtest(close, scores, top_n=20, cost_bps=0.0)
    ones = run_backtest(close, scores, top_n=20, cost_bps=0.0,
                        exposure=pd.Series(1.0, index=close.index))
    zeros = run_backtest(close, scores, top_n=20, cost_bps=0.0,
                         exposure=pd.Series(0.0, index=close.index))

    assert (base.returns - ones.returns).abs().max() < 1e-12, "exposure=1 must equal no overlay"
    assert zeros.returns.abs().sum() < 1e-9, "exposure=0 must hold only cash"


def test_trend_filter_signs():
    """Exposure is on in an uptrend and off once price falls below its MA."""
    dates = pd.bdate_range("2020-01-01", periods=600)
    px = pd.Series(np.concatenate([np.linspace(100, 200, 300), np.linspace(200, 100, 300)]), index=dates)
    expo = trend_filter(px, window=50)
    assert expo.iloc[250] == 1.0, "should be invested while trending up"
    assert expo.iloc[-1] == 0.0, "should be in cash after a sustained downtrend"


def test_adaptive_weights_are_causal():
    """The walk-forward composite at date t must be identical whether or not
    future data exists — the whole point of choosing weights from the past."""
    close, _ = synthetic_prices(n_days=900, n_assets=40, seed=23)
    cut = 700
    full, _ = adaptive_composite_scores(close, _all_signals(), train=252, horizon=21)
    trunc, _ = adaptive_composite_scores(close.iloc[: cut + 1], _all_signals(), train=252, horizon=21)
    a, b = full.iloc[: cut + 1], trunc
    mask = a.notna() & b.notna()
    diff = (a[mask] - b[mask]).abs().to_numpy()
    assert (np.nanmax(diff) if diff.size else 0.0) < 1e-9


def test_adaptive_downweights_anti_signal():
    """On momentum-driven synthetic data the adaptive blend should lean on
    momentum and starve reversal (negative IC -> ~zero weight)."""
    close, _ = synthetic_prices(n_days=2000, n_assets=80, seed=24)
    _, weights = adaptive_composite_scores(close, _all_signals(), train=504, horizon=21)
    mean_w = weights.iloc[600:].mean()
    assert mean_w["momentum"] > mean_w["reversal"], "momentum should outweigh reversal"
    assert mean_w["reversal"] < 0.15, "anti-signal should be largely starved of weight"
