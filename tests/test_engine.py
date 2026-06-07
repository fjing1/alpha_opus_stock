"""Engine-honesty tests. These run offline on synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.backtest import equal_weight_index, run_backtest
from alpha.data.synthetic import synthetic_prices
from alpha.eval.metrics import alpha_beta


def _const_scores(close: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(1.0, index=close.index, columns=close.columns)


def test_equal_weight_strategy_matches_benchmark():
    """A constant signal holding the *entire* universe must reproduce the
    equal-weight index: alpha ~ 0, beta ~ 1, near-perfect correlation. If this
    fails, the engine's accounting is wrong."""
    close, _ = synthetic_prices(n_days=800, n_assets=40, seed=1)
    res = run_backtest(
        close, _const_scores(close),
        top_n=40, rebalance_days=21, cost_bps=0.0,
    )
    ew = equal_weight_index(close)

    common = res.returns.index[252:]  # skip warmup
    a, b = alpha_beta(res.returns.loc[common], ew.loc[common])
    corr = res.returns.loc[common].corr(ew.loc[common])

    assert abs(a) < 0.02, f"alpha should be ~0, got {a}"
    assert abs(b - 1.0) < 0.1, f"beta should be ~1, got {b}"
    assert corr > 0.97, f"should track the EW index, corr={corr}"


def test_costs_reduce_returns():
    """Charging turnover cost can only lower realized return."""
    close, _ = synthetic_prices(n_days=800, n_assets=60, seed=2)
    scores = pd.DataFrame(
        np.random.default_rng(0).standard_normal(close.shape),
        index=close.index, columns=close.columns,
    )
    free = run_backtest(close, scores, top_n=20, cost_bps=0.0)
    costly = run_backtest(close, scores, top_n=20, cost_bps=50.0)
    assert costly.returns.sum() < free.returns.sum()
    assert costly.avg_turnover > 0


def test_lag_prevents_lookahead():
    """Feed a *cheating* signal equal to **today's** return — only knowable at
    today's close. Trading it the same day (lag=0) is the classic lookahead bug
    and prints free money. With correct t+1 execution (lag=1) the target decided
    at close t can only earn day t+1, so it cannot harvest today's move and its
    Sharpe collapses."""
    close, _ = synthetic_prices(n_days=1000, n_assets=50, seed=3)
    todays_ret = close.pct_change()  # known only at close t; trading it on day t = lookahead

    honest = run_backtest(close, todays_ret, top_n=10, rebalance_days=1, cost_bps=0.0, lag=1)
    buggy = run_backtest(close, todays_ret, top_n=10, rebalance_days=1, cost_bps=0.0, lag=0)

    def sharpe(r):
        r = r[r != 0]
        return r.mean() / r.std() * np.sqrt(252)

    sh_buggy, sh_honest = sharpe(buggy.returns), sharpe(honest.returns)
    assert sh_buggy > 10, f"lookahead bug should print free money, got Sharpe {sh_buggy:.1f}"
    assert sh_honest < sh_buggy / 5, (
        f"t+1 lag must neutralize the peek: honest {sh_honest:.1f} vs buggy {sh_buggy:.1f}"
    )


def test_random_signal_has_no_alpha():
    """A random signal should not generate meaningful alpha vs the equal-weight
    universe — guards against an engine that manufactures edge from noise."""
    close, _ = synthetic_prices(n_days=1500, n_assets=80, seed=4)
    scores = pd.DataFrame(
        np.random.default_rng(7).standard_normal(close.shape),
        index=close.index, columns=close.columns,
    )
    res = run_backtest(close, scores, top_n=30, rebalance_days=21, cost_bps=0.0)
    ew = equal_weight_index(close)
    common = res.returns.index[252:]
    a, _ = alpha_beta(res.returns.loc[common], ew.loc[common])
    assert abs(a) < 0.06, f"random signal alpha should be ~0, got {a}"
