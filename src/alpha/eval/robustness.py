"""Robustness analysis — tools to keep us from fooling ourselves.

A backtest that looks good at one parameter setting proves nothing; the questions
that matter are:
  - Does the edge survive across a *plateau* of parameters, or is it one lucky cell?
    -> ``sweep_signal`` + ``plateau_summary``
  - After trying N configurations, is the best one still significant, or is it the
    expected maximum of N draws from noise?
    -> ``probabilistic_sharpe_ratio`` / ``expected_max_sharpe`` / ``deflated_sharpe_ratio``
    (Bailey & Lopez de Prado).
  - How much transaction cost can it absorb before the alpha dies?
    -> ``breakeven_cost``
  - How fast does the signal decay across holding horizons?
    -> ``signal_decay``
  - Is the performance spread across time or concentrated in one lucky stretch?
    -> ``subperiod_stats``
"""
from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats as st

from alpha.backtest import equal_weight_index, run_backtest
from alpha.config import TRADING_DAYS as ANN
from alpha.eval.metrics import alpha_beta, summary
from alpha.eval.walkforward import daily_ic
from alpha.signals import Signal

SQRT_ANN = np.sqrt(ANN)


# --------------------------------------------------------------------------- #
# Parameter sweeps
# --------------------------------------------------------------------------- #
def sweep_signal(
    close: pd.DataFrame,
    make_signal: Callable[..., Signal],
    sig_grid: dict[str, list],
    bt_grid: dict[str, list],
    *,
    eligible: pd.DataFrame | None = None,
    ew: pd.Series | None = None,
) -> pd.DataFrame:
    """Grid-search signal params x backtest params; one metrics row per combo.

    Scores are recomputed only when the signal params change (the inner loop
    varies cheap backtest params).
    """
    if ew is None:
        ew = equal_weight_index(close, eligible)
    sig_keys, bt_keys = list(sig_grid), list(bt_grid)
    rows = []
    for sig_vals in itertools.product(*(sig_grid[k] for k in sig_keys)):
        sig_params = dict(zip(sig_keys, sig_vals))
        scores = make_signal(**sig_params).compute(close)
        for bt_vals in itertools.product(*(bt_grid[k] for k in bt_keys)):
            bt_params = dict(zip(bt_keys, bt_vals))
            res = run_backtest(close, scores, eligible=eligible, **bt_params)
            s = summary(res.returns, bench=ew)
            rows.append(
                {
                    **sig_params,
                    **bt_params,
                    "Sharpe": s["Sharpe"],
                    "CAGR": s["CAGR"],
                    "Alpha": s.get("Alpha(ann)", np.nan),
                    "MaxDD": s["MaxDD"],
                    "Turnover": res.avg_turnover,
                }
            )
    return pd.DataFrame(rows)


def plateau_summary(df: pd.DataFrame, metric: str = "Sharpe") -> dict[str, float]:
    """Is the edge a broad plateau or a single lucky cell?"""
    x = df[metric].dropna()
    return {
        "n_trials": int(len(df)),
        "median": float(x.median()),
        "p25": float(x.quantile(0.25)),
        "p75": float(x.quantile(0.75)),
        "best": float(x.max()),
        "worst": float(x.min()),
        "frac_positive": float((x > 0).mean()),
    }


# --------------------------------------------------------------------------- #
# Multiple-testing-aware significance (Sharpe ratios are per-period here)
# --------------------------------------------------------------------------- #
def probabilistic_sharpe_ratio(returns: pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true per-period Sharpe > sr_benchmark) given the sample, accounting for
    track length, skew and kurtosis. ``sr_benchmark`` is per-period."""
    r = returns.dropna().to_numpy()
    n = len(r)
    sd = r.std(ddof=1)
    if n < 3 or sd == 0:
        return float("nan")
    sr = r.mean() / sd
    skew = float(st.skew(r))
    kurt = float(st.kurtosis(r, fisher=False))  # non-excess (normal = 3)
    denom = np.sqrt(1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr**2)
    z = (sr - sr_benchmark) * np.sqrt(n - 1) / denom
    return float(st.norm.cdf(z))


def expected_max_sharpe(trial_sharpes: np.ndarray, n_trials: int | None = None) -> float:
    """Expected maximum *per-period* Sharpe across N independent noise trials,
    given the cross-sectional variance of the trial Sharpes."""
    s = np.asarray(trial_sharpes, dtype=float)
    s = s[np.isfinite(s)]
    N = n_trials or len(s)
    if N < 2 or len(s) < 2:
        return 0.0
    v = np.var(s, ddof=1)
    if v <= 0:
        return 0.0
    e = 0.5772156649015329  # Euler-Mascheroni
    z1 = st.norm.ppf(1.0 - 1.0 / N)
    z2 = st.norm.ppf(1.0 - 1.0 / (N * np.e))
    return float(np.sqrt(v) * ((1.0 - e) * z1 + e * z2))


def deflated_sharpe_ratio(
    best_returns: pd.Series,
    trial_sharpes_per_period: np.ndarray,
    n_trials: int | None = None,
) -> float:
    """PSR of the best strategy benchmarked against the expected max Sharpe of the
    search. DSR < ~0.95 => the 'best' is plausibly just the luckiest of N tries."""
    sr_star = expected_max_sharpe(trial_sharpes_per_period, n_trials)
    return probabilistic_sharpe_ratio(best_returns, sr_benchmark=sr_star)


# --------------------------------------------------------------------------- #
# Cost, decay, stability
# --------------------------------------------------------------------------- #
def breakeven_cost(
    close: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    ew: pd.Series | None = None,
    cost_grid: list[float] | None = None,
    top_n: int = 50,
    rebalance_days: int = 21,
) -> dict[str, float]:
    """Find the cost (bps) at which alpha-vs-EW crosses zero (linear interp)."""
    if ew is None:
        ew = equal_weight_index(close, eligible)
    if cost_grid is None:
        cost_grid = [0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0]
    alphas = []
    for c in cost_grid:
        res = run_backtest(close, scores, eligible=eligible, top_n=top_n,
                           rebalance_days=rebalance_days, cost_bps=c)
        a, _ = alpha_beta(res.returns, ew)
        alphas.append(a)
    alphas = np.array(alphas)
    costs = np.array(cost_grid)
    be = float("inf")
    for i in range(1, len(costs)):
        if alphas[i - 1] > 0 >= alphas[i]:
            # linear interpolate the zero crossing
            f = alphas[i - 1] / (alphas[i - 1] - alphas[i])
            be = float(costs[i - 1] + f * (costs[i] - costs[i - 1]))
            break
    if alphas[0] <= 0:
        be = 0.0
    return {"breakeven_bps": be, "alpha_at_zero_cost": float(alphas[0])}


def signal_decay(
    scores: pd.DataFrame,
    close: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    horizons: list[int] | None = None,
) -> dict[int, float]:
    """Mean rank-IC at increasing forward horizons (how fast the edge fades)."""
    if horizons is None:
        horizons = [1, 5, 10, 21, 63, 126]
    return {h: float(daily_ic(scores, close, horizon=h, eligible=eligible).mean()) for h in horizons}


def subperiod_stats(returns: pd.Series, ew: pd.Series | None = None) -> pd.DataFrame:
    """Per-calendar-year Sharpe / return — is the edge spread out or concentrated?"""
    r = returns.dropna()
    out = {}
    for year, grp in r.groupby(r.index.year):
        sd = grp.std()
        out[year] = {
            "Sharpe": float(grp.mean() / sd * SQRT_ANN) if sd > 0 else float("nan"),
            "Return": float((1 + grp).prod() - 1),
            "Days": int(len(grp)),
        }
    df = pd.DataFrame(out).T
    if ew is not None:
        ew = ew.dropna()
        df["EW_Return"] = [float((1 + ew[ew.index.year == y]).prod() - 1) for y in df.index]
    return df
