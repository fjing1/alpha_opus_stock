"""Vectorized cross-sectional backtester for a long-only top-N book.

Timing contract (this is the whole point):
  - The score panel must be causal: row *t* uses only prices up to close of *t*.
  - On a rebalance day *r* we read the score as of *r* and compute target weights.
    Those weights become active ``lag`` trading days later and earn from that day
    on. With ``lag=1`` (the default, standard t+1) a target decided at close *r*
    first earns the return of day *r+1* — it can never touch the return that was
    used to compute it. Setting ``lag=0`` is an intentional lookahead bug (the
    target goes live the same day, earning a return that already happened); the
    tests use it to prove the lag actually matters.

Between rebalances, weights drift with returns; turnover cost is charged when we
snap back to target. Cash (when fewer than top_n names are eligible) earns 0.

An optional ``exposure`` series applies a daily tactical overlay (e.g. a market
regime filter): the held book is scaled by exposure_t in [0, 1], the remainder
sits in cash, and flipping exposure incurs turnover cost like any other trade.
Exposure is lagged one day too, so a regime decided at close *t* only acts from
*t+1*.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha.backtest.costs import turnover_cost
from alpha.backtest.portfolio import equal_weight_topn


@dataclass
class BacktestResult:
    returns: pd.Series          # net daily returns
    equity: pd.Series           # cumulative growth of $1
    turnover: pd.Series         # one-sided turnover on rebalance days
    weights: pd.DataFrame       # end-of-day weights (dates x tickers)

    @property
    def avg_turnover(self) -> float:
        t = self.turnover[self.turnover > 0]
        return float(t.mean()) if len(t) else 0.0


def run_backtest(
    close: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    top_n: int = 50,
    rebalance_days: int = 21,
    cost_bps: float = 10.0,
    lag: int = 1,
    exposure: pd.Series | None = None,
) -> BacktestResult:
    """Run the long-only top-N backtest. See module docstring for timing."""
    scores = scores.reindex(index=close.index, columns=close.columns)
    if eligible is None:
        eligible = pd.DataFrame(True, index=close.index, columns=close.columns)
    else:
        eligible = eligible.reindex(index=close.index, columns=close.columns).fillna(False)
    # A name must also have a price today to be tradeable.
    eligible = eligible & close.notna()

    rets = close.pct_change().fillna(0.0).to_numpy()
    score_arr = scores.to_numpy()
    elig_arr = eligible.to_numpy()
    T, N = rets.shape

    # Tactical exposure overlay, lagged 1 day to be tradeable. Default: always 1.
    if exposure is None:
        expo_arr = np.ones(T)
    else:
        expo_arr = (
            exposure.reindex(close.index).shift(1).fillna(1.0).clip(lower=0.0).to_numpy()
        )

    # First date with at least one eligible, finite score: trading starts here.
    feasible = np.array(
        [bool(np.isfinite(np.where(elig_arr[i], score_arr[i], np.nan)).any()) for i in range(T)]
    )
    start = int(np.argmax(feasible)) if feasible.any() else T
    rebal_idx = range(start, T, rebalance_days) if start < T else range(0)

    # Decide a target on each rebalance day r; it goes live on day r + lag.
    apply_map: dict[int, np.ndarray] = {}
    for r in rebal_idx:
        target = equal_weight_topn(score_arr[r], elig_arr[r], top_n)
        a = r + max(lag, 0)
        if a < T:
            apply_map[a] = target  # fixed lag => no collisions

    book = np.zeros(N)   # latest rebalance target (fixed between rebalances)
    held = np.zeros(N)   # actual held weights (drift between events)
    port = np.zeros(T)
    turn = np.zeros(T)
    W = np.zeros((T, N))
    prev_expo = expo_arr[0] if T else 1.0

    for i in range(T):
        # 1) Refresh the target on a rebalance day.
        if i in apply_map:
            book = apply_map[i]
        expo_i = expo_arr[i]

        # 2) Trade to (target x exposure) when the rebalance or the regime changes.
        if (i in apply_map) or (expo_i != prev_expo):
            new_held = book * expo_i
            cost, tovr = turnover_cost(held, new_held, cost_bps)
            held = new_held
            turn[i] = tovr
            port[i] -= cost

        # 3) Earn the day's return on the held weights.
        gross = float(held @ rets[i])
        port[i] += gross

        # 4) Drift weights by today's return (cash implicitly fills 1 - sum(held)).
        denom = 1.0 + gross
        if denom > 0:
            held = held * (1.0 + rets[i]) / denom

        W[i] = held
        prev_expo = expo_i

    returns = pd.Series(port, index=close.index, name="strategy")
    return BacktestResult(
        returns=returns,
        equity=(1.0 + returns).cumprod(),
        turnover=pd.Series(turn, index=close.index, name="turnover"),
        weights=pd.DataFrame(W, index=close.index, columns=close.columns),
    )


def equal_weight_index(
    close: pd.DataFrame,
    eligible: pd.DataFrame | None = None,
) -> pd.Series:
    """Daily-rebalanced equal-weight return of the eligible universe.

    The honest benchmark for stock *selection*: beating this means the ranking
    added value beyond simply owning the whole universe.
    """
    rets = close.pct_change()
    if eligible is None:
        mask = close.notna()
    else:
        mask = eligible.reindex_like(close).fillna(False) & close.notna()
    w = mask.astype(float)
    w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    out = (w.shift(1) * rets).sum(axis=1)
    out.name = "equal_weight"
    return out
