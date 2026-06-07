"""Market-regime filter: produces a daily exposure series for the engine overlay.

For a long-only book the single biggest drawdown reducer is usually a trend
filter: stay invested while the market is in an uptrend, move to cash when it
isn't. We use the classic 200-day moving-average rule on a market index.

The filter is causal — it compares the market close at *t* to its trailing MA at
*t* — and the engine additionally lags exposure by one day before acting, so the
decision is tradeable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.backtest.engine import equal_weight_index


def trend_filter(market_close: pd.Series, window: int = 200, band: float = 0.0) -> pd.Series:
    """Exposure 1.0 when market_close > its `window`-day MA, else 0.0.

    With ``band`` > 0 the rule gains hysteresis to cut whipsaw: it only switches
    to cash when price falls below MA*(1-band) and only re-enters above
    MA*(1+band), holding its state in the dead zone between. Before the MA is
    defined (warmup) we default to fully invested (1.0).
    """
    ma = market_close.rolling(window).mean()
    if band <= 0:
        expo = (market_close > ma).astype(float)
        expo[ma.isna()] = 1.0
        expo.name = "exposure"
        return expo

    upper = ma * (1.0 + band)
    lower = ma * (1.0 - band)
    out = np.ones(len(market_close))
    state = 1.0
    px = market_close.to_numpy()
    up, lo = upper.to_numpy(), lower.to_numpy()
    for i in range(len(px)):
        if np.isnan(lo[i]):
            out[i] = 1.0
            continue
        if px[i] > up[i]:
            state = 1.0
        elif px[i] < lo[i]:
            state = 0.0
        out[i] = state
    expo = pd.Series(out, index=market_close.index, name="exposure")
    return expo


def dual_ma_filter(market_close: pd.Series, fast: int = 50, slow: int = 200) -> pd.Series:
    """Exposure 1.0 when the fast MA is above the slow MA (a smoother trend gate)."""
    f = market_close.rolling(fast).mean()
    s = market_close.rolling(slow).mean()
    expo = (f > s).astype(float)
    expo[s.isna()] = 1.0
    expo.name = "exposure"
    return expo


def market_proxy(close: pd.DataFrame, eligible: pd.DataFrame | None = None) -> pd.Series:
    """A stand-in 'market index' = cumulative equal-weight return of the universe.

    Used to drive the regime filter when a real index (e.g. SPY) isn't available,
    such as on synthetic data.
    """
    ew = equal_weight_index(close, eligible).fillna(0.0)
    price = (1.0 + ew).cumprod()
    price.name = "market_proxy"
    return price
