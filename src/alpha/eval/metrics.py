"""Performance metrics for a daily return series."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.config import TRADING_DAYS as ANN


def alpha_beta(rets: pd.Series, bench: pd.Series) -> tuple[float, float]:
    """Annualized alpha and beta of ``rets`` vs ``bench`` (rf = 0), via OLS."""
    df = pd.concat([rets, bench], axis=1).dropna()
    if len(df) < 2:
        return np.nan, np.nan
    y = df.iloc[:, 0].to_numpy()
    x = df.iloc[:, 1].to_numpy()
    var = np.var(x, ddof=1)
    if var == 0:
        return np.nan, np.nan
    beta = np.cov(y, x, ddof=1)[0, 1] / var
    alpha_daily = y.mean() - beta * x.mean()
    return float(alpha_daily * ANN), float(beta)


def summary(rets: pd.Series, bench: pd.Series | None = None) -> dict[str, float]:
    """Headline stats. Add alpha/beta if a benchmark is supplied."""
    r = rets.dropna()
    n = len(r)
    if n == 0:
        return {}
    total = float((1.0 + r).prod() - 1.0)
    cagr = float((1.0 + total) ** (ANN / n) - 1.0)
    sd = r.std()
    vol = float(sd * np.sqrt(ANN))
    sharpe = float(r.mean() / sd * np.sqrt(ANN)) if sd > 0 else np.nan
    downside = r[r < 0].std()
    sortino = float(r.mean() / downside * np.sqrt(ANN)) if downside and downside > 0 else np.nan
    eq = (1.0 + r).cumprod()
    dd = eq / eq.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else np.nan

    out = {
        "CAGR": cagr,
        "Vol": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MaxDD": max_dd,
        "Calmar": calmar,
        "TotalReturn": total,
    }
    if bench is not None:
        a, b = alpha_beta(r, bench)
        out["Alpha(ann)"] = a
        out["Beta"] = b
    return out
