"""Information Coefficient and decile analysis.

These are *diagnostic* and deliberately use forward returns to ask "does this
score rank future returns?" — they are not tradeable P&L. The IC is the
cross-sectional rank correlation between today's score and the next-horizon
return, averaged over time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _forward_returns(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    return close.shift(-horizon) / close - 1.0


def information_coefficient(
    scores: pd.DataFrame,
    close: pd.DataFrame,
    *,
    horizon: int = 21,
    eligible: pd.DataFrame | None = None,
    min_names: int = 10,
) -> dict[str, float]:
    """Mean rank-IC, its volatility, and an information ratio."""
    fwd = _forward_returns(close, horizon).reindex_like(scores)
    if eligible is not None:
        eligible = eligible.reindex_like(scores).fillna(False)

    ics: list[float] = []
    for d in scores.index:
        s = scores.loc[d]
        f = fwd.loc[d]
        if eligible is not None:
            m = eligible.loc[d]
            s, f = s[m], f[m]
        pair = pd.concat([s, f], axis=1).dropna()
        if len(pair) >= min_names:
            ic, _ = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
            if np.isfinite(ic):
                ics.append(float(ic))

    ic_s = pd.Series(ics)
    mean_ic = float(ic_s.mean()) if len(ic_s) else np.nan
    ic_std = float(ic_s.std()) if len(ic_s) else np.nan
    ic_ir = float(mean_ic / ic_std * np.sqrt(len(ic_s))) if ic_std and ic_std > 0 else np.nan
    return {"mean_ic": mean_ic, "ic_std": ic_std, "ic_ir": ic_ir, "n_periods": len(ic_s)}


def decile_spread(
    scores: pd.DataFrame,
    close: pd.DataFrame,
    *,
    horizon: int = 21,
    eligible: pd.DataFrame | None = None,
    q: int = 10,
) -> dict[str, float]:
    """Mean forward return of the top vs bottom score quantile (top - bottom)."""
    fwd = _forward_returns(close, horizon).reindex_like(scores)
    if eligible is not None:
        eligible = eligible.reindex_like(scores).fillna(False)

    tops: list[float] = []
    bots: list[float] = []
    for d in scores.index:
        s = scores.loc[d]
        f = fwd.loc[d]
        if eligible is not None:
            m = eligible.loc[d]
            s, f = s[m], f[m]
        pair = pd.concat([s, f], axis=1).dropna()
        if len(pair) < q * 2:
            continue
        ranks = pair.iloc[:, 0].rank(method="first")
        buckets = pd.qcut(ranks, q, labels=False, duplicates="drop")
        grp = pair.iloc[:, 1].groupby(buckets).mean()
        if buckets.max() == q - 1:
            tops.append(float(grp.loc[q - 1]))
            bots.append(float(grp.loc[0]))

    top_mean = float(np.mean(tops)) if tops else np.nan
    bot_mean = float(np.mean(bots)) if bots else np.nan
    return {
        "top_decile_fwd": top_mean,
        "bottom_decile_fwd": bot_mean,
        "spread": top_mean - bot_mean if tops and bots else np.nan,
        "n_periods": len(tops),
    }
