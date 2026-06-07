"""Walk-forward, IC-weighted composite — the honest way to combine signals.

The trap with blending signals is choosing the weights using the whole history
and then "discovering" they work. Here weights are chosen only from the past:

  - For each signal we compute its daily cross-sectional rank-IC (today's score
    vs the forward `horizon`-day return).
  - An IC observation dated *d* is only *known* at *d + horizon* (its forward
    return must realize). So the blend weight at date *t* is the trailing
    `train`-day mean IC, **shifted by `horizon`** to use only realized history,
    and floored at 0 (we don't lean on a signal that's been hurting).
  - Those weights are renormalized across signals and applied to the daily ranks.

The output is a single causal score panel (the "adaptive composite") that drops
straight into the engine and IC tools, plus the weight history for inspection.
``tests/test_phase2.py`` checks the panel never depends on future data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.signals import Signal, xs_rank


def daily_ic(
    scores: pd.DataFrame,
    close: pd.DataFrame,
    *,
    horizon: int = 21,
    eligible: pd.DataFrame | None = None,
    min_names: int = 10,
) -> pd.Series:
    """Row-wise rank-IC: per-date Spearman corr of score vs forward return.

    Vectorized as the Pearson correlation of the cross-sectional ranks.
    """
    fwd = close.shift(-horizon) / close - 1.0
    mask = scores.notna() & fwd.notna()
    if eligible is not None:
        mask &= eligible.reindex_like(scores).fillna(False)

    sr = scores.rank(axis=1).where(mask)
    fr = fwd.rank(axis=1).where(mask)
    sd = sr.sub(sr.mean(axis=1), axis=0)
    fd = fr.sub(fr.mean(axis=1), axis=0)
    cov = (sd * fd).sum(axis=1)
    denom = np.sqrt((sd**2).sum(axis=1) * (fd**2).sum(axis=1))
    ic = cov / denom.replace(0.0, np.nan)
    ic[mask.sum(axis=1) < min_names] = np.nan
    ic.name = "ic"
    return ic


def adaptive_composite_scores(
    close: pd.DataFrame,
    signals: list[Signal],
    *,
    eligible: pd.DataFrame | None = None,
    train: int = 504,
    horizon: int = 21,
    min_periods: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (composite_scores, weight_history).

    ``weight_history`` is a (dates x signal-name) frame of the normalized blend
    weights actually used each day.
    """
    if min_periods is None:
        min_periods = max(60, train // 3)

    raw = {s.name: s.compute(close) for s in signals}
    ranks = {name: xs_rank(panel) for name, panel in raw.items()}

    weights = {}
    for name, panel in raw.items():
        ic = daily_ic(panel, close, horizon=horizon, eligible=eligible)
        # Trailing-mean IC, shifted by horizon so only realized history is used.
        weights[name] = ic.rolling(train, min_periods=min_periods).mean().shift(horizon).clip(lower=0.0)

    W = pd.DataFrame(weights)
    Wn = W.div(W.sum(axis=1).replace(0.0, np.nan), axis=0)
    # Until enough IC history accrues (or if every signal is flat/negative),
    # fall back to an equal blend rather than going to cash.
    Wn = Wn.fillna(1.0 / len(signals))

    comp = None
    for name in raw:
        term = ranks[name].mul(Wn[name], axis=0)
        comp = term if comp is None else comp.add(term, fill_value=0.0)
    return comp, Wn
