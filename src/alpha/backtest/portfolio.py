"""Portfolio construction rules (long-only)."""
from __future__ import annotations

import numpy as np


def equal_weight_topn(scores: np.ndarray, eligible: np.ndarray, top_n: int) -> np.ndarray:
    """Equal-weight the top-N eligible names by score.

    ``scores`` and ``eligible`` are 1-D arrays over the ticker axis. Returns a
    weight vector summing to 1 (or 0 if nothing is eligible).
    """
    s = np.where(eligible, scores, np.nan)
    valid = np.isfinite(s)
    n_valid = int(valid.sum())
    w = np.zeros_like(s, dtype=float)
    if n_valid == 0:
        return w
    k = min(top_n, n_valid)
    # argpartition for the k largest finite scores.
    masked = np.where(valid, s, -np.inf)
    idx = np.argpartition(masked, -k)[-k:]
    w[idx] = 1.0 / k
    return w
