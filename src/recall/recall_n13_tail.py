"""N13-5258 Tail, an exploratory route on frozen point-in-time panels."""

import numpy as np
import pandas as pd

LIMIT = 100
WINDOW = 21
WEIGHT = 400


def select_tail(bars, percentiles, anchor, eligible):
    """Return column indices and raw scores for one session ending at T.

    The internal 4310 order is the positional prior, never a second output.
    Ties retain the frozen panel column order.
    """
    n = len(eligible)
    if bars.shape != (WINDOW, n, 7) or percentiles.shape != (3, n) or eligible.dtype != bool:
        raise ValueError("Expected 21 sessions and matching stock axes")
    if (
        anchor.shape != (500,)
        or anchor.dtype.kind not in "iu"
        or np.unique(anchor).size != 500
        or np.any(anchor < 0)
        or np.any(anchor >= n)
        or not eligible[anchor].all()
    ):
        raise ValueError("Invalid steadyTilt anchor")
    ids = np.flatnonzero(eligible)
    group_inputs = percentiles[:, ids]
    if not np.isfinite(group_inputs).all() or (group_inputs <= 0).any() or (group_inputs > 1).any():
        raise ValueError("Invalid grouping percentiles")
    data = bars[:, ids].astype(float)
    if not np.isfinite(data).all() or (data <= 0).any():
        raise ValueError("Incomplete eligible history")
    _, high, low, close, _, cash, factor = data.transpose(2, 0, 1)
    h, log_low, c = [np.log(x * factor) for x in (high, low, close)]
    scale = np.maximum(0.003, np.median(h - log_low, axis=0))
    weights = cash / cash.sum(0)
    response = (np.diff(c, axis=0)[1:] * weights[1:-1]).sum(0) / scale
    drop = ((h - c) * weights).sum(0) / scale
    support = (((log_low[:-1] <= c[-1]) & (h[:-1] >= c[-1])) * weights[:-1]).sum(0)
    ranks = pd.DataFrame(np.stack([support, -drop, response])).rank(axis=1, pct=True).to_numpy()
    v, p, a = (group_inputs * 4.999999).astype(int)
    cell = 25 * v + 5 * p + a
    count = np.bincount(cell)[cell]
    centered = []
    for y in ranks - 0.5:
        others = np.bincount(cell, weights=y)[cell] - y
        centered.append(y - others / (count + 9))
    prior = percentiles[0].astype(float)
    prior[~eligible] = -np.inf
    prior[anchor] = -np.inf
    positions = np.empty(n)
    positions[np.argsort(-prior, kind="stable")] = len(anchor) + np.arange(n)
    positions[anchor] = np.arange(len(anchor))
    scores = -positions[ids] + WEIGHT * np.min(centered, axis=0)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite Tail score")
    top = np.argsort(-scores, kind="stable")[:LIMIT]
    return ids[top], scores[top]
