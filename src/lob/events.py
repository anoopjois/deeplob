"""Segments from exchange-time gaps, and the top-10 change event filter."""
from __future__ import annotations

import numpy as np

US = 1_000_000
DAY_US = 86_400 * US


def gap_segments(ts_us: np.ndarray, max_gap_us: int = US) -> np.ndarray:
    """Segment id per row; a new segment starts after any consecutive dt > max_gap_us."""
    return np.concatenate([[0], np.cumsum(np.diff(ts_us) > max_gap_us)]).astype(np.int64)


def gap_stats(ts_us: np.ndarray, day_start_us: int, max_gap_us: int = US) -> dict:
    """Gaps > max_gap_us between consecutive rows, plus the edges of the UTC day.

    `frac_of_day` = total gap time (interior + edges) / 24 h.
    """
    d = np.diff(ts_us)
    interior = d[d > max_gap_us]
    lead = ts_us[0] - day_start_us
    tail = day_start_us + DAY_US - ts_us[-1]
    edges = [x for x in (lead, tail) if x > max_gap_us]
    total = interior.sum() + sum(edges)
    return dict(n_gaps=int(len(interior)), n_edge_gaps=len(edges),
                gap_time_s=float(total / US), frac_of_day=float(total / DAY_US),
                max_gap_s=float(max([0, *interior, *edges]) / US),
                lead_s=float(lead / US), tail_s=float(tail / US))


def filter_events(X: np.ndarray, seg_id: np.ndarray) -> np.ndarray:
    """Keep mask: first row of each segment, and every row whose top-10 book differs from the
    previous row. Comparing with the previous row is equivalent to comparing with the previous
    kept row (a dropped row equals the last kept one). NaN == NaN counts as unchanged."""
    a, b = X[1:], X[:-1]
    changed = ~((a == b) | (np.isnan(a) & np.isnan(b))).all(axis=1)
    new_seg = seg_id[1:] != seg_id[:-1]
    return np.concatenate([[True], changed | new_seg])
