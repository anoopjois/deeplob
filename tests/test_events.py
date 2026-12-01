import numpy as np

from lob.events import US, filter_events, gap_segments, gap_stats


def test_gap_split_threshold():
    ts = np.array([0, 900_000, 1_800_000, 3_000_000, 3_100_000]) # dt: .9, .9, 1.2, .1 s
    assert gap_segments(ts).tolist() == [0, 0, 0, 1, 1]


def test_exactly_one_second_is_not_a_gap():
    assert gap_segments(np.array([0, US])).tolist() == [0, 0]


def test_gap_stats_counts_edges():
    day0 = 0
    ts = np.array([0, 2 * US, 86_400 * US - 1])
    g = gap_stats(ts, day0)
    assert g["n_gaps"] == 2 and g["n_edge_gaps"] == 0
    assert abs(g["frac_of_day"] - (86_400 * US - 1) / (86_400 * US)) < 1e-12


def test_filter_events_duplicates_and_new_segment():
    X = np.array([[1., 2.], [1., 2.], [1., 3.], [1., 3.], [1., 3.], [np.nan, 3.], [np.nan, 3.]])
    seg = np.array([0, 0, 0, 0, 1, 1, 1])
    keep = filter_events(X, seg)
    assert keep.tolist() == [True, False, True, False, True, True, False]
