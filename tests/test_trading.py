import numpy as np

from lob.trading import select_trades, simulate_day, summarise


def test_no_overlap_and_exact_hold():
    ends = np.arange(10, 40)
    sig = np.zeros(30, int)
    sig[[0, 2, 5, 6, 20]] = [1, -1, -1, 1, 1]   # ends 10, 12, 15, 16, 30
    idx = select_trades(ends, sig, k=5)
    assert ends[idx].tolist() == [10, 15, 30]   # 12 overlaps 10..15; 16 overlaps 15..20


def test_hand_built_book():
    ask = np.array([101., 101, 103, 103])
    bid = np.array([100., 100, 102, 102])
    ends = np.array([0, 1])
    # long at 0: buy ask 101, sell bid at t+2 = 102
    r = simulate_day(ends, np.array([1, 0]), ask, bid, k=2)
    assert np.isclose(r["spread_crossed_bps"][0], (102 / 101 - 1) * 1e4)
    assert np.isclose(r["gross_bps"][0], (102.5 / 100.5 - 1) * 1e4)
    # short at 1: sell bid 100, buy back ask at t+2 = 103 -> loss
    r = simulate_day(ends, np.array([0, -1]), ask, bid, k=2)
    assert np.isclose(r["spread_crossed_bps"][0], (1 - 103 / 100) * 1e4)
    assert np.isclose(r["gross_bps"][0], -(102.5 / 100.5 - 1) * 1e4)


def test_summary_breakeven():
    s = summarise(np.array([4., 2.]), np.array([5., 3.]))
    assert s["breakeven_fee_bps_per_side"] == 1.5 and s["mean_net_bps"]["1.0"] == 1.0
    assert s["hit_rate"] == 1.0
