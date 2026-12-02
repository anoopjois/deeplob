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


def test_signal_from_proba_and_choose_tau():
    import numpy as np
    from lob.trading import choose_tau, signal_from_proba
    p = np.array([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0.3, 0.4, 0.3], [0.5, 0.0, 0.5]])
    assert signal_from_proba(p, 0.5).tolist() == [-1, 1, 0, 1]
    assert signal_from_proba(p, 0.65).tolist() == [0, 1, 0, 0]
    # rising book: longs win, confident longs only at the start of the day
    n = 3000
    mid = 100 + np.arange(n) * 0.01
    ask, bid = mid + 0.001, mid - 0.001
    ends = np.arange(n - 10)
    pr = np.tile([0.1, 0.2, 0.7], (len(ends), 1))
    pr[::2] = [0.45, 0.0, 0.55]
    dd = [dict(day="d", ends=ends, ask=ask, bid=bid)]
    r = choose_tau(dd, [pr], k=10, min_trades=5)
    assert r["tau"] is not None and all(g["mean_spread_crossed_bps"] > 0 for g in r["grid"] if g["n_trades"])
    assert [g for g in r["grid"] if g["tau"] == 0.75][0]["n_trades"] == 0


def test_trading_table_shares():
    import numpy as np
    from lob.trading import trading_table
    orc = dict(spread_crossed_bps=np.array([2.0, 2.0, 2.0, 2.0]), gross_bps=np.zeros(4),
               per_day=[dict(day="a", n_trades=4, pnl_spread_crossed_bps=8.0)])
    o = trading_table(orc, None, n_boot=10)
    m = trading_table(dict(spread_crossed_bps=np.array([3.0]), gross_bps=np.zeros(1),
                           per_day=[dict(day="a", n_trades=1, pnl_spread_crossed_bps=3.0)]), o, n_boot=10)
    assert o["total_spread_crossed_bps"] == 8.0
    assert m["share_of_oracle_total_pnl"] == 3.0 / 8.0
    assert m["share_of_oracle_mean_bps_per_trade"] == 1.5
