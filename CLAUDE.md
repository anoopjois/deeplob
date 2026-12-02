# DeepLOB on FI-2010, stress-tested on self-recorded Binance BTC-USDT

Refs: Zhang, Zohren, Roberts, "DeepLOB", IEEE TSP 2019, arXiv:1808.03668 (+ authors' official
code, github zcakhaa). Ntakaris et al. 2018 (FI-2010). Cont, Kukanov, Stoikov 2014 (OFI).
Xu, Gould, Howison 2019 (multi-level OFI). Prata et al. 2024, LOBCAST, arXiv:2308.01915.

## Questions
Q1. Does my DeepLOB reproduce the paper on FI-2010 (Setup 2, k=10), and by how much does it
    beat a logistic regression on OFI features?
Q2. On BTC-USDT data, with every modelling choice frozen before the test days are loaded,
    does that margin survive?
Q3. Does either model's signal survive costs? Report the breakeven fee in bps per side.

## Hard rules
- PyTorch, numpy, pandas, pyarrow, scipy, scikit-learn (baseline only), matplotlib,
  pytest. Pinned requirements.txt, venv in .venv.
- Every number in README.md or any report is read from results/*.json written by a script.
  Never hand-type a number.
- Fixed seeds; every script takes --seed and saves its config next to its outputs.
- No test peeking. Hyperparameters, alpha, tau, C and early stopping are all chosen on
  validation. Every test evaluation is appended to results/test_log.jsonl (time, git hash,
  config). Binance test days are not loaded by any code before the freeze (results/freeze.json).
- Chronological splits only. Purge gap >= window + horizon between train/val/test. No window
  or label may straddle a stock boundary or day boundary (FI-2010) or an exchange-time gap
  > 30 s (Binance).
- Device: mps if available, else cpu; float32 is fine.
- Any job > ~2 min: run it in the background wrapped in caffeinate -i, log to
  logs/<name>.log, and give me an ETA first.
- data/, checkpoints/ and logs/ are gitignored. Small commits once tests pass.
- Do not change this spec without asking. If something in it is wrong or fails, stop and
  tell me.

## FI-2010
- NoAuction. Zscore files feed DeepLOB (as in the paper); DecPre files feed the OFI baseline.
  Files are features x events: transpose.
- Rows 0-39: 10 levels x (ask price, ask vol, bid price, bid vol). Verify, don't assume:
  ask1 > bid1 everywhere, ask prices increase and bid prices decrease with level.
- Last 5 rows: labels for horizons k = 10, 20, 30, 50, 100; classes up/stationary/down.
  Verify the encoding and horizon order against the dataset docs; report class balances.
  Use k=10 only.
- Assert that the Zscore and DecPre files have identical event counts and label rows.
  Check that DecPre is a pure scaling (preserves price comparisons and volume ratios); report.
- Setup 2: days 1-7 train (last 20% chronologically = validation), days 8-10 test.
- The 5 stocks are concatenated. Detect stock/day boundaries (e.g. price-level jumps in
  DecPre), report how many windows straddle them, drop those in main results, and also
  report the with-straddles number for comparability with the paper.

## Binance BTCUSDT (Tardis.dev historical data)
- Source: Tardis.dev free files (first day of each month, no API key), Binance spot BTCUSDT:
  https://datasets.tardis.dev/v1/binance/book_snapshot_25/YYYY/MM/01/BTCUSDT.csv.gz
  and .../trades/... for the same days (downloaded for later). Days: 2025-01-01 to the latest
  available first-of-month. Raw files in data/tardis/<kind>/YYYY-MM-DD.csv.gz.
- Use the top 10 of the 25 levels. Order rows by exchange timestamp; keep local_timestamp.
  Exchange-time gaps > 30 s split segments. Report the number of gaps > 30 s and the fraction
  of each day's time they cover; flag any train/val day losing > 5%.
- Event = a snapshot whose top-10 book (any price or size) differs from the previous kept one.
  Report the fraction kept and the median inter-event time.
- Split by date, chronological: earliest round(0.7 N) days = train, next 2 = val, all later days
  = test. The guard blocks loading (parsing) any test day until results/freeze.json exists and
  its hashes match; freeze.json records the rule and the last val date. Downloading raw bytes
  without parsing is allowed.
- Normalisation: causal pooled z-score (all 20 price columns share one mean/std, all 20 volume
  columns share another) from kept events in the trailing 60 minutes [t - 60 min, t). The first
  hour of each UTC day is used for stats only. A row is invalid if its trailing 60 min holds
  < 1,000 kept events; report how many rows that drops.
- Labels: same rule as FI-2010, l_t = (mean of next k mids - p_t)/p_t, with k = 100 events.
  alpha chosen on train so classes are roughly balanced. Report the median wall-clock
  (exchange-time) horizon in seconds.

## Models
DeepLOB: input 100 x 40. Three conv blocks: [1x2 stride (1,2)] then [1x2 stride (1,2)] then
[1x10], each followed by two 4x1 convs, 16 filters, LeakyReLU(0.01). Then the Inception module
(1x1->3x1, 1x1->5x1, maxpool3x1->1x1, 32 filters each), LSTM(64), softmax over 3 classes.
Where the paper and the official code disagree (branch count, padding), follow the code and
log the discrepancy in NOTES.md. No BatchNorm unless training fails; ask first.
Training: CE loss, Adam lr=0.01 eps=1, batch 32, early stop on val accuracy, patience 20,
max 200 epochs.
Seeds: seed 0 first. Run seeds 1-2 only if one run takes < 45 min; otherwise report 1 seed
and say so.

Baseline: multinomial logistic regression (L2, C chosen on val), using only the 100-snapshot
lookback DeepLOB sees. Features: level-1 OFI and multi-level OFI (levels 1-10), each summed
over the last {1, 5, 10, 25, 50, 100} snapshots. Standardise with train stats.
  OFI at level m: e_n = q^b_n 1{P^b_n >= P^b_{n-1}} - q^b_{n-1} 1{P^b_n <= P^b_{n-1}}
                       - q^a_n 1{P^a_n <= P^a_{n-1}} + q^a_{n-1} 1{P^a_n >= P^a_{n-1}}
  Unit-test e_n on hand-built cases (bid up / same / down; ask up / same / down).
Also report a majority-class baseline.

## Evaluation
- Accuracy and precision/recall/F1, both weighted (the paper's convention) and macro.
- Deep minus baseline F1: paired moving-block bootstrap on test (block length stated and
  justified, 1000 resamples), 95% CI.
- Trading (Binance test only): long if P(up) >= tau, short if P(down) >= tau, hold exactly
  k events, no overlapping positions; tau chosen on val. Per trade:
  gross = mid(t+k)/mid(t) - 1 (actual mid, not the smoothed label);
  spread-crossed = buy at ask, sell at bid from the actual snapshots;
  plus fees per side in {0, 1, 7.5, 10} bps.
  Report for both models: n trades, hit rate, mean bps/trade (gross, spread-crossed),
  breakeven fee per side, daily PnL and its t-stat.
- Perfect-foresight row (val and test): trade on the true label with the same rule (enter if
  the label is up/down, hold k events, no overlap, spread-crossed prices, same fee grid).
  Report its mean bps per trade and breakeven fee, and each model's mean bps as a fraction of
  it. No tuning uses this row.

## Report format after each step
A short table of numbers read from json, then 2-3 sentences on what they show and anything
surprising. No claims beyond the numbers.

## Decisions (P1)
1. Data: Tardis free files (see Binance section) replace the live recorder; recorder,
   rec_status, parquet-durability and aggTrade decisions are dropped.
2. Order by exchange timestamp, keep local_timestamp; exchange-time gaps > 30 s split segments
   (changed from 1 s: the P1 report found all gaps <= 4.02 s, i.e. a quiet book, not outages).
3. Split: train = earliest round(0.7 N) days, val = next 2, test = the rest; guard tied to
   results/freeze.json (rule, last val date, hashes).
4. Normalisation: trailing-60-min causal pooled z-score; first hour per day stats only; rows with
   < 1,000 kept events in the trailing window are invalid.
5. tau on val from {0.50, 0.55, ..., 0.95}, maximising MEAN spread-crossed bps per trade at 0 fee,
   subject to >= 200 val trades. Headline trading statistic: mean spread-crossed bps per trade
   with a moving-block bootstrap 95% CI (same method as the F1 CI); daily-PnL t-stat secondary.
6. Baseline features: 60 MLOFI features (levels 1-10 x sums over {1,5,10,25,50,100}).
7. Paper reference numbers live in config/paper_reference.json (with table and setup); it is the
   only hand-entered numeric file.
8. Metrics implemented in numpy, cross-checked against sklearn in a test.
9. FI-2010 val = last 20% of each stock's rows (report file ordering anyway). Verify horizon
   units and label encoding by recomputation; stop if the match rate < 95%. DeepLOB follows the
   authors' Keras code; check against the repo and log differences in NOTES.md.
10. Binance compute: training window ends subsampled with a stride so one epoch is ~200k windows,
    same ends for both models; val/test evaluated on all valid ends; report the stride.
11. Trading table gets a perfect-foresight row (true label, same trading rule and costs),
    reported on val now and on test in P7, with each model's mean bps as a fraction of it.
    It is never used for tuning.
12. FI-2010 labels: recomputation reached only 0.677 match for the k=10 row (NOTES.md), below the
    95% bar. Decision: keep the provided labels as ground truth (as the paper and official
    code do); for straddle dropping and purges treat the k=10 label as looking 10 rows ahead.
    The diagnostic goes into the README limitations.
13. DeepLOB architecture = the paper's: 16 filters in every conv layer, Inception@32 (32 per
    branch, 3 branches), LeakyReLU(0.01), no BatchNorm, Adam lr 0.01 eps 1, batch 32. This
    overrides "follow the code" for filter counts: all released code versions use 32/64 (BatchNorm
    and lr 1e-4 only in the 2021 PyTorch rewrite). Differences are logged in NOTES.md.
14. Binance DeepLOB compute cap (pre-declared at epoch 41 of seed 0, before any result past it):
    if seed 0 has not early-stopped by epoch 100, the run is stopped after epoch 100 completes
    and the best-val checkpoint already saved is used (scripts/cap_watch.sh,
    bn_deeplob.py --finalize). Outcome: not triggered; seed 0 early-stopped at epoch 53 (patience); best epoch 33.
