# NOTES

Discrepancies, decisions and observations, appended as the project proceeds.

## Environment
- Python 3.13 venv (system default python3 is 3.15, which lacks some wheels).

## FI-2010 data findings (scripts/fi_prepare.py -> results/fi2010_checks.json)
- The Zscore files are a single per-column affine map of DecPre over the whole file, not a
  previous-day normalisation. Test CF_7 uses the Train CF_7 stats; Test CF_8/CF_9 use the
  fold-8/9 train stats (days 1-8 / 1-9), so test days 9 and 10 are on a slightly different scale
  from training.
- Train CF_7 rebuilds exactly (book and labels) from the single-day files (day 1 = Train CF_1,
  day d = Test CF_{d-1}), concatenated stock-major. So the (stock, day) segments are known
  exactly: 35 in train, 5 per test day.
- Recomputed labels do not reach the 95% match threshold (see the json). Stopped there, as
  Decision 9 requires.

## FI-2010 label recomputation diagnostic (generated from results/fi2010_checks.json)
Recomputed labels from DecPre mids on Train CF_7, within (stock, day) segments, encoding 1 = up, 2 = stationary, 3 = down; horizons h (rows) [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 20, 30, 50, 100]; 42 alphas (0, a geometric grid 1e-6..3e-3, and 0.002). Rule A: (mean(mid[t+1..t+h]) - mid[t]) / mid[t]; rule B: (m+ - m-) / m-, m- = mean(mid[t-h+1..t]).

| label row | best match | h (rows) | rule | alpha | match at h=10, rule A, alpha=0.002 |
|---|---|---|---|---|---|
| 0 | 0.677 | 2 | B | 0 | 0.606 |
| 1 | 0.797 | 2 | B | 0 | 0.495 |
| 2 | 0.732 | 3 | B | 0 | 0.419 |
| 3 | 0.689 | 5 | B | 0 | 0.318 |
| 4 | 0.682 | 11 | B | 0 | 0.194 |

Best match for the k=10 row: 0.677 (< 0.95 threshold), so the labels cannot be reproduced from the rows we have. Hypothesis (untested): the labels were computed from event-level mid-prices between the sampled rows (Ntakaris horizons 1, 2, 3, 5, 10 are in samples; the best-fit h rises in that pattern), which are not in the files. Decision 12: keep the provided labels as ground truth (as the paper and official code do); treat k=10 as 10 rows ahead for straddle dropping and purges. Goes into the README limitations.
