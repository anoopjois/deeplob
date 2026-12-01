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
