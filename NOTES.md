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

## DeepLOB: paper vs authors' code (checked 2026-12-01)
Code read: github zcakhaa/DeepLOB-...-Limit-Order-Books. The first release (4adde33, 2020-01,
`jupyter/run_train_represent.ipynb`) is the original Keras code. Later versions are
`run_train_tensorflow-version1.ipynb` and `run_train_pytorch.ipynb` (ff14d7c, 2021-07).
Paper: arXiv:1808.03668 (ar5iv text). Paper numbers are in config/paper_reference.json.

| item | paper | original Keras code (4adde33) | later TF v1 / PyTorch code | this repo |
|---|---|---|---|---|
| conv filters | 16 | 32 | 32 | 16 (spec; configurable) |
| Inception filters per branch | 32 | 64 | 64 | 32 (spec; configurable) |
| Inception branches | 3 (1x1->3x1, 1x1->5x1, maxpool->1x1) | same 3 | same 3 | same 3 |
| 4x1 conv padding | zero padding, time dim unchanged | 'same' | Keras 'same' / PyTorch none (time shrinks) | 'same', Keras-style 1 top / 2 bottom |
| BatchNorm | not mentioned | none | PyTorch: after every conv | none |
| Dropout | not mentioned | none | TF v1: MC dropout 0.2 before LSTM | none |
| activation | LeakyReLU 0.01 | LeakyReLU 0.01 | same | LeakyReLU 0.01 |
| optimiser | Adam lr 0.01, eps 1 | Adam lr 0.01, eps 1 | Adam lr 1e-4 | Adam lr 0.01, eps 1 (spec) |
| batch size | 32 | 64 | 128 (TF v1) / 64 (PyTorch) | 32 (spec) |
| early stopping | val accuracy, patience 20 (~100 epochs on FI-2010) | none: 200 epochs, validation_data = test set | checkpoint on val loss (TF v1) / val loss, 50 epochs (PyTorch) | val accuracy, patience 20, max 200 |
| validation set | not stated for FI-2010 | the test set | last 20% of train file columns (stock-major, so mostly stock 5) | last 20% of each stock (Decision 9) |
| input file | not stated | DecPre | DecPre | Zscore (spec) |
| label row used | k = 10 for the table | column 3 (k = 50) in the "represent" notebook | k index 4 (k = 100) | row 0 (k = 10) |
| windows across stock/day boundaries | not discussed | yes (whole concatenated file) | yes | dropped (main); also reported with straddles |
| output | softmax | Dense softmax + categorical CE | PyTorch: softmax output fed to CrossEntropyLoss (double softmax) | logits + CrossEntropyLoss |
| init | not stated | Keras defaults | framework defaults | Keras defaults (glorot, orthogonal recurrent, forget bias 1) |

Parameter count: in the paper configuration (16/32), the model has 60,947 parameters, of which the
LSTM is 41,472. The paper's "about 60,000" (Sec. IV.B) and Table III's "60k" therefore refer to the
whole model. The code configuration (32/64) has 142,691. This suggests the paper's numbers come from
a 16/32 model, even though every released code version is 32/64.

Adam eps: Keras adds epsilon to sqrt(v) before bias correction, which makes the effective eps
eps / sqrt(1 - beta2^t). With beta2 = 0.999 this exceeds 1 only during the first few thousand
steps (about one FI-2010 epoch). PyTorch's eps = 1 is used here.

Overfit check: with Adam lr 1e-3, the model memorises 256 random-label samples in about 150
steps (tests/test_deeplob.py). With the spec optimiser (lr 0.01, eps 1) and full-batch updates
it did not memorise them within 3000 steps: accuracy reached about 0.57, then collapsed back
twice to the uniform-loss plateau.

## MPS memory
Without a periodic `torch.mps.synchronize()`, MPS driver memory grew by about 9.4 MB per training
step. The first timing run hit an out-of-memory error at roughly 17 GB of driver allocations.
`train_epoch` now syncs every 50 steps, which keeps driver memory flat (about 1.6 GB) at the same
speed.

## Decision 13: paper architecture (16/32), overriding "follow the code" (2026-12-01)
The user decided to implement the paper's 16-filter conv / Inception@32 architecture, because the
reference numbers come from it. How the repo differs from the paper, by version:
- Filters: every released version uses 32 conv / 64 Inception filters. That includes the
  original Keras first release (4adde33, 2020-01), not only the 2021 PyTorch rewrite.
- BatchNorm: only the 2021 PyTorch rewrite (after every conv). Absent in the Keras versions and
  the paper.
- lr: the original Keras code matches the paper (Adam lr 0.01, eps 1). TF v1 and PyTorch use lr 1e-4.
- Padding: Keras versions use 'same' on the 4x1 convs, as the paper says. PyTorch uses none,
  so time shrinks.
- Branch count: 3 in all versions and in the paper, so no difference.
- Paper text verified for conv filters: only the Fig. 3 caption ("1x2@16 represents a
  convolutional layer with 16 filters"). "All conv layers 16" is consistent with this and with
  the 60k-parameter count, but the figure image itself was not read.

## Binance DeepLOB compute cap (Decision 14)
- Declared while seed 0 was at epoch 41 (val acc still creeping up ~0.001 per few epochs;
  epochs had slowed from ~2.3 to ~4 min, mostly the 1.2M-end val pass). Remaining budget to
  the 200-epoch maximum would have been ~10 h.
- Rule: if not early-stopped by epoch 100, stop after epoch 100 completes; use the best-val
  checkpoint saved on the last improvement. Selection is still purely on val accuracy (the
  best epoch <= 100), so no test information enters. The cap is not in the paper.
- Mechanics: scripts/cap_watch.sh polls the per-epoch json and kills the process 20 s after
  epoch 100 is recorded; bn_deeplob.py --finalize checks the checkpoint epoch equals the best
  epoch in the history and that its re-computed val accuracy matches, then writes status "capped".
- Outcome: not triggered; seed 0 early-stopped at epoch 53 (patience); best epoch 33.

## Re-freeze before the Binance test (2026-12-02)
- Why: a reporting fix requested before the test run. The per-trade "share of perfect
  foresight" (model mean bps / oracle mean bps) flatters selective high-tau rules, which pick
  large moves while the oracle trades every up/down label. trading_table() now also reports the
  total zero-fee spread-crossed PnL of each row and of the oracle; the headline share is
  share_of_oracle_total_pnl (model total / oracle total), and the per-trade ratio is kept as the
  secondary share_of_oracle_mean_bps_per_trade.
- This changed src/lob/trading.py, which freeze.json hashes, so the old freeze no longer
  verified. Re-frozen with scripts/freeze.py --refreeze, which refuses if any test day was ever
  parsed or processed, a test data report exists, or test_log.jsonl has a Binance entry (none
  did). The old manifest is archived in results/freeze_history/ and listed under "previous" in
  results/freeze.json.
- No modelling choice changed: alpha, stride, C, tau per model and the DeepLOB checkpoint are
  identical (bn_tau.py re-run on val gives the same taus; see binance_tau_val.json).
- The one-shot test script (scripts/bn_test.py) was written and committed before this freeze.
