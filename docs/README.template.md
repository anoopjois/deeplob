# DeepLOB on FI-2010, stress-tested on Binance BTCUSDT

A reproduction of DeepLOB (Zhang, Zohren, Roberts, IEEE TSP 2019, arXiv:1808.03668) on FI-2010,
compared with a logistic regression on order-flow-imbalance (OFI) features, then re-tested on
Binance spot BTCUSDT order books with every modelling choice frozen before any test day was
loaded. Every number below is read from `results/*.json` by `scripts/make_readme_tables.py`;
the script also checks each interpretive sentence against those files and refuses to build
the README if one is not supported.

## 1. Questions and summary

- **Q1.** Does DeepLOB reproduce the paper on FI-2010 (Setup 2, k = 10), and by how much does it
  beat a logistic regression on OFI features?
- **Q2.** On BTCUSDT data, with every modelling choice frozen before the test days are loaded,
  does that margin survive?
- **Q3.** Does either model's signal survive costs (breakeven fee in bps per side)?

**Summary**
1. FI-2010: DeepLOB reaches test accuracy {{fi_acc}} and weighted F1 {{fi_f1w}}, versus {{paper_acc}} and {{paper_f1}} in the paper ({{fi_gap_min_pp}}–{{fi_gap_max_pp}} points below on all four reported metrics).
2. FI-2010: DeepLOB beats the OFI logistic regression by {{fi_d_f1w}} weighted F1 {{fi_d_f1w_ci}} and {{fi_d_f1m}} macro F1 {{fi_d_f1m_ci}} (95% CI).
3. Binance: the margin survives but is smaller, {{bn_d_f1w}} weighted F1 {{bn_d_f1w_ci}} pooled, with every per-day CI above zero.
4. Costs: breakeven fees are {{be_dl}} (DeepLOB) and {{be_lr}} (logistic regression) bps per side, and even perfect foresight breaks even at {{be_or}}, so every row loses at a 1 bps fee.

## 2. Data

**Data sources, credits and download.** Neither dataset is redistributed here; `data/` is gitignored.
- **FI-2010**: A. Ntakaris, M. Magris, J. Kanniainen, M. Gabbouj, A. Iosifidis, "Benchmark
  Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods",
  *Journal of Forecasting* (2018), doi:10.1002/for.2543, arXiv:1705.03233; dataset record
  urn:nbn:fi:csc-kata20170601153214969115 (Fairdata/Etsin). The dataset is
  released under CC BY 4.0, which requires attribution; this citation is that attribution.
  Download it from the Fairdata/Etsin record linked from the paper
  (https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649) and unzip it,
  nested zips included, so that `data/fi2010/BenchmarkDatasets/NoAuction/` exists. Only the
  NoAuction Zscore and DecPre files for fold 7 (Train CF_7, Test CF_7/8/9) are read.
- **Binance BTCUSDT**: historical market data from [Tardis.dev](https://tardis.dev). Tardis
  provides the first day of each month free for every exchange and data type as CSV files,
  without an API key
  ([billing FAQ](https://docs.tardis.dev/faq/billing-and-subscriptions)).
  `scripts/tardis_download.py` fetches `book_snapshot_25` (and `trades`, unused so far) from
  `https://datasets.tardis.dev/v1/binance/book_snapshot_25/YYYY/MM/01/BTCUSDT.csv.gz` into
  `data/tardis/`.

**FI-2010 (Setup 2, NoAuction).** Days 1–7 (`Train_Dst_NoAuction_*_CF_7`) are train, days 8–10
(`Test_*_CF_7/8/9`) are test. DeepLOB reads the Zscore files (as in the paper); the OFI baseline
reads the DecPre files. The five stocks are concatenated stock-major; the train file rebuilds
exactly from the single-day files as {{fi_segments}} (stock, day) segments. Validation is the
last 20% of each stock's train rows, with a purge of at least window + horizon (achieved:
{{fi_purge}} rows). No window or label crosses a stock or day boundary in the main results
(train {{fi_n_train}}, val {{fi_n_val}}, test {{fi_n_test}} windows); the paper-style number
with straddling windows ({{fi_n_ws}} test windows, {{fi_n_straddle}} of them straddling) is
reported alongside. Labels are the provided k = 10 column (see Limitations).

**Binance BTCUSDT (Tardis.dev free files).** `book_snapshot_25` for the first day of each month,
top 10 levels, ordered by exchange timestamp. An event is a snapshot whose top-10 book differs
from the previous kept one ({{frac_kept_train}} of train snapshots kept; median inter-event time
{{inter_event_ms}} ms). Exchange-time gaps over 30 s would split segments; there were
{{n_gaps}}. Input is a causal pooled z-score over the trailing 60 minutes (first hour of each
UTC day used for statistics only).

| Split | Days | Valid window ends |
|---|---|---|
| Train ({{n_train_days}} days) | {{train_first}} … {{train_last}} | {{n_train_ends}} (strided by {{stride}} to {{n_epoch}} per epoch) |
| Val ({{n_val_days}} days) | {{val_days}} | {{n_val_ends}} (all) |
| Test ({{n_test_days}} days) | {{test_days}} | {{n_test_ends}} (all) |

**Freeze procedure.** The split rule ("{{split_rule}}")
is written once to `results/binance_split.json`. Every parse of a day goes through a guard that
refuses test days until `results/freeze.json` exists and the sha256 of every file it lists
still matches ({{n_hashed}} files: checkpoints, validation results, pipeline code, `CLAUDE.md`).
The freeze records the last validation date ({{last_val}}) and every chosen value (alpha, stride,
C, tau per model, DeepLOB best epoch). There was one documented re-freeze, at {{frozen_at}}
(git {{freeze_git}}), replacing the freeze of {{prev_frozen_at}} because "{{prev_reason}}". It
was allowed only because no test day had been parsed, processed or evaluated (the script
checks), and no chosen value changed. The test run is the single Binance entry in
`results/test_log.jsonl`.

## 3. Method

**DeepLOB** (paper architecture, {{params}} parameters, of which LSTM {{params_lstm}}):
- input: the last 100 events × 40 book features (10 levels × ask/bid price and size);
- three conv blocks (1×2 stride 2, 1×2 stride 2, 1×10), each followed by two 4×1 convs, {{conv}} filters, LeakyReLU, no BatchNorm;
- Inception module: 1×1→3×1, 1×1→5×1, maxpool 3×1→1×1, {{inc}} filters per branch;
- LSTM(64) → softmax over down / stationary / up;
- cross-entropy, Adam lr {{lr}}, eps {{eps}}, batch {{batch}}, early stopping on validation accuracy (patience {{patience}}, max {{max_epochs}} epochs).

**OFI baseline.** Multinomial logistic regression (L2, C chosen on validation) on 60 features: the
multi-level OFI at levels 1–10, each summed over the last {1, 5, 10, 25, 50, 100} snapshots inside
the same 100-event window, standardised with train statistics. On Binance it uses the raw
(unnormalised) book, as DecPre is used on FI-2010. OFI at level m:

```
e_n = q^b_n 1{P^b_n >= P^b_(n-1)} - q^b_(n-1) 1{P^b_n <= P^b_(n-1)}
    - q^a_n 1{P^a_n <= P^a_(n-1)} + q^a_(n-1) 1{P^a_n >= P^a_(n-1)}
```

A majority-class baseline is also reported.

**Labels.** l_t = (mean of the next k mids − mid_t) / mid_t; up if l_t > alpha, down if
l_t < −alpha, otherwise stationary. FI-2010 uses the provided k = 10 labels. Binance uses
k = 100 events (median horizon {{hor_test}} s on test), with alpha = {{alpha}} chosen on train
so the train classes are balanced ({{train_mix}} down / stationary / up).

**Trading rule (Binance).** Go long if P(up) ≥ tau, short if P(down) ≥ tau, and hold exactly k
events, with no overlapping positions and no holding across a gap. Returns are spread-crossed
(buy at the ask, sell at the bid from the actual snapshots), plus fees per side in
{ {{fees}} } bps. tau comes from { {{tau_grid}} } on validation, maximising mean spread-crossed
bps per trade at zero fee with at least {{min_trades}} validation trades (DeepLOB {{tau_dl}},
logistic regression {{tau_lr}}).

**Perfect-foresight row.** Trade on the true label with the same rule and costs. It is never
used for tuning. Each model is reported as a share of it two ways: total zero-fee PnL (headline)
and mean bps per trade (secondary; this flatters selective high-tau rules).

**Statistics.** The DeepLOB-minus-logreg F1 CIs use a paired moving-block bootstrap (1000
resamples, 95% percentile). The block length is max(window + horizon, the first lag at which the
autocorrelation of the per-sample correctness difference drops below {{acf_thresh}}). The floor sets it:
{{fi_block}} on FI-2010 (autocorrelation rule {{fi_acf}}) and {{bn_block}} on Binance
(autocorrelation rule {{bn_acf_min}}–{{bn_acf_max}}). The mean-bps CI uses the same bootstrap
over time-ordered trades.

## 4. Results

### FI-2010 test (Q1)

{{TABLE:fi_test}}

{{TABLE:fi_diff}}

DeepLOB is {{fi_gap_acc_pp}} points below the paper on accuracy and {{fi_gap_f1_pp}} on weighted
F1. Including straddling windows changes its accuracy by less than {{straddle_pp}} point. The test days are
more stationary-heavy than validation (stationary share {{fi_test_stat}} vs {{fi_val_stat}}).
Every F1-difference CI, pooled and per day, excludes zero.

### Binance test (Q2)

{{TABLE:bn_cls}}

{{TABLE:bn_mix}}

DL = DeepLOB, LR = logistic regression. DeepLOB has the higher accuracy on every test day, and
the F1 gap ranges from {{day_d_min}} to {{day_d_max}} (weighted) across days; every CI excludes
zero. The pooled margin ({{bn_d_f1w}}) is smaller than on FI-2010 ({{fi_d_f1w}}). The stationary
share swings from {{stat_min}} ({{stat_min_day}}) to {{stat_max}} ({{stat_max_day}}). DeepLOB's
predicted stationary share ranks the days in the same order as the true share, but it
under-predicts stationary on the least stationary day and over-predicts it on the most
stationary day.

### Binance test trading (Q3)

{{TABLE:bn_trade}}

{{TABLE:bn_fee}}

Every row is profitable at zero fee and loses at 1 bps per side. Measured by total PnL, DeepLOB
captures {{share_dl}} of perfect foresight and the logistic regression {{share_lr}}. Their
per-trade shares are higher ({{pt_share_dl}} and {{pt_share_lr}}); they take {{n_tr_dl}} and
{{n_tr_lr}} trades against the oracle's {{n_tr_or}}. The daily t-stat uses
{{n_test_days_t}} days.

## 5. Figures

![Binance per-day F1 difference](docs/figures/binance_f1_diff.png)

![DeepLOB validation accuracy](docs/figures/deeplob_val_accuracy.png)

![Net bps per trade vs fee](docs/figures/net_bps_vs_fee.png)

## 6. Limitations

- **FI-2010 labels are not reproducible from the rows.** Recomputing the k = 10 labels from the
  DecPre mids matched at best {{label_best}} of rows (threshold {{label_thresh}}). The provided
  labels are used as ground truth, as in the paper and the official code; the diagnostic is in
  `NOTES.md`.
- **One seed per dataset.** Each DeepLOB run took longer than the 45-minute limit for extra
  seeds (FI-2010 {{fi_minutes}} min, Binance {{bn_minutes}} min), so seed-to-seed variance is
  unmeasured.
- **Binance sampling.** Tardis book snapshots of Binance depth updates (median inter-event
  {{inter_event_ms}} ms), and one day per month only ({{n_train_days}} / {{n_val_days}} /
  {{n_test_days}} days).
- **Execution model.** Zero latency, no queue position or market impact, and shorting spot BTC
  is assumed symmetric to going long.
- **Single horizon.** k = 100 events (median {{hor_test}} s) caps even perfect foresight at a
  breakeven of {{be_or}} bps per side; longer horizons were not tested.
- **Alpha fixed on train.** Class balance drifts on test days (stationary share {{stat_min}}–{{stat_max}}).
- **tau objective.** tau maximises mean bps per trade, not total PnL, which favours few, large
  trades.
- **Cross-dataset F1.** F1 gaps are not directly comparable between FI-2010 and Binance, whose
  class balances differ.
- **Architecture vs released code.** The authors' released code uses 32 conv / 64 Inception
  filters; this repo follows the paper's {{conv}}/{{inc}} (Decision 13 in `CLAUDE.md`, details in
  `NOTES.md`).

## 7. Reproduce

```bash
/opt/homebrew/bin/python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/python -m pytest -q

# FI-2010: unzip the dataset so data/fi2010/BenchmarkDatasets/NoAuction/ exists
.venv/bin/python scripts/fi_prepare.py --seed 0
.venv/bin/python scripts/fi_baseline.py --seed 0
caffeinate -i .venv/bin/python -u scripts/fi_deeplob.py --seed 0 > logs/fi_deeplob_seed0.log 2>&1
.venv/bin/python scripts/fi_test.py --seed 0                    # one-shot; refuses a second run

# Binance: download (bytes only), process train/val, train, choose C and tau, freeze
.venv/bin/python scripts/tardis_download.py --seed 0
.venv/bin/python scripts/bn_prepare.py --seed 0
.venv/bin/python scripts/bn_oracle.py --split val --seed 0
caffeinate -i .venv/bin/python -u scripts/bn_deeplob.py --seed 0 > logs/bn_deeplob_seed0.log 2>&1
.venv/bin/python scripts/bn_baseline.py --seed 0
.venv/bin/python scripts/bn_tau.py --seed 0
git commit -am "..." && .venv/bin/python scripts/freeze.py --seed 0   # needs a clean tree

# Binance test (only after the freeze; the guard refuses before)
.venv/bin/python scripts/bn_prepare.py --seed 0 --split test
.venv/bin/python scripts/bn_test.py --seed 0                    # one-shot; refuses a second run

.venv/bin/python scripts/make_readme_tables.py --seed 0
```
