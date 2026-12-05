# Forecasting retail sales

Which forecast works best for items that sell daily and items that often sell zero units? This benchmark predicts the next 28 days of unit sales for each sampled Walmart item–store pair.

## Run the weekly baseline

Requires Python 3.10 or later. The demo generates two synthetic series locally.

```sh
python3 benchmark.py --demo
python3 -m unittest -v
```

Download and extract the [M5 competition sales data](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data), then run:

```sh
python3 benchmark.py --sales data/sales_train_evaluation.csv --limit 100 --output m5-scores.csv
```

A seeded uniform sample selects up to 100 rows. The benchmark reserves the final six nonoverlapping 28-day periods and expands the available history at each origin. Compare configurations on the first five origins and assess the selected configuration on the final holdout. The weekly seasonal naïve baseline repeats the last seven observed days four times.

## Read the scores

Each CSV row identifies the final observed day index (starting at 1), split, model, and group. The intermittent group has at least 50% zero-sales days before the first origin. The steady group contains the remaining series. This operational grouping includes pre-launch zeros when present.

- **MASE** averages per-series mean absolute errors scaled by the mean absolute seven-day difference in each series’ training history. `mase_series` counts series with a positive scale.
- **WAPE (%)** divides the sum of absolute errors by total observed units in the group and multiplies by 100. Higher-volume items have greater influence.

Undefined scores have empty CSV fields. Synthetic demo scores demonstrate the workflow. Use the M5 or Online Retail II runs to evaluate performance on actual sales.

### Reference run

On 100 sampled item–store pairs, the weekly baseline scored **1.938 MASE** and **87.90% WAPE** over days 1914–1941. The final holdout contained 21 steady and 79 intermittent series. The six-origin [score table](results/m5-weekly-baseline.csv) was generated with the default arguments on the [M5 evaluation sales file distributed by Nixtla](https://github.com/Nixtla/m5-forecasts/tree/main/datasets).

## Compare trained and pretrained models

Use Python 3.12 and install the optional dependencies. The first foundation-model run downloads public weights from Hugging Face. N-HiTS and the Temporal Fusion Transformer train across item–store pairs at each origin. Chronos-Bolt Tiny and TimesFM 3.0 use pretrained weights for zero-shot point forecasts. Each method sees only the sales history available at that origin.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-models.txt
python benchmark.py --demo --folds 1 --steps 2 --models seasonal_naive nhits tft chronos timesfm
python benchmark.py --sales data/sales_train_evaluation.csv --models seasonal_naive nhits tft chronos timesfm --output m5-scores.csv
```

The two-step demo checks the wiring. Use the validation origins to set the training budget before evaluating the holdout. Public benchmark data can overlap with foundation-model pretraining data.

## Benchmark on UCI Online Retail II

This dataset contains transactions from a UK online retailer. Download the source archive directly and run the same 28-day expanding-window evaluation used for M5. [Daqing Chen, Online Retail II, UCI Machine Learning Repository](https://doi.org/10.24432/C5CG6D) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

```sh
mkdir -p data
curl --fail --location --retry 2 \
  'https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip' \
  --output data/online-retail-ii.zip
python -m pip install -r requirements-models.txt -r requirements-data.txt
python benchmark.py --online-retail data/online-retail-ii.zip --limit 24 --folds 6 --steps 40 \
  --models seasonal_naive croston_sba nhits tft chronos timesfm chronos2 chronos2_joint \
  --output uci-scores.csv
```

The loader aggregates positive-price, positive-quantity purchases for merchandise SKU codes across countries. It excludes cancellations and drops the first and last observed dates, which may be incomplete. It fills calendar days without sales with zero. It ranks SKUs by unit sales through the first training cutoff and requires at least 90 days since the first retained sale, then uses that same cohort at every origin. The target measures recorded gross sales. Stockouts and unobserved demand cannot be inferred from the transaction file. For a baseline-only run, install just `requirements-data.txt` and pass `--models seasonal_naive croston_sba`.

### Does sharing information across SKUs help?

Chronos-2 can forecast SKUs independently or share information across them at inference time. The comparison uses the same checkpoint, inputs, quantile (median), and forecast origins for both modes. Joint inference shares information within batches of up to 32 SKUs in cohort rank order. The existing TimesFM adapter forecasts each SKU as an individual univariate task. Croston-SBA adds a baseline that smooths nonzero sale sizes and the intervals between them. [Chronos-2 research](https://arxiv.org/abs/2610.41956) · [TimesFM-3 research](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/) · [Croston-SBA paper](https://doi.org/10.1016/j.ijforecast.2004.10.001)

Public dataset overlap with model pretraining is unverified. The 24-SKU cohort focuses on established high-volume products at one retailer.

### Reference results

The command above ran on 24 SKUs (18 steady and 6 intermittent). The table reports the arithmetic mean of the five validation-window scores and the final 28-day holdout. Lower is better for both metrics. See the [scores by origin and sales pattern](results/uci-online-retail-ii.csv).

| Model | Mean validation MASE | Mean validation WAPE | Holdout MASE | Holdout WAPE |
|---|---:|---:|---:|---:|
| `seasonal_naive` | 0.838 | 125.41% | 0.908 | 119.29% |
| `croston_sba` | 0.752 | 114.16% | 0.701 | 91.00% |
| `nhits` | 1.101 | 167.94% | 1.542 | 193.07% |
| `tft` | 0.614 | 91.33% | 0.635 | 83.51% |
| `chronos` | 0.573 | 85.70% | 0.592 | 78.55% |
| `timesfm` | 0.553 | 82.26% | 0.544 | 71.66% |
| `chronos2` | 0.551 | 81.69% | 0.527 | 68.03% |
| `chronos2_joint` | 0.555 | 82.29% | 0.530 | 68.66% |

Independent Chronos-2 had the lowest validation and holdout error on both metrics. Joint inference increased holdout WAPE from 68.03% to 68.66%, so this run favors independent inference for the selected cohort. N-HiTS and TFT used a fixed 40-step training budget per origin. Further tuning could change their scores.

Source archive SHA-256 is `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`.

## Evaluate daily prediction intervals

Run the uncertainty benchmark on the same UCI archive, SKU cohort, and 28-day origins as the point benchmark.

```sh
python uncertainty.py --online-retail data/online-retail-ii.zip \
  --output interval-scores.csv
```

The weekday baseline estimates each SKU's historical 10th, 50th, and 90th percentiles separately by weekday using the training window. Both Chronos-2 modes forecast those same quantiles. When Chronos-2 quantiles cross, the benchmark sorts the three forecasts for that SKU and day. This correction uses only the forecasts. [Quantile rearrangement](https://doi.org/10.3982/ECTA7880)

- **Coverage** is the share of daily observations inside the inclusive 10th–90th percentile interval. The nominal coverage is 80%. Lower and upper miss rates show which direction accounts for misses.
- **Mean width** measures how wide the intervals are in units sold. Read it alongside coverage because wider intervals can cover more observations.
- **Weighted quantile loss (WQL)** is twice the mean across the three quantiles of summed pinball loss divided by total observed units. Lower is better. The field is empty where observed sales sum to zero. [Chronos-2 evaluation](https://arxiv.org/abs/2610.41956)

These intervals describe daily sales within the 28-day horizon. Estimating uncertainty for the 28-day total would require accounting for dependence across days.

### Interval results on 24 SKUs

The validation columns are averages across five origins. The final holdout covers 672 SKU-days. See the [full interval score table](results/uci-online-retail-ii-intervals.csv) for every origin and sales pattern.

| Method | Mean validation coverage | Mean validation WQL | Holdout coverage | Holdout width (units) | Holdout WQL |
|---|---:|---:|---:|---:|---:|
| `weekday_empirical` | 89.0% | 0.644 | 88.7% | 156.3 | 0.559 |
| `chronos2` | 69.1% | 0.632 | 77.2% | 180.2 | 0.498 |
| `chronos2_joint` | 67.2% | 0.638 | 74.9% | 200.3 | 0.512 |

Independent Chronos-2 had the lowest quantile loss in validation and on the holdout. On the holdout its nominal 80% interval covered 77.2% of SKU-days overall and 70.8% for intermittent SKUs. More sales fell below its lower bound (14.4%) than above its upper bound (8.3%). The weekday baseline covered 88.7% overall with a lower average width, while scoring higher quantile loss. These results apply to the same established, high-volume SKU cohort used in the point benchmark.

### Recalibrate with prior forecast errors

```sh
python uncertainty.py --online-retail data/online-retail-ii.zip --calibrate \
  --output calibration-scores.csv
```

At each origin after the first, use the completed windows to adjust the independent Chronos-2 interval. For each SKU, take the order statistic at rank `ceil(0.9 * (n + 1))` from its signed lower errors (forecast lower bound minus actual) and its signed upper errors (actual minus forecast upper bound). Subtract the first offset from the forecast lower bound and add the second to the upper bound. Keep the median fixed and constrain the bounds to contain it. The first origin provides the initial 28 residuals per SKU. The holdout adjustment uses the five completed validation windows. Serial dependence and shifts in sales mean that the 80% target is assessed empirically. [Conformalized quantile regression](https://arxiv.org/abs/1905.03222) · [Conformal prediction beyond exchangeability](https://arxiv.org/abs/2202.13415)

Across the four paired validation origins, mean coverage increased from 68.5% to 80.9%. The holdout trade-off differed by sales pattern.

| Sales pattern | Coverage before → after | Mean width before → after | WQL before → after |
|---|---:|---:|---:|
| All 24 SKUs | 77.2% → 83.5% | 180.2 → 171.9 | 0.498 → 0.500 |
| 18 steady SKUs | 79.4% → 85.9% | 195.6 → 191.0 | 0.461 → 0.460 |
| 6 intermittent SKUs | 70.8% → 76.2% | 134.1 → 114.6 | 0.711 → 0.725 |

For intermittent SKUs, lower misses fell from 15.5% to 4.2% while upper misses rose from 13.7% to 19.6%. The [full calibration score table](results/uci-online-retail-ii-calibration.csv) includes both miss rates at every origin.

## Evaluate sales over replenishment lead times

Use `--lead-time-totals` to score 7-, 14-, and 28-day totals from the same daily forecasts. This targets the units a planner needs across a lead time. See the [review of aggregation in supply chain forecasting](https://orca.cardiff.ac.uk/id/eprint/145278/).

```sh
python benchmark.py --online-retail data/online-retail-ii.zip --limit 24 --folds 6 --steps 40 \
  --models seasonal_naive croston_sba nhits tft chronos timesfm chronos2 chronos2_joint \
  --lead-time-totals --output lead-time-scores.csv
```

For each SKU, sum the forecast and actual units over the first 7, 14, or 28 days. WAPE divides the sum of absolute SKU total errors by the total actual units. This allows daily errors to offset within a SKU and charges errors separately across SKUs. Signed bias divides the net forecast error by total actual units. Negative bias means the model underpredicted total sales. The CSV includes unit errors and denominators so validation scores can be pooled across windows.

The summed forecasts estimate point totals for observed sales. A replenishment policy would also need lead-time uncertainty, inventory position, and service targets.

### Lead-time results on 24 SKUs

Select a model for each lead time using pooled WAPE over the five validation origins. Then score the selected model on the last origin. The [full results](results/uci-online-retail-ii-lead-times.csv) report all eight methods by origin, lead time, and sales pattern.

| Lead time | Model selected on validation | Validation WAPE | Holdout WAPE | Holdout bias | Seasonal naïve holdout WAPE |
|---|---|---:|---:|---:|---:|
| 7 days | `chronos2` | 55.32% | 52.97% | -52.92% | 56.09% |
| 14 days | `croston_sba` | 54.59% | 36.36% | +1.71% | 54.16% |
| 28 days | `croston_sba` | 47.04% | 40.02% | +9.20% | 52.57% |

Croston-SBA also had the lowest 7-day holdout WAPE at 35.36%, although validation selected Chronos-2 for that horizon. At 28 days, the validation-selected Croston-SBA scored 40.02% WAPE with +9.20% bias. Independent Chronos-2, the daily-error winner, scored 44.89% WAPE with −44.64% bias on the 28-day totals. These results cover one retailer and one holdout origin.
