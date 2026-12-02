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
