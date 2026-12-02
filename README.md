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

Each CSV row identifies the final observed M5 day, split, model, and group. The intermittent group has at least 50% zero-sales days before the first origin. The steady group contains the remaining series. This operational grouping includes pre-launch zeros when present in M5.

- **MASE** averages per-series mean absolute errors scaled by the mean absolute seven-day difference in each series’ training history. `mase_series` counts series with a positive scale.
- **WAPE (%)** divides the sum of absolute errors by total observed units in the group and multiplies by 100. Higher-volume items have greater influence.

Undefined scores have empty CSV fields. Synthetic demo scores demonstrate the workflow. Use the M5 run for empirical claims about retail sales.

### Reference run

On 100 sampled item–store pairs, the weekly baseline scored **1.938 MASE** and **87.90% WAPE** over days 1914–1941. The final holdout contained 21 steady and 79 intermittent series. The six-origin [score table](results/m5-weekly-baseline.csv) was generated with the default arguments on the [M5 evaluation sales file distributed by Nixtla](https://github.com/Nixtla/m5-forecasts/tree/main/datasets).
