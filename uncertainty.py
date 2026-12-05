"""Evaluate daily 80% prediction intervals on UCI Online Retail II."""
import argparse
import csv
import math
from collections import defaultdict
from functools import partial
from pathlib import Path

from benchmark import HORIZON, rolling_windows
from models import chronos2_quantiles
from online_retail import read_online_retail

LEVELS = (0.1, 0.5, 0.9)


def weekday_quantiles(history):
    """Compute empirical quantiles for each weekday from the training window."""
    import numpy as np

    forecasts = {}
    for key, values in history.items():
        weekly = [np.quantile(values[weekday::7], LEVELS).tolist() for weekday in range(7)]
        forecasts[key] = [weekly[(len(values) + step) % 7] for step in range(HORIZON)]
    return forecasts


def ordered_chronos_quantiles(history, *, joint):
    forecasts = chronos2_quantiles(history, horizon=HORIZON, joint=joint, levels=LEVELS)
    # Rearrange crossed quantiles using only the predictions for that SKU-day.
    return {key: [sorted(day) for day in values] for key, values in forecasts.items()}


def interval_scores(actual, forecast, keys):
    below = above = count = 0
    width = loss = total_units = 0.0
    for key in keys:
        for observed, bounds in zip(actual[key], forecast[key], strict=True):
            lo, median, hi = bounds
            if not all(map(math.isfinite, bounds)) or not lo <= median <= hi:
                raise ValueError(f"Invalid quantiles for {key}")
            below += observed < lo
            above += observed > hi
            width += hi - lo
            count += 1
            total_units += observed
            for level, predicted in zip(LEVELS, bounds):
                error = observed - predicted
                loss += max(level * error, (level - 1) * error)
    return dict(observations=count, coverage_pct=100 * (count - below - above) / count,
                below_pct=100 * below / count, above_pct=100 * above / count,
                mean_width=width / count,
                wql=2 * loss / (len(LEVELS) * total_units) if total_units else None)


def tail_offset(errors):
    """Return the finite-sample order statistic for a 10% miss rate."""
    rank = math.ceil((len(errors) + 1) * (1 - LEVELS[0]))
    return sorted(errors)[rank - 1]


def recalibrate(forecasts, errors):
    revised = {}
    for key, values in forecasts.items():
        lower_errors, upper_errors = errors[key]
        lower_offset = tail_offset(lower_errors)
        upper_offset = tail_offset(upper_errors)
        revised[key] = [(min(lower - lower_offset, median), median,
                         max(upper + upper_offset, median))
                        for lower, median, upper in values]
    return revised


def evaluate(panel, folds, models, *, calibrate=False):
    errors = defaultdict(lambda: ([], []))
    for origin, split, history, actual, groups in rolling_windows(panel, folds):
        for name, predict in models.items():
            forecasts = predict(history)
            if forecasts.keys() != actual.keys():
                raise ValueError("Forecast series do not match evaluation series")
            for group, keys in groups.items():
                yield dict(origin_day=origin, split=split, model=name, group=group,
                           **interval_scores(actual, forecasts, keys))

            if not calibrate or name != "chronos2":
                continue
            if errors:
                revised = recalibrate(forecasts, errors)
                for group, keys in groups.items():
                    yield dict(origin_day=origin, split=split, model="chronos2_calibrated",
                               group=group, **interval_scores(actual, revised, keys))

            # Store this origin's errors only after scoring its adjusted intervals.
            for key, sales in actual.items():
                lower_errors, upper_errors = errors[key]
                for observed, (lower, _, upper) in zip(sales, forecasts[key], strict=True):
                    lower_errors.append(lower - observed)
                    upper_errors.append(observed - upper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online-retail", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("interval-scores.csv"))
    parser.add_argument("--calibrate", action="store_true",
                        help="Recalibrate Chronos-2 with errors from prior forecast windows")
    args = parser.parse_args()
    if min(args.limit, args.folds) < 1:
        parser.error("limit and folds must be positive")
    if args.calibrate and args.folds < 2:
        parser.error("calibration requires at least two folds")
    panel = read_online_retail(args.online_retail, args.limit, args.folds * HORIZON)
    models = {"weekday_empirical": weekday_quantiles,
              "chronos2": partial(ordered_chronos_quantiles, joint=False),
              "chronos2_joint": partial(ordered_chronos_quantiles, joint=True)}
    rows = list(evaluate(panel, args.folds, models, calibrate=args.calibrate))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} interval score rows to {args.output}")


if __name__ == "__main__":
    main()
