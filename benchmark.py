"""Run a 28-day point forecast benchmark on an aligned panel of daily sales."""
import argparse
import csv
import math
import random
import statistics
from pathlib import Path

HORIZON = 28


def demo():
    rng = random.Random(42)
    return {
        "steady": [10 + i % 7 + rng.randrange(4) for i in range(365)],
        "intermittent": [rng.randrange(1, 9) if rng.random() < .2 else 0 for _ in range(365)],
    }


def read_sales(path, limit):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        days = [f"d_{i + 1}" for i in range(sum(f.startswith("d_") for f in fields))]
        if not days or not set(days).issubset(fields):
            raise ValueError("Expected an M5 sales CSV with consecutive d_1 ... d_N columns")
        if "id" not in fields and not {"item_id", "store_id"}.issubset(fields):
            raise ValueError("Expected id or both item_id and store_id")
        panel = {}
        # Reservoir sampling selects rows without using future unit sales.
        sample = []
        rng = random.Random(42)
        for index, row in enumerate(reader):
            slot = index if index < limit else rng.randrange(index + 1)
            if slot >= limit:
                continue
            key = row["id"] if "id" in fields else f"{row['item_id']}_{row['store_id']}"
            entry = (key, [int(row[d]) for d in days])
            if slot == index:
                sample.append(entry)
            else:
                sample[slot] = entry
        for key, values in sample:
            if not key or key in panel or min(values) < 0:
                raise ValueError("Expected unique nonempty IDs and nonnegative unit sales")
            panel[key] = values
        if not panel:
            raise ValueError("The CSV contains no sales rows")
        return panel


def seasonal_naive(history):
    return {key: values[-7:] * 4 for key, values in history.items()}


def scores(history, actual, predicted):
    if predicted.keys() != actual.keys():
        raise ValueError("Forecast series do not match evaluation series")
    scaled = []
    total_error = total_sales = 0
    for key, observed in actual.items():
        forecast = predicted[key]
        if len(forecast) != len(observed) or not all(map(math.isfinite, forecast)):
            raise ValueError(f"Invalid forecast for {key}")
        error = sum(abs(a - b) for a, b in zip(observed, forecast))
        values = history[key]
        scale = statistics.mean(abs(a - b) for a, b in zip(values[7:], values))
        if scale:
            scaled.append(error / len(observed) / scale)
        total_error += error
        total_sales += sum(observed)
    return dict(mase=statistics.mean(scaled) if scaled else None,
                mase_series=len(scaled), series=len(actual),
                wape_pct=100 * total_error / total_sales if total_sales else None)


def lead_time_scores(actual, predicted, days):
    """Score per-SKU totals through the specified lead time."""
    actual_units = sum(sum(values[:days]) for values in actual.values())
    errors = [sum(predicted[key][:days]) - sum(values[:days])
              for key, values in actual.items()]
    absolute_error = sum(map(abs, errors))
    signed_error = sum(errors)
    return dict(series=len(actual), actual_units=actual_units,
                absolute_error_units=absolute_error, signed_error_units=signed_error,
                wape_pct=100 * absolute_error / actual_units if actual_units else None,
                bias_pct=100 * signed_error / actual_units if actual_units else None)


def rolling_windows(panel, folds):
    length = len(next(iter(panel.values())))
    first = length - folds * HORIZON
    if first < 8 or any(len(values) != length for values in panel.values()):
        raise ValueError("Need aligned series and at least 8 days before the first origin")
    intermittent = {key for key, values in panel.items()
                    if values[:first].count(0) / first >= .5}
    groups = {"all": list(panel), "steady": [key for key in panel if key not in intermittent],
              "intermittent": [key for key in panel if key in intermittent]}
    groups = {group: keys for group, keys in groups.items() if keys}
    for origin in range(first, length, HORIZON):
        history = {key: values[:origin] for key, values in panel.items()}
        actual = {key: values[origin:origin + HORIZON] for key, values in panel.items()}
        split = "holdout" if origin + HORIZON == length else "validation"
        yield origin, split, history, actual, groups


def backtest(panel, folds, models, *, lead_time_totals=False):
    for origin, split, history, actual, groups in rolling_windows(panel, folds):
        for name, predict in models.items():
            predicted = predict(history)
            if predicted.keys() != actual.keys():
                raise ValueError("Forecast series do not match evaluation series")
            if lead_time_totals:
                for key, forecast in predicted.items():
                    if len(forecast) != HORIZON or not all(map(math.isfinite, forecast)):
                        raise ValueError(f"Invalid forecast for {key}")
            for group, selected in groups.items():
                subset = {key: actual[key] for key in selected}
                forecasts = {key: predicted[key] for key in selected}
                metadata = dict(origin_day=origin, split=split, model=name, group=group)
                if lead_time_totals:
                    for days in (7, 14, HORIZON):
                        yield dict(**metadata, lead_days=days,
                                   **lead_time_scores(subset, forecasts, days))
                else:
                    yield dict(**metadata, **scores(history, subset, forecasts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sales", type=Path)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--online-retail", type=Path, help="UCI Online Retail II ZIP archive")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("scores.csv"))
    parser.add_argument("--models", nargs="+", default=["seasonal_naive"],
                        choices=["seasonal_naive", "croston_sba", "nhits", "tft", "chronos",
                                 "timesfm", "chronos2", "chronos2_joint"])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lead-time-totals", action="store_true",
                        help="Score cumulative 7-, 14-, and 28-day SKU totals")
    args = parser.parse_args()
    if min(args.limit, args.folds, args.steps) < 1:
        parser.error("limit, folds and steps must be positive")
    if args.online_retail:
        from online_retail import read_online_retail

        panel = read_online_retail(args.online_retail, args.limit, args.folds * HORIZON)
    elif args.demo:
        panel = demo()
    else:
        panel = read_sales(args.sales, args.limit)
    from models import build_models
    models = build_models(args.models, seasonal_naive, HORIZON, args.steps)
    rows = list(backtest(panel, args.folds, models, lead_time_totals=args.lead_time_totals))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} score rows to {args.output}")


if __name__ == "__main__":
    main()
