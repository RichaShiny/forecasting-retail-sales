import unittest

from uncertainty import interval_scores


class IntervalScoreTests(unittest.TestCase):
    def test_calibration_and_quantile_loss(self):
        actual = {"sku": [2, 5, 9]}
        forecast = {"sku": [(3, 5, 7)] * 3}
        result = interval_scores(actual, forecast, ["sku"])
        self.assertAlmostEqual(result["coverage_pct"], 100 / 3)
        self.assertAlmostEqual(result["below_pct"], 100 / 3)
        self.assertAlmostEqual(result["above_pct"], 100 / 3)
        self.assertEqual(result["mean_width"], 4)
        self.assertAlmostEqual(result["wql"], 2 * 7.7 / (3 * 16))

    def test_zero_sales_and_inclusive_bounds(self):
        result = interval_scores({"sku": [0]}, {"sku": [(0, 0, 0)]}, ["sku"])
        self.assertIsNone(result["wql"])
        self.assertEqual(result["coverage_pct"], 100)

    def test_crossed_quantiles(self):
        with self.assertRaisesRegex(ValueError, "Invalid quantiles"):
            interval_scores({"sku": [3]}, {"sku": [(1, 4, 3)]}, ["sku"])

    def test_chronos_rearranges_crossing(self):
        from unittest.mock import patch
        from uncertainty import ordered_chronos_quantiles

        with patch("uncertainty.chronos2_quantiles", return_value={"sku": [[3, 1, 2]]}):
            forecasts = ordered_chronos_quantiles({"sku": [1, 2, 3]}, joint=False)
        self.assertEqual(forecasts, {"sku": [[1, 2, 3]]})

    def test_calibration_uses_only_finished_windows(self):
        from benchmark import HORIZON
        from uncertainty import evaluate

        panel = {"sku": [1] * 8 + [10] * HORIZON + [20] * HORIZON}
        models = {"chronos2": lambda history: {"sku": [(0, 1, 2)] * HORIZON}}
        rows = list(evaluate(panel, 2, models, calibrate=True))
        adjusted = [row for row in rows
                    if row["model"] == "chronos2_calibrated" and row["group"] == "all"]
        self.assertEqual(len(adjusted), 1)
        self.assertEqual(adjusted[0]["split"], "holdout")
        self.assertEqual(adjusted[0]["above_pct"], 100)
        self.assertEqual(adjusted[0]["mean_width"], 9)
