import unittest

from benchmark import backtest, demo, scores, seasonal_naive


class BenchmarkTests(unittest.TestCase):
    def test_metrics(self):
        history = {"a": list(range(8)), "b": [0] * 8}
        actual = {"a": [4, 0], "b": [1, 0]}
        pred = {"a": [2, 0], "b": [0, 0]}
        result = scores(history, actual, pred)
        self.assertAlmostEqual(result["mase"], 1 / 7)
        self.assertEqual(result["wape_pct"], 60)
        self.assertEqual(result["mase_series"], 1)

    def test_zero_scales(self):
        result = scores({"a": [0] * 8}, {"a": [0]}, {"a": [0]})
        self.assertIsNone(result["mase"])
        self.assertIsNone(result["wape_pct"])

    def test_origins(self):
        seen = []
        def observe(history):
            seen.append(len(history["steady"]))
            return seasonal_naive(history)
        rows = list(backtest(demo(), 2, {"baseline": observe}))
        self.assertEqual(seen, [309, 337])
        self.assertEqual([r["split"] for r in rows if r["group"] == "all"],
                         ["validation", "holdout"])

    def test_weekly_repeat(self):
        self.assertEqual(seasonal_naive({"a": list(range(9))})["a"], list(range(2, 9)) * 4)

    def test_lead_time_units_net_daily_errors_within_sku_only(self):
        from benchmark import lead_time_scores

        actual = {"a": [4, 0, 9], "b": [8, 2, 0]}
        predicted = {"a": [2, 5, 99], "b": [3, 4, 99]}
        result = lead_time_scores(actual, predicted, 2)
        self.assertEqual(result["actual_units"], 14)
        self.assertEqual(result["absolute_error_units"], 6)
        self.assertEqual(result["signed_error_units"], 0)
        self.assertAlmostEqual(result["wape_pct"], 100 * 6 / 14)

    def test_lead_time_scores_zero_sales(self):
        from benchmark import lead_time_scores

        result = lead_time_scores({"a": [0]}, {"a": [3]}, 1)
        self.assertEqual(result["signed_error_units"], 3)
        self.assertIsNone(result["wape_pct"])
        self.assertIsNone(result["bias_pct"])

    def test_lead_time_backtest_reuses_each_forecast(self):
        calls = []

        def predict(history):
            calls.append(len(history["steady"]))
            return seasonal_naive(history)

        rows = list(backtest(demo(), 2, {"baseline": predict}, lead_time_totals=True))
        self.assertEqual(calls, [309, 337])
        self.assertEqual(len(rows), 18)
        self.assertEqual({row["lead_days"] for row in rows}, {7, 14, 28})
