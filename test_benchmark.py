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
