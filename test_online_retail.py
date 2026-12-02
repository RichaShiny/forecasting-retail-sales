import importlib.util
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from models import croston_sba
from online_retail import read_online_retail


class RetailTests(unittest.TestCase):
    def test_croston_sba(self):
        prediction = croston_sba({"regular": [0, 4, 0, 4], "empty": [0, 0]}, horizon=2)
        self.assertEqual(prediction["regular"], [1.9, 1.9])
        self.assertEqual(prediction["empty"], [0.0, 0.0])

    @unittest.skipUnless(importlib.util.find_spec("openpyxl") and importlib.util.find_spec("pandas"),
                         "optional Online Retail II dependencies")
    def test_sku_selection_uses_pre_origin_sales(self):
        import pandas as pd

        columns = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]
        start = pd.Timestamp("2011-01-01")
        rows = [
            ("100001", "12345", 1, start, 2),
            ("100002", "12345", 10, start + pd.Timedelta(days=1), 2),
            ("100003", "54321", 5, start + pd.Timedelta(days=1), 2),
            ("C10004", "12345", 8, start + pd.Timedelta(days=2), 2),
            ("100005", "54321", 1000, start + pd.Timedelta(days=115), 2),
            ("100006", "12345", 3, start + pd.Timedelta(days=120), 2),
            ("100007", "12345", 50, start + pd.Timedelta(days=121), 2),
        ]
        with tempfile.TemporaryDirectory() as directory:
            workbook = Path(directory) / "online_retail_II.xlsx"
            archive = Path(directory) / "retail.zip"
            pd.DataFrame(rows, columns=columns).to_excel(workbook, index=False)
            with ZipFile(archive, "w") as output:
                output.write(workbook, workbook.name)
            panel = read_online_retail(archive, limit=1, holdout_days=28)

        self.assertEqual(list(panel), ["12345"])
        self.assertEqual(len(panel["12345"]), 120)
        self.assertEqual(sum(panel["12345"]), 13)
