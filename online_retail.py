"""Build daily SKU sales histories from the UCI Online Retail II archive."""
from zipfile import ZipFile


def read_online_retail(path, limit, holdout_days):
    import pandas as pd

    columns = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]
    dtype = {"Invoice": "string", "StockCode": "string"}
    with ZipFile(path) as archive, archive.open("online_retail_II.xlsx") as workbook:
        years = pd.read_excel(workbook, sheet_name=None, usecols=columns, dtype=dtype)
    transactions = pd.concat(years.values(), ignore_index=True)
    dates = pd.to_datetime(transactions["InvoiceDate"], errors="coerce").dt.normalize()
    codes = transactions["StockCode"].str.strip().str.upper()

    # Drop the first and last observed dates because either may be incomplete.
    start = dates.min() + pd.Timedelta(days=1)
    end = dates.max() - pd.Timedelta(days=1)
    days = pd.date_range(start, end, freq="D")
    history_days = len(days) - holdout_days
    if history_days < 90:
        raise ValueError("Online Retail II needs 90 days before the first evaluation origin")
    first_origin = days[history_days - 1]

    eligible_lines = (
        transactions["Invoice"].str.fullmatch(r"\d{6}", na=False)
        & codes.str.fullmatch(r"\d{5}[A-Z]*", na=False)
        & transactions["Quantity"].gt(0)
        & transactions["Price"].gt(0)
        & dates.between(start, end)
    )
    sales = pd.DataFrame({"sku": codes, "day": dates, "units": transactions["Quantity"]})
    daily = sales.loc[eligible_lines].groupby(["sku", "day"])["units"].sum().reset_index()

    # Fix the cohort before evaluating any of the forecast windows.
    history = daily[daily["day"] <= first_origin]
    stats = history.groupby("sku", as_index=False).agg(first_sale=("day", "min"),
                                                       units=("units", "sum"))
    ranked = stats[stats["first_sale"] <= first_origin - pd.Timedelta(days=89)]
    skus = ranked.sort_values(["units", "sku"], ascending=[False, True]).head(limit)["sku"]
    if skus.empty:
        raise ValueError("No SKUs qualify before the first evaluation origin")
    panel = (daily[daily["sku"].isin(skus)].pivot(index="day", columns="sku", values="units")
             .reindex(index=days, columns=skus).fillna(0))
    return {sku: panel[sku].astype("int64").tolist() for sku in skus}
