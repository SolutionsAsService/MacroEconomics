"""Clean the two market datasets from the raw CSVs into _src/data/.

Every figure is computed here from the downloaded files. No values are
estimated, filled or dropped except blank rows. Run after fetch_market.py:

    python _src/clean_market.py
"""
import csv
import json
import pathlib

SRC = pathlib.Path(__file__).resolve().parent
RAW = SRC / "raw" / "macro"
DATA = SRC / "data"

def rows(name):
    with (RAW / name).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if any(v.strip() for v in r.values())]

def num(s):
    return float(s)

# ---- US market returns (Kenneth R. French Data Library, Fama/French 3 Factors)
annual = rows("us-market-returns-us-market-returns-annual.csv")
monthly = rows("us-market-returns-us-market-returns-monthly.csv")
a = [{"year": int(r["year"]), "market_return": num(r["market_return"]),
      "market_excess_return": num(r["market_excess_return"]), "risk_free_rate": num(r["risk_free_rate"]),
      "smb": num(r["smb"]), "hml": num(r["hml"])} for r in annual]
rets = [r["market_return"] for r in a]
best = max(a, key=lambda r: r["market_return"])
worst = min(a, key=lambda r: r["market_return"])
growth = 1.0
for v in rets:
    growth *= 1 + v / 100
decades = {}
for r in a:
    d = (r["year"] // 10) * 10
    decades.setdefault(d, []).append(r["market_return"])

market = {
    "source": "Kenneth R. French Data Library, Fama/French 3 Factors (monthly), compiled by datasets/us-market-returns",
    "licence": "No licence stated in datapackage.json; copyright Eugene F. Fama and Kenneth R. French; published openly by the Kenneth R. French Data Library, which asks to be cited",
    "source_url": "https://github.com/datasets/us-market-returns",
    "licence_url": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
    "annual": a,
    "annual_count": len(a),
    "first_year": a[0]["year"],
    "last_year": a[-1]["year"],
    "monthly_count": len(monthly),
    "first_month": monthly[0]["month"],
    "last_month": monthly[-1]["month"],
    "mean_return": sum(rets) / len(rets),
    "median_return": sorted(rets)[len(rets) // 2],
    "best": best,
    "worst": worst,
    "positive_years": sum(1 for v in rets if v > 0),
    "negative_years": sum(1 for v in rets if v < 0),
    "growth_of_1": growth,
    "decades": [{"decade": d, "mean": sum(v) / len(v), "years": len(v)} for d, v in sorted(decades.items())],
}

# ---- Gold prices (World Bank Pink Sheet / National Mining Association)
gold_annual = rows("gold-prices-annual.csv")
gold_monthly = rows("gold-prices-monthly.csv")
g = [{"year": int(r["Date"]), "price": num(r["Price"])} for r in gold_annual]
prices = [r["price"] for r in g]
changes = [(g[i]["year"], (g[i]["price"] / g[i - 1]["price"] - 1) * 100) for i in range(1, len(g))]
peak = max(g, key=lambda r: r["price"])

gold = {
    "source": "World Bank Commodity Markets (Pink Sheet) and the Timothy Green Historical Gold Price Table (National Mining Association), compiled by datasets/gold-prices",
    "licence": "Open Data Commons Public Domain Dedication and License (ODC-PDDL-1.0)",
    "source_url": "https://github.com/datasets/gold-prices",
    "licence_url": "https://opendatacommons.org/licenses/pddl/1-0/",
    "annual": g,
    "annual_count": len(g),
    "first_year": g[0]["year"],
    "last_year": g[-1]["year"],
    "monthly_count": len(gold_monthly),
    "first_month": gold_monthly[0]["Date"],
    "last_month": gold_monthly[-1]["Date"],
    "first_price": g[0]["price"],
    "last_price": g[-1]["price"],
    "peak": peak,
    "multiple": g[-1]["price"] / g[0]["price"],
    "biggest_rise": max(changes, key=lambda c: c[1]),
    "biggest_fall": min(changes, key=lambda c: c[1]),
}

(DATA / "market_returns.json").write_text(json.dumps(market, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
(DATA / "gold_prices.json").write_text(json.dumps(gold, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"market_returns.json: {len(a)} annual rows, {len(monthly)} monthly rows")
print(f"gold_prices.json: {len(g)} annual rows, {len(gold_monthly)} monthly rows")
