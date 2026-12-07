"""Re-fetch the three comparison datasets into _src/raw/compare/.

Raw files are kept exactly as downloaded. The energy-and-commodities repository
is an umbrella holding three sub-datasets, each with its own datapackage.json
and licence; the resources chosen from each are listed here.

    python _src/fetch_compare.py
"""
import pathlib
import urllib.request

SRC = pathlib.Path(__file__).resolve().parent
RAW = SRC / "raw" / "compare"
RAW.mkdir(parents=True, exist_ok=True)

FILES = [
    ("https://raw.githubusercontent.com/datasets/employment-us/main/datapackage.json", "employment-us-datapackage.json"),
    ("https://raw.githubusercontent.com/datasets/employment-us/main/data/aat1.csv", "employment-us-aat1.csv"),
    ("https://raw.githubusercontent.com/datasets/extreme-poverty/main/datapackage.json", "extreme-poverty-datapackage.json"),
    ("https://raw.githubusercontent.com/datasets/extreme-poverty/main/data/aggregates.csv", "extreme-poverty-aggregates.csv"),
    ("https://raw.githubusercontent.com/datasets/extreme-poverty/main/data/country-surveys.csv", "extreme-poverty-country-surveys.csv"),
]
for sub in ("bp-statistical-review-world-energy", "precious-metals-prices", "us-primary-energy-consumption-historical"):
    FILES.append((f"https://raw.githubusercontent.com/datasets/energy-and-commodities/main/{sub}/datapackage.json",
                  f"energy-{sub}-datapackage.json"))
for f in ("coal-consumption.csv", "gas-consumption.csv", "oil-consumption.csv", "co2-emissions.csv",
          "coal-prices.csv", "gas-prices.csv", "oil-spot-prices.csv"):
    FILES.append((f"https://raw.githubusercontent.com/datasets/energy-and-commodities/main/bp-statistical-review-world-energy/data/{f}",
                  f"energy-bp-{f}"))
for f in ("silver.csv", "platinum.csv", "palladium.csv"):
    FILES.append((f"https://raw.githubusercontent.com/datasets/energy-and-commodities/main/precious-metals-prices/data/{f}",
                  f"energy-metals-{f}"))
for f in ("primary-energy-consumption.csv", "primary-energy-by-source.csv"):
    FILES.append((f"https://raw.githubusercontent.com/datasets/energy-and-commodities/main/us-primary-energy-consumption-historical/data/{f}",
                  f"energy-us-{f}"))

for url, out in FILES:
    with urllib.request.urlopen(url, timeout=120) as r:
        body = r.read()
    (RAW / out).write_bytes(body)
    print(f"{out}: {len(body)} bytes")
