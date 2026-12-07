"""Re-fetch the two open market datasets into _src/raw/macro/.

Raw files are kept exactly as downloaded: nothing is filled, rounded or
reordered here. Any later decision about a value belongs in a repairs file and
appears on the About the data page.

    python _src/fetch_market.py
"""
import pathlib
import urllib.request

SRC = pathlib.Path(__file__).resolve().parent
RAW = SRC / "raw" / "macro"
RAW.mkdir(parents=True, exist_ok=True)

BASE = "https://raw.githubusercontent.com/datasets/{repo}/main/{path}"
FILES = [
    ("us-market-returns", "data/us-market-returns-annual.csv", "us-market-returns-us-market-returns-annual.csv"),
    ("us-market-returns", "data/us-market-returns-monthly.csv", "us-market-returns-us-market-returns-monthly.csv"),
    ("us-market-returns", "datapackage.json", "us-market-returns-datapackage.json"),
    ("gold-prices", "data/annual.csv", "gold-prices-annual.csv"),
    ("gold-prices", "data/monthly.csv", "gold-prices-monthly.csv"),
    ("gold-prices", "data/monthly-processed.csv", "gold-prices-monthly-processed.csv"),
    ("gold-prices", "datapackage.json", "gold-prices-datapackage.json"),
]

for repo, path, out in FILES:
    url = BASE.format(repo=repo, path=path)
    with urllib.request.urlopen(url, timeout=60) as r:
        body = r.read()
    (RAW / out).write_bytes(body)
    print(f"{out}: {len(body)} bytes from {url}")
