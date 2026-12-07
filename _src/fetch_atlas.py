"""Re-fetch the five atlas datasets into _src/raw/atlas/.

Raw files are kept exactly as downloaded; no value is filled, rounded or
reordered here. The choice of which resources to fetch is a fetch decision and
is listed here, not hidden in a repairs file.

    python _src/fetch_atlas.py
"""
import pathlib
import urllib.request

SRC = pathlib.Path(__file__).resolve().parent
RAW = SRC / "raw" / "atlas"
RAW.mkdir(parents=True, exist_ok=True)

BASE = "https://raw.githubusercontent.com/datasets/{repo}/main/{path}"
REPOS = {
    "us-gambling-revenue": ["annual-totals.csv", "annual-by-state.csv", "monthly-totals.csv", "coverage.csv"],
    "hours-worked-by-country": ["hours-worked.csv", "latest.csv", "oecd-average.csv"],
    "ghg-emissions-by-country": ["gcb-fossil-co2.csv", "edgar-non-co2-ghg.csv"],
    "internet-users-by-country": ["adoption-by-country.csv", "latest.csv", "world-and-regions.csv"],
    "human-development-index": ["hdi.csv", "countries.csv"],
}

for repo, files in REPOS.items():
    for path in ["datapackage.json"] + [f"data/{f}" for f in files]:
        out = f"{repo}-{path.split('/')[-1]}"
        url = BASE.format(repo=repo, path=path)
        with urllib.request.urlopen(url, timeout=120) as r:
            body = r.read()
        (RAW / out).write_bytes(body)
        print(f"{out}: {len(body)} bytes")
