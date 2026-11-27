"""Download the second wave of open datasets into _src/raw/world/ (unchanged except that only the
columns this site uses are kept and empty observations are not written), for clean_world.py.

    python _src/fetch_world.py

World Bank: World Development Indicators through the public API (CC-BY-4.0), one CSV per indicator
plus the indicator's own metadata (name, unit, source organisation, definition) in indicators.json.
Open Knowledge Foundation `datasets` repositories: US 10-year Treasury yields (FRED GS10), the US
house-price index (S&P CoreLogic Case-Shiller via FRED), global temperature anomalies (NASA GISTEMP and
NOAA) and sea level (CSIRO, NOAA). Nothing is edited or filled in.
"""
import csv
import json
import pathlib
import ssl
import urllib.request

RAW = pathlib.Path(__file__).resolve().parent / "raw" / "world"
WB = "https://api.worldbank.org/v2/"
# key: (indicator id, group)
INDICATORS = {
    "growth": ("NY.GDP.MKTP.KD.ZG", "growth"), "growth_pc": ("NY.GDP.PCAP.KD.ZG", "growth"), "gdp_ppp_pc": ("NY.GDP.PCAP.PP.CD", "growth"),
    "trade": ("NE.TRD.GNFS.ZS", "trade"), "cab": ("BN.CAB.XOKA.GD.ZS", "trade"), "fdi": ("BX.KLT.DINV.WD.GD.ZS", "trade"),
    "debt": ("GC.DOD.TOTL.GD.ZS", "government"), "tax": ("GC.TAX.TOTL.GD.ZS", "government"), "spend": ("GC.XPN.TOTL.GD.ZS", "government"), "mil": ("MS.MIL.XPND.GD.ZS", "government"),
    "life": ("SP.DYN.LE00.IN", "living"), "fert": ("SP.DYN.TFRT.IN", "living"), "u5": ("SH.DYN.MORT", "living"), "gini": ("SI.POV.GINI", "living"),
    "poverty": ("SI.POV.DDAY", "living"), "elec": ("EG.ELC.ACCS.ZS", "living"), "net": ("IT.NET.USER.ZS", "living"), "lit": ("SE.ADT.LITR.ZS", "living"),
    "unemp": ("SL.UEM.TOTL.ZS", "work"), "youth": ("SL.UEM.1524.ZS", "work"), "fpart": ("SL.TLF.CACT.FE.ZS", "work"), "mpart": ("SL.TLF.CACT.MA.ZS", "work"),
    "agri": ("NV.AGR.TOTL.ZS", "work"), "ind": ("NV.IND.TOTL.ZS", "work"), "serv": ("NV.SRV.TOTL.ZS", "work"),
}
D = "https://raw.githubusercontent.com/datasets/{}/main/data/{}"
FILES = {
    "us10y_monthly.csv": D.format("bond-yields-us-10y", "monthly.csv"),
    "house_prices_us.csv": D.format("house-prices-us", "national-month.csv"),
    "temp_annual.csv": D.format("global-temp", "annual.csv"),
    "sea_level.csv": D.format("sea-level-rise", "epa-sea-level.csv"),
}


def get(url):
    ctx = ssl.create_default_context(cafile="/root/.ccr/ca-bundle.crt") if pathlib.Path("/root/.ccr/ca-bundle.crt").exists() else None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=180, context=ctx) as r:
                return r.read()
        except Exception:
            if attempt == 3:
                raise


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    meta = {}
    for key, (ind, group) in INDICATORS.items():
        m = json.loads(get(f"{WB}indicator/{ind}?format=json"))[1][0]
        meta[key] = {"id": ind, "group": group, "name": m["name"], "unit": m.get("unit", ""), "source": m["source"]["value"],
                     "organisation": " ".join(m.get("sourceOrganization", "").split()), "note": " ".join(m.get("sourceNote", "").split())}
        data = json.loads(get(f"{WB}country/all/indicator/{ind}?format=json&per_page=20000&date=1960:2025"))
        rows = data[1] or []
        assert data[0]["pages"] == 1, (ind, data[0])
        with open(RAW / f"wb_{key}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["code", "name", "year", "value"])
            n = 0
            for r in rows:
                if r["value"] is None:
                    continue
                w.writerow([r["countryiso3code"] or r["country"]["id"], r["country"]["value"], r["date"], r["value"]])
                n += 1
        meta[key]["lastupdated"] = data[0]["lastupdated"]
        print("fetched", ind, n, "observations")
    (RAW / "indicators.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, url in FILES.items():
        (RAW / name).write_bytes(get(url))
        print("fetched", name)


if __name__ == "__main__":
    main()
