"""Turn the second wave of raw files (_src/raw/world/, from fetch_world.py) into _src/data/macro_world.json.

    python _src/clean_world.py

Same rules as clean_macro.py: never fill a gap, never edit a value, never guess a unit, list every
decision in _src/data/macro_world_repairs.json (printed on the About the data page).
"""
import csv
import json
import pathlib
from collections import defaultdict

import clean_macro as cm

SRC = pathlib.Path(__file__).resolve().parent
RAW = SRC / "raw" / "world"
OUT = SRC / "data"
DIG = {"gdp_ppp_pc": 0}
repairs = []


def rep(dataset, text):
    repairs.append({"dataset": dataset, "repair": text})


def rd(name):
    with open(RAW / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    OUT.mkdir(exist_ok=True)
    meta = json.loads((RAW / "indicators.json").read_text(encoding="utf-8"))
    base = json.loads((OUT / "macro_countries.json").read_text(encoding="utf-8"))
    ours = {c["code"] for c in base["countries"]}
    agg_names = {a["code"]: a["name"] for a in base["aggregates"]}
    series = defaultdict(lambda: defaultdict(dict))
    agg = defaultdict(lambda: defaultdict(dict))
    agg_label = dict(agg_names)
    unmatched = defaultdict(set)
    for key in meta:
        for r in rd(f"wb_{key}.csv"):
            code, y, v = r["code"], int(r["year"]), cm.num(r["value"])
            if v is None:
                continue
            if code in ours:
                series[code][key][y] = v
            else:
                agg[code][key][y] = v
                agg_label.setdefault(code, r["name"])
                if code not in agg_names:
                    unmatched[code].add(r["name"])
    countries = []
    for c in base["countries"]:
        s = {k: cm.pack(v, DIG.get(k, 2)) for k, v in series.get(c["code"], {}).items()}
        s = {k: v for k, v in s.items() if v}
        countries.append({"code": c["code"], "s": s})
    aggs = []
    for code in sorted(agg, key=lambda x: agg_label.get(x, x)):
        s = {k: cm.pack(v, DIG.get(k, 2)) for k, v in agg[code].items()}
        aggs.append({"code": code, "name": agg_label.get(code, code), "s": {k: v for k, v in s.items() if v}})
    missing = sorted(c["name"] for c in base["countries"] if not series.get(c["code"]))
    rep("countries", f"The same {len(ours)} countries as the first wave: a World Bank row is a country only if its code is in that list. The other {len(aggs)} codes (regions, income groups, the world) are kept apart in the aggregates list, so no ranking mixes them. Countries with no figure in any of the {len(meta)} indicators: {', '.join(missing) if missing else 'none'}")
    rep("indicators", "Every value is the World Bank's, unchanged. Each indicator's name, unit, source organisation and definition are kept in the data file exactly as the World Bank's metadata API gives them (see 'indicators'); the pages cite the organisation behind each figure, not only the World Bank")
    rep("indicators", "Latest-value rankings use each country's most recent figure from 2015 on, and say which year; sparse indicators (government debt, Gini, poverty, literacy) are reported by country in different years, so a ranking of them compares different years and the page says so")
    rep("indicators", "Rankings of ratios to GDP (trade, current account, FDI, tax, debt, military) keep only countries with at least a million people, so a financial centre or island economy (the US Virgin Islands' trade is 863% of GDP in 2008; the Cayman Islands' FDI inflow is 1,710% in 2015) does not take every top place. No value is edited or removed from the data file")
    rep("government", "Government debt, tax and spending: the World Bank's central-government series are sparse before 2000 and hold implausible early values (Spain's debt is 2,004% of GDP in 1970; Sudan's tax revenue is 639% of GDP in 1999, around its currency revaluation). They are left in the data file unchanged and are outside every chart, which starts in 2000 or later")
    rep("government", "Debt covers central government only (and for few countries): only 56 countries have a figure from 2015 on, so the debt ranking is of those 56, not of the world")
    rep("living", "Gini index, poverty headcount ($3.00 a day, 2021 prices; the file's own indicator name is on the page) and adult literacy come from household surveys held every few years in each country; the latest figure is a different year for each country")
    rep("living", "Under-five mortality is deaths per 1,000 live births; the series has a value above 500 for Cambodia in the 1970s and South Sudan in 1988 (war years, UN estimates), left unchanged and outside the charts, which start in 1990")
    rep("work", "Unemployment and participation are the International Labour Organization's modelled estimates, not each country's own survey figure, so they can differ from the national rate: the US value here is the ILO's, the Jobs page's is the BLS's")
    rep("work", "Value added shares (agriculture, industry, services) do not always sum to 100 for a country in the file, because of taxes and subsidies on products and rounding; no share is rescaled")
    rep("growth", "Real GDP growth is the World Bank's growth of GDP at constant prices (annual %), so unlike the nominal GDP on the Economies page it is not inflated by prices or exchange rates; growth rates above 40% a year (34 country-years, nearly all before 2000 or in small oil economies) are kept and not used in rankings")
    rep("growth", "GDP per person in PPP is in current international dollars (World Bank, ICP-based) and starts in 1990 for most countries")
    # markets and climate files
    out = {}
    out["us10y"] = {r["Date"][:7]: cm.num(r["Rate"]) for r in rd("us10y_monthly.csv") if cm.num(r["Rate"]) is not None}
    hp = {}
    for r in rd("house_prices_us.csv"):
        v = cm.num(r["National-US"])
        if v is not None:
            hp[r["Date"][:7]] = v
    out["house"] = hp
    rep("rates", "US 10-year Treasury yield: the Federal Reserve's monthly average of the constant-maturity yield (FRED GS10), 1953 on, in percent a year; no month is missing")
    rep("rates", "US house prices: the S&P CoreLogic Case-Shiller national index, not seasonally adjusted, January 2000 = 100 (the file's own base); it is a price index of repeat sales of existing homes, not an average price in dollars")
    temp = defaultdict(dict)
    for r in rd("temp_annual.csv"):
        v = cm.num(r["Mean"])
        if v is not None:
            temp[r["Source"]][int(r["Year"])] = v
    out["temp"] = {k: dict(sorted(v.items())) for k, v in temp.items()}
    rep("climate", "Global temperature: anomalies in degrees Celsius against the 1951 to 1980 average for NASA's GISTEMP and against the 20th-century mean for NOAA's GCAG (the file's two sources); they use different baselines, so only each series' own change is comparable, and the pages draw one series, GISTEMP, from 1880")
    sea = {}
    for r in rd("sea_level.csv"):
        v = cm.num(r["CSIRO Adjusted Sea Level"])
        if v is not None:
            sea[int(r["Year"])] = v
    out["sea"] = sea
    rep("climate", "Sea level: inches relative to 1880 (the EPA's compilation of CSIRO's tide-gauge and satellite series), the file's own unit; converted to millimetres on the page (25.4 mm per inch). The NOAA satellite column is not used: it starts in 1993 and is not on the same baseline")
    cm.dump("macro_world", {"indicators": meta, "countries": countries, "aggregates": aggs, "markets": out})
    cm.dump("macro_world_repairs", repairs)
    print(f"{len(countries)} countries, {len(aggs)} aggregates, {len(meta)} indicators, {len(repairs)} repairs")


if __name__ == "__main__":
    main()
