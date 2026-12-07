"""Build the unified comparison dataset from the cleaned and raw sources.

compare.json is one long-format table: entity x indicator x year -> value,
with source and licence metadata per indicator. The comparison viewer reads
only this file. Nothing is interpolated: a year with no figure is absent.

    python _src/clean_compare.py
"""
import csv
import json
import pathlib

SRC = pathlib.Path(__file__).resolve().parent
DATA = SRC / "data"
RAWC = SRC / "raw" / "compare"
RAWA = SRC / "raw" / "atlas"
L = lambda n: json.loads((DATA / f"{n}.json").read_text(encoding="utf-8"))

def raw(path):
    with path.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if any(v.strip() for v in r.values())]

def num(v):
    return float(v) if v not in ("", None) else None

COUNTRIES = L("macro_countries")
WORLD = L("macro_world")
BY_NAME = {c["name"].lower(): c["code"] for c in COUNTRIES["countries"]}
NAMES = {c["code"]: c["name"] for c in COUNTRIES["countries"]}
REGIONS = {c["code"]: c.get("region", "") for c in COUNTRIES["countries"]}

INDICATORS = []
SERIES = {}

def add(id_, label, unit, dataset, source, licence, page, points):
    """points: {entity_code: [[year, value], ...]}; nulls are dropped here."""
    clean = {code: [[y, v] for y, v in pts if v is not None] for code, pts in points.items()}
    clean = {code: pts for code, pts in clean.items() if pts}
    if not clean:
        return
    INDICATORS.append({"id": id_, "label": label, "unit": unit, "dataset": dataset,
                       "source": source, "licence": licence, "page": page,
                       "entities": len(clean), "observations": sum(len(p) for p in clean.values())})
    SERIES[id_] = clean

MACRO_SRC = "World Bank and Our World in Data, compiled in _src/data/macro_countries.json"
MACRO_LIC = "CC-BY-4.0 (World Bank)"
WORLD_SRC = "World Bank World Development Indicators via _src/fetch_world.py"
WORLD_LIC = "CC-BY-4.0 (World Bank)"

# ---- macro_countries: series stored as {y0, v:[...]}
MC_LABELS = {
    "gdp": ("GDP, current US$", "US$", "macro_countries.json"),
    "pop": ("Population", "people", "macro_countries.json"),
    "infl": ("Inflation, consumer prices", "%", "macro_countries.json"),
    "cpi": ("Consumer price index", "index", "macro_countries.json"),
    "co2": ("Fossil CO2 emissions", "Mt", "macro_countries.json"),
    "co2pc": ("CO2 per person", "t", "macro_countries.json"),
    "energypc": ("Energy use per person", "kWh", "macro_countries.json"),
}
for key, (label, unit, ds) in MC_LABELS.items():
    pts = {}
    for c in COUNTRIES["countries"]:
        s = c["s"].get(key)
        if not s:
            continue
        pts[c["code"]] = [[s["y0"] + i, v] for i, v in enumerate(s["v"])]
    add(f"mc_{key}", label, unit, ds, MACRO_SRC, MACRO_LIC, "economies.html", pts)

# ---- macro_world: 22 World Bank indicator series
for key, meta in WORLD["indicators"].items():
    pts = {}
    for c in WORLD["countries"]:
        s = c["s"].get(key)
        if not s:
            continue
        pts[c["code"]] = [[s["y0"] + i, v] for i, v in enumerate(s["v"])]
    add(f"wdi_{key}", meta["name"], meta.get("unit", ""), "macro_world.json",
        f"World Bank WDI {meta['id']}", WORLD_LIC, "world.html", pts)

# ---- atlas datasets: latest-year cross-country values become one-year indicators
A = {n: L(f"atlas_{n}") for n in ("hours", "hdi", "internet", "emissions", "gambling")}

def by_name(points, year):
    out = {}
    for name, v in points:
        code = BY_NAME.get(name.lower())
        if code:
            out.setdefault(code, []).append([year, v])
    return out

add("atlas_hours", "Annual hours worked per worker", "hours", "atlas_hours.json",
    "OECD Data Explorer via datasets/hours-worked-by-country", A["hours"]["licence"], "hours.html",
    by_name([(n, v) for n, v in A["hours"]["latest"]], A["hours"]["latest_year"]))
add("atlas_hdi", "Human Development Index", "index", "atlas_hdi.json",
    "UNDP Human Development Report", A["hdi"]["licence"], "hdi.html",
    by_name([(n, v) for n, v in A["hdi"]["latest"]], A["hdi"]["last_year"]))
add("atlas_internet", "Internet users, % of population", "%", "atlas_internet.json",
    "ITU via World Bank WDI", A["internet"]["licence"], "internet.html",
    by_name([(n, v) for n, v in A["internet"]["latest"]], A["internet"]["world_last"]["year"]))
add("atlas_co2", "Territorial fossil CO2", "Mt", "atlas_emissions.json",
    "Global Carbon Budget 2026", A["emissions"]["licence"], "emissions.html",
    by_name([(n, v) for n, v in A["emissions"]["top"]], A["emissions"]["co2_last_year"]))

# ---- extreme poverty: country surveys, latest observation per country (line $3/day)
pov = raw(RAWC / "extreme-poverty-country-surveys.csv")
pov_latest = {}
for r in pov:
    if r["poverty_line"] != "3" or not r["headcount_ratio"]:
        continue
    code, year, v = r["country_code"], int(r["year"]), num(r["headcount_ratio"])
    if code not in pov_latest or year > pov_latest[code][0]:
        pov_latest[code] = (year, v)
add("pov_headcount", "Extreme poverty headcount ratio, $3/day", "share", "extreme-poverty-country-surveys.csv",
    "World Bank Poverty and Inequality Platform", "CC-BY-4.0", "poverty.html",
    {code: [[y, v]] for code, (y, v) in pov_latest.items()})

# ---- BP world energy: consumption by country, latest year
for key, fn, label, unit in [
    ("bp_oil", "energy-bp-oil-consumption.csv", "Oil consumption", "kbbl/day"),
    ("bp_gas", "energy-bp-gas-consumption.csv", "Gas consumption", "bcm"),
    ("bp_coal", "energy-bp-coal-consumption.csv", "Coal consumption", "EJ"),
    ("bp_co2", "energy-bp-co2-emissions.csv", "CO2 emissions (BP)", "Mt"),
]:
    rows_ = raw(RAWC / fn)
    col = [c for c in rows_[0] if c not in ("country", "year")][0]
    latest = max(int(r["year"]) for r in rows_)
    add(key, label, unit, fn, "BP Statistical Review of World Energy 2020", "other (BP)", "energy.html",
        by_name([(r["country"], num(r[col])) for r in rows_ if int(r["year"]) == latest and num(r[col]) is not None], latest))

# ---- employment-us: national series (one global entity)
emp = raw(RAWC / "employment-us-aat1.csv")
add("us_unemp", "US unemployment rate", "%", "employment-us-aat1.csv",
    "US Bureau of Labor Statistics AAT1 via datasets/employment-us", "ODC-PDDL", "employment.html",
    {"USA": [[int(r["year"]), num(r["unemployed_percent"])] for r in emp if num(r["unemployed_percent"]) is not None]})

entities = sorted(set(code for pts in SERIES.values() for code in pts))
out = {
    "entities": [{"code": c, "name": NAMES.get(c, c), "region": REGIONS.get(c, "")} for c in entities],
    "indicators": INDICATORS,
    "series": SERIES,
}
(DATA / "compare.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
print(f"compare.json: {len(entities)} entities, {len(INDICATORS)} indicators, "
      f"{(DATA / 'compare.json').stat().st_size // 1024} KB")
