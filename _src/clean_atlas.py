"""Clean the five atlas datasets from the raw CSVs and build the data index.

Every figure is computed here from the downloaded files. Nothing is estimated
or filled. atlas_index.json is the single place that links each page to its
dataset, raw files, source and licence — the Atlas page reads it.

    python _src/clean_atlas.py
"""
import csv
import json
import pathlib

SRC = pathlib.Path(__file__).resolve().parent
RAW = SRC / "raw" / "atlas"
DATA = SRC / "data"

def rows(name):
    with (RAW / name).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if any(v.strip() for v in r.values())]

def f(v):
    return float(v) if v not in ("", None) else None

def pkg(repo):
    return json.loads((RAW / f"{repo}-datapackage.json").read_text(encoding="utf-8"))

def licence(d):
    lic = d.get("licenses") or d.get("license") or []
    if isinstance(lic, list) and lic:
        return lic[0].get("name", ""), lic[0].get("title", ""), lic[0].get("path", "")
    return str(lic), "", ""

def write(name, obj):
    (DATA / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

# ---- US gambling revenue (PDDL-1.0)
p = pkg("us-gambling-revenue")
g = rows("us-gambling-revenue-annual-totals.csv")
gs = rows("us-gambling-revenue-annual-by-state.csv")
gm = rows("us-gambling-revenue-monthly-totals.csv")
gc = rows("us-gambling-revenue-coverage.csv")
vert = {}
for r in g:
    vert.setdefault(r["vertical"], []).append({"year": int(r["year"]), "billions": f(r["revenue_billions"]), "states": int(r["states_reporting"])})
last_year = max(int(r["year"]) for r in g)
last = [(r["vertical"], f(r["revenue_billions"]), int(r["states_reporting"])) for r in g if int(r["year"]) == last_year]
gambling = {
    "name": "US gambling revenue", "repo": "us-gambling-revenue", "page": "gambling",
    "source": [s.get("title", "") for s in p.get("sources", [])][:3],
    "licence": licence(p)[0], "licence_title": licence(p)[1], "source_url": f"https://github.com/datasets/{p.get('name', 'us-gambling-revenue')}",
    "raw_files": ["us-gambling-revenue-annual-totals.csv", "us-gambling-revenue-annual-by-state.csv", "us-gambling-revenue-monthly-totals.csv", "us-gambling-revenue-coverage.csv"],
    "annual_rows": len(g), "state_rows": len(gs), "monthly_rows": len(gm), "coverage_rows": len(gc),
    "first_year": min(int(r["year"]) for r in g), "last_year": last_year,
    "verticals": sorted(vert), "by_vertical": vert, "last_totals": last,
    "last_total": sum(x[1] for x in last), "states": len(set(r["state"] for r in gs)),
    "states_reporting": max(x[2] for x in last),
    "not": "Revenue is operator win as reported by state agencies, not household spending or tax receipts; only states that report a vertical are covered, and coverage changes by year.",
}
write("atlas_gambling", gambling)

# ---- Hours worked (OECD Terms of Use)
p = pkg("hours-worked-by-country")
h = rows("hours-worked-by-country-hours-worked.csv")
hl = rows("hours-worked-by-country-latest.csv")
ho = rows("hours-worked-by-country-oecd-average.csv")
latest = sorted([(r["country"], f(r["hours_per_worker"])) for r in hl if f(r["hours_per_worker"]) is not None], key=lambda x: x[1])
hours = {
    "name": "Hours worked by country", "repo": "hours-worked-by-country", "page": "hours",
    "source": [s.get("title", "") for s in p.get("sources", [])][:3],
    "licence": licence(p)[0], "licence_title": licence(p)[1], "source_url": "https://github.com/datasets/hours-worked-by-country",
    "raw_files": ["hours-worked-by-country-hours-worked.csv", "hours-worked-by-country-latest.csv", "hours-worked-by-country-oecd-average.csv"],
    "rows": len(h), "countries": len(set(r["country"] for r in h)),
    "first_year": min(int(r["year"]) for r in h), "last_year": max(int(r["year"]) for r in h),
    "latest_year": max(int(r["year"]) for r in hl), "latest": latest,
    "highest": latest[-1], "lowest": latest[0],
    "oecd_series": [{"year": int(r["year"]), "hours": f(r["hours_per_worker"])} for r in ho if f(r["hours_per_worker"]) is not None],
    "not": "Average annual hours actually worked per worker; not hours per person of working age, not a measure of productivity, and the latest year differs by country.",
}
write("atlas_hours", hours)

# ---- GHG emissions (CC-BY-4.0)
p = pkg("ghg-emissions-by-country")
c = rows("ghg-emissions-by-country-gcb-fossil-co2.csv")
e = rows("ghg-emissions-by-country-edgar-non-co2-ghg.csv")
cy = max(int(r["year"]) for r in c if r["type"] == "country")
top = sorted([(r["country"], f(r["territorial_mtco2"])) for r in c
              if r["type"] == "country" and int(r["year"]) == cy and f(r["territorial_mtco2"]) is not None], key=lambda x: x[1], reverse=True)
world = [{"year": int(r["year"]), "mtco2": f(r["territorial_mtco2"])} for r in c if r["type"] == "world" and f(r["territorial_mtco2"]) is not None]
ey = max(int(r["year"]) for r in e if r["type"] == "country")
ghg = {
    "name": "Greenhouse gas emissions by country", "repo": "ghg-emissions-by-country", "page": "emissions",
    "source": [s.get("title", "") for s in p.get("sources", [])][:3],
    "licence": licence(p)[0], "licence_title": licence(p)[1], "source_url": "https://github.com/datasets/ghg-emissions-by-country",
    "raw_files": ["ghg-emissions-by-country-gcb-fossil-co2.csv", "ghg-emissions-by-country-edgar-non-co2-ghg.csv"],
    "co2_rows": len(c), "edgar_rows": len(e), "countries": len(set(r["country"] for r in c if r["type"] == "country")),
    "first_year": min(int(r["year"]) for r in c), "co2_last_year": cy, "edgar_last_year": ey,
    "top": top[:15], "top_country": top[0], "top_share": top[0][1] / sum(v for _, v in top),
    "top_world_share": top[0][1] / world[-1]["mtco2"],
    "world_series": world, "world_last": world[-1],
    "not": "Territorial fossil CO2 in million tonnes, and separate EDGAR non-CO2 gases in MtCO2e; they are different measures and are not added together here. Consumption-based emissions and transfers are in the source but not charted.",
}
write("atlas_emissions", ghg)

# ---- Internet users (ITU Website Terms of Use)
p = pkg("internet-users-by-country")
i = rows("internet-users-by-country-adoption-by-country.csv")
il = rows("internet-users-by-country-latest.csv")
iw = rows("internet-users-by-country-world-and-regions.csv")
il_sorted = sorted([(r["country"], f(r["internet_users_pct"])) for r in il if f(r["internet_users_pct"]) is not None], key=lambda x: x[1])
world_i = [{"year": int(r["year"]), "pct": f(r["internet_users_pct"])} for r in iw if r["area"] == "World" and f(r["internet_users_pct"]) is not None]
internet = {
    "name": "Internet users by country", "repo": "internet-users-by-country", "page": "internet",
    "source": [s.get("title", "") for s in p.get("sources", [])][:3],
    "licence": licence(p)[0], "licence_title": licence(p)[1], "source_url": "https://github.com/datasets/internet-users-by-country",
    "raw_files": ["internet-users-by-country-adoption-by-country.csv", "internet-users-by-country-latest.csv", "internet-users-by-country-world-and-regions.csv"],
    "adoption_rows": len(i), "latest_rows": len(il), "regions_rows": len(iw),
    "first_year": min(int(r["year"]) for r in i), "last_year": max(int(r["year"]) for r in i),
    "latest": il_sorted, "highest": il_sorted[-1], "lowest": il_sorted[0],
    "world_series": world_i, "world_last": world_i[-1],
    "not": "Individuals using the internet as a share of population; not a measure of connection quality or speed. The latest year differs by country, and country figures come from ITU via the World Bank WDI API.",
}
write("atlas_internet", internet)

# ---- Human Development Index (CC-BY-3.0)
p = pkg("human-development-index")
d = rows("human-development-index-hdi.csv")
dc = rows("human-development-index-countries.csv")
hdi = [r for r in d if r["indicator"] == "hdi" and r["entity_type"] == "country" and f(r["value"]) is not None]
hy = max(int(r["year"]) for r in hdi)
latest_hdi = sorted([(r["country"], f(r["value"])) for r in hdi if int(r["year"]) == hy], key=lambda x: x[1])
groups = {}
for r in dc:
    if r["hdi_group"]:
        groups[r["hdi_group"]] = groups.get(r["hdi_group"], 0) + 1
hdi_data = {
    "name": "Human Development Index", "repo": "human-development-index", "page": "hdi",
    "source": [s.get("title", "") for s in p.get("sources", [])][:3],
    "licence": licence(p)[0], "licence_title": licence(p)[1], "source_url": "https://github.com/datasets/human-development-index",
    "raw_files": ["human-development-index-hdi.csv", "human-development-index-countries.csv"],
    "rows": len(d), "hdi_rows": len(hdi), "country_rows": len(dc),
    "indicators": sorted(set(r["indicator"] for r in d)),
    "first_year": min(int(r["year"]) for r in d), "last_year": hy,
    "latest": latest_hdi, "highest": latest_hdi[-1], "lowest": latest_hdi[0],
    "groups": groups, "rank_year": max(int(r["rank_year"]) for r in dc if r["rank_year"]),
    "not": "HDI is a composite index of health, education and income, not income per person and not a measure of wellbeing; other indicators (IHDI, GDI, GII, PHDI) are in the source but not charted here.",
}
write("atlas_hdi", hdi_data)

# ---- the linkage index: one row per dataset, used by the Atlas and data pages
index = []
for obj in (gambling, hours, ghg, internet, hdi_data):
    index.append({
        "name": obj["name"], "page": obj["page"], "dataset": f"atlas_{obj['page']}.json",
        "repo": obj["repo"], "source_url": obj["source_url"],
        "licence": obj["licence"], "licence_title": obj["licence_title"],
        "sources": obj["source"], "raw_files": obj["raw_files"], "not": obj["not"],
    })
# The comparison collection feeds the viewer and three topic pages. Its three
# sub-datasets keep their own licences, so they are listed separately.
index += [
    {"name": "US employment (AAT1)", "page": "employment", "dataset": "compare.json",
     "repo": "datasets/employment-us", "source_url": "https://github.com/datasets/employment-us",
     "licence": "odc-pddl", "licence_title": "", "sources": ["US Bureau of Labor Statistics AAT1"],
     "raw_files": ["employment-us-aat1.csv"], "not": "Annual national estimates in thousands of people; not monthly or state-level."},
    {"name": "Extreme poverty", "page": "poverty", "dataset": "compare.json",
     "repo": "datasets/extreme-poverty", "source_url": "https://github.com/datasets/extreme-poverty",
     "licence": "CC-BY-4.0", "licence_title": "", "sources": ["World Bank Poverty and Inequality Platform"],
     "raw_files": ["extreme-poverty-aggregates.csv", "extreme-poverty-country-surveys.csv"],
     "not": "Headcount ratios at different poverty lines are not comparable; surveys are not annual."},
    {"name": "Energy and commodities (three sub-datasets)", "page": "energy", "dataset": "compare.json",
     "repo": "datasets/energy-and-commodities", "source_url": "https://github.com/datasets/energy-and-commodities",
     "licence": "other (BP), ODC-PDDL, odc-pddl", "licence_title": "",
     "sources": ["BP Statistical Review of World Energy 2020", "Stooq metal prices", "US EIA historical energy tables"],
     "raw_files": ["energy-bp-*.csv", "energy-metals-*.csv", "energy-us-*.csv"],
     "not": "Three different units and licences; they are not merged into one measure."},
]
write("atlas_index", {"datasets": index, "count": len(index)})
print(f"atlas_index.json: {len(index)} datasets")
