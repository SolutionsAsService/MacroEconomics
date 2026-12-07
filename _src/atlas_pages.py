"""The Atlas: an index of every page, a map of every dataset, and five topic pages.

Imported by build.py through make(B). All figures come from the atlas_*.json
files written by clean_atlas.py from the raw CSVs.
"""
import json
import pathlib

SRC = pathlib.Path(__file__).resolve().parent
D = lambda n: json.loads((SRC / "data" / f"atlas_{n}.json").read_text(encoding="utf-8"))
G, H, E, I, HDI = D("gambling"), D("hours"), D("emissions"), D("internet"), D("hdi")
INDEX = D("index")

# One description per page, so the Atlas can list what each page is for.
DESC = {
    "index": "Home: the six headline figures and the wider economy",
    "atlas": "Every page and every source, grouped and searchable",
    "datasets": "The JSON data behind each page, with row counts",
    "compare": "Any countries, any two indicators, scatter or time series",
    "indicators": "All 42 indicators in the viewer, with sources and licences",
    "employment": "US employment and unemployment since 1941",
    "poverty": "World and country extreme poverty since 1981",
    "energy": "BP world energy, metal prices and US energy history",
    "explorer": "Any two countries side by side: GDP, people, prices, carbon",
    "economies": "The largest economies and their shares of world GDP",
    "people": "Population, regional shares and the fastest-changing countries",
    "prices": "Inflation in every country, world prices, US prices since 1913",
    "markets": "Brent, WTI, gold, the S&P 500, gas and house prices",
    "money": "22 currencies against the US dollar since 2000",
    "jobs": "US unemployment and participation since 1941",
    "climate": "Fossil CO2, Mauna Loa CO2, emissions against income",
    "growth": "World growth, GDP per person at purchasing power",
    "trade": "Trade shares, current accounts, foreign direct investment",
    "government": "Military spending, tax revenue, central government debt",
    "living": "Life expectancy, schooling, internet, electricity, inequality",
    "work": "Unemployment, participation, sector shares",
    "rates": "US 10-year yield, real yield, house prices",
    "warming": "NASA temperature anomaly, decade averages, sea level",
    "oil": "Proved reserves counted three ways, and production",
    "inflation": "What 100 from 1960 buys, and yearly inflation",
    "ports": "Two ranking methods for container ports",
    "cfa-franc": "The euro peg, the two zones and 14 countries",
    "funding": "A quadratic funding calculator and nine other mechanisms",
    "crypto-strategies": "Eight strategies, each beside how it loses",
    "market-returns": "99 annual US market returns from 1927",
    "gold": "192 annual gold prices from 1833",
    "gambling": "US gambling revenue by state and vertical since 2018",
    "hours": "Annual hours worked per worker in 45 countries",
    "emissions": "Territorial fossil CO2 and non-CO2 greenhouse gases",
    "internet": "Internet use as a share of population, by country and world",
    "hdi": "The Human Development Index and its components since 1990",
    "world": "Hub for the 25 World Bank indicators and their compilers",
    "data": "Every source, gap, repair and licence",
}

SECTIONS = [
    ("Start here", ["index", "atlas", "datasets", "compare", "indicators", "data", "world"]),
    ("The wider economy", ["explorer", "economies", "people", "prices", "markets", "money", "jobs", "climate"]),
    ("World Bank indicators", ["growth", "trade", "government", "living", "work", "rates", "warming"]),
    ("Six original topics", ["oil", "inflation", "ports", "cfa-franc", "funding", "crypto-strategies"]),
    ("Market series", ["market-returns", "gold"]),
    ("Atlas datasets", ["gambling", "hours", "emissions", "internet", "hdi"]),
    ("Comparison datasets", ["employment", "poverty", "energy"]),
]

ATLAS_JS = """// Filter the atlas list as you type; the page stays usable without JavaScript.
(function () {
  var box = document.getElementById('atlas-q');
  if (!box) return;
  var cards = Array.prototype.slice.call(document.querySelectorAll('[data-atlas-item]'));
  var status = document.getElementById('atlas-count');
  box.addEventListener('input', function () {
    var q = box.value.trim().toLowerCase(), n = 0;
    cards.forEach(function (c) {
      var hit = !q || (c.getAttribute('data-atlas-item') || '').indexOf(q) !== -1;
      c.hidden = !hit;
      if (hit) n++;
    });
    if (status) status.textContent = n + ' of ' + cards.length + ' pages';
  });
})();
"""


def make(B):
    layout, frame, table, e = B.layout, B.frame, B.table, B.e

    def head(kicker, h1, plain, warn=""):
        return (f'<header class="page-head wrap"><p class="kicker">{kicker}</p><h1>{h1}</h1>'
                f'<p class="plain"><strong>In plain words:</strong> {plain}</p>'
                + (f'<p class="warn"><strong>What this is not:</strong> {warn}</p>' if warn else "") + '</header>')

    def source_line(d, extra=""):
        src = "; ".join(s for s in d["source"] if s)[:600]
        return (f'Source: {e(src)}. Licence: {e(d["licence"])}'
                + (f' ({e(d["licence_title"])})' if d["licence_title"] else "")
                + f'. {extra} <a href="{d["source_url"]}">Dataset repository</a>')

    def bars(rows, aria, fmt=lambda v: f"{v:,.0f}"):
        return B.hbars([{"label": str(n), "value": v} for n, v in rows], "label", "value", fmt, aria=aria)

    def page_atlas():
        cards = []
        for title, slugs in SECTIONS:
            cards.append(f'<section class="atlas-group" aria-labelledby="ag-{slugs[0]}"><h2 id="ag-{slugs[0]}">{e(title)}</h2><ul class="atlas-list">')
            for s in slugs:
                text = f"{s} {DESC.get(s, '')}".lower()
                cards.append(f'<li data-atlas-item="{e(text)}"><a href="{s}.html">{e(s.replace("-", " ").title())}</a><span>{e(DESC.get(s, ""))}</span></li>')
            cards.append("</ul></section>")
        rows = [[f'<a href="{d["page"]}.html">{e(d["name"])}</a>',
                 e(d["dataset"]), e(d["licence"]), str(len(d["raw_files"])),
                 f'<a href="{d["source_url"]}">source</a>'] for d in INDEX["datasets"]]
        tbl = table(["Dataset / page", "Cleaned JSON", "Licence", "Raw files", "Link"], rows)
        total = sum(len(s) for _, s in SECTIONS)
        body = f"""{head('Atlas', 'Every page and every source', 'one index for the whole site, and one table showing which dataset feeds which page. Type in the box to narrow the list.')}
<section class="section wrap">
  <p class="kicker">Find a page</p>
  <label class="field" for="atlas-q">Search pages</label>
  <input class="field" id="atlas-q" type="search" placeholder="Try gold, hours, trade…" autocomplete="off">
  <p class="source" id="atlas-count" role="status">{total} of {total} pages</p>
  {''.join(cards)}
</section>
<section class="section wrap">
  <h2>How the data is linked</h2>
  <p>Each page reads one cleaned JSON file in <code>data/</code>; that file is computed by a script in <code>_src/</code> from raw CSVs kept unchanged in <code>_src/raw/</code>. The figures are recomputed from the raw files by <code>_src/check_figures.py</code>.</p>
  {tbl}
  <p><a href="datasets.html">All the data files →</a> · <a href="data.html">Sources, gaps and repairs →</a> · <a href="next/">Next.js edition →</a></p>
</section>"""
        return layout("atlas", "The Atlas: every page and every source · MacroEconomics",
                      f"An index of all {total} pages and the map from each dataset to the page that charts it, with sources and licences.",
                      body, crumb="Atlas", scripts='<script src="js/atlas.js" defer></script>')

    def page_datasets():
        groups = [
            ("Atlas datasets", ["atlas_gambling", "atlas_hours", "atlas_emissions", "atlas_internet", "atlas_hdi", "atlas_index"]),
            ("Market series", ["market_returns", "gold_prices"]),
            ("Six topics", ["oil", "inflation", "ports", "cfa_franc", "funding"]),
            ("Wider economy", ["macro_countries", "macro_markets", "macro_repairs", "macro_world", "macro_world_repairs", "repairs"]),
        ]
        out = []
        for title, names in groups:
            out.append(f'<h2>{e(title)}</h2><ul class="data-list">')
            for n in names:
                f_ = SRC / "data" / f"{n}.json"
                kb = f_.stat().st_size // 1024
                out.append(f'<li><a href="data/{n}.json">{n}.json</a><span>{kb} KB</span></li>')
            out.append('</ul>')
        body = f"""{head('Data', 'The data files, by section', 'the cleaned JSON behind every chart. Each file is committed so the host needs no build step, and each is linked to the page that uses it.')}
<section class="section wrap">
{''.join(out)}
<p>See <a href="atlas.html">the Atlas</a> for the page-to-dataset map, and <a href="data.html">About the data</a> for every source, gap and repair.</p>
</section>"""
        return layout("datasets", "Data files · MacroEconomics",
                      "The cleaned JSON data behind every MacroEconomics page, grouped by section, with the raw sources and licences listed in the Atlas.",
                      body, crumb="Data files")

    def page_gambling():
        take = (f"In {G['last_year']} the three verticals reported ${G['last_total']:.1f} billion in operator win, "
                f"with {G['states_reporting']} states reporting. Casino alone was ${G['last_totals'][0][1]:.2f} billion.")
        chart = bars([(d["year"], d["billions"]) for d in G["by_vertical"]["casino"]],
                     "Annual US casino revenue in billions of dollars", lambda v: f"${v:.1f} bn")
        tbl = table(["Year", "Vertical", "Revenue, $bn", "States reporting"],
                    [[r["year"], v, f"{r['billions']:.3f}", r["states"]]
                     for v in G["verticals"] for r in G["by_vertical"][v]], num_cols=(2, 3))
        body = f"""{head('Gambling revenue', f"US gambling revenue across {G['states']} states", 'operator win reported by state agencies, by year and by vertical: casino, sports betting and online gaming.')}
<section class="section wrap">
{frame('gambling', f'Casino revenue, $bn, {G["first_year"]}–{G["last_year"]}', source_line(G, f"{G['annual_rows']} annual rows, {G['state_rows']} state-year rows and {G['monthly_rows']} monthly rows."), chart, tbl, take)}
<p>{e(G['not'])}</p>
<p><a href="atlas.html">Back to the Atlas →</a></p>
</section>"""
        return layout("gambling", "US Gambling Revenue by State · MacroEconomics",
                      f"US gambling revenue from {G['first_year']} to {G['last_year']} by state and vertical, from state agency reports (PDDL-1.0).",
                      body, crumb="Gambling revenue")

    def page_hours():
        take = (f"Peru has the highest figure at {H['highest'][1]:,.0f} hours per worker; Germany the lowest at "
                f"{H['lowest'][1]:,.1f}. The OECD average fell from {H['oecd_series'][0]['hours']:,.0f} hours in "
                f"{H['oecd_series'][0]['year']} to {H['oecd_series'][-1]['hours']:,.0f} in {H['oecd_series'][-1]['year']}.")
        chart = bars([(n, v) for n, v in H["latest"][-12:][::-1]], "The twelve countries with the most hours worked per worker", lambda v: f"{v:,.0f} h")
        tbl = table(["Country", "Hours per worker"], [[e(n), f"{v:,.1f}"] for n, v in H["latest"][::-1]], num_cols=(1,))
        body = f"""{head('Hours worked', f"Annual hours worked in {H['countries']} countries", 'average annual hours actually worked per worker, from the OECD and its partner countries, with the OECD average since 1970.')}
<section class="section wrap">
{frame('hours', 'Latest year: hours per worker', source_line(H, f"{H['rows']} country-year rows from {H['first_year']} to {H['last_year']}; {len(H['latest'])} latest-year rows."), chart, tbl, take)}
<p>{e(H['not'])}</p>
<p><a href="atlas.html">Back to the Atlas →</a></p>
</section>"""
        return layout("hours", "Hours Worked by Country · MacroEconomics",
                      f"Annual hours actually worked per worker in {H['countries']} countries since {H['first_year']}, from the OECD (OECD Terms of Use).",
                      body, crumb="Hours worked")

    def page_emissions():
        take = (f"In {E['co2_last_year']}, China emitted {E['top_country'][1]:,.0f} million tonnes of territorial fossil CO2, "
                f"{E['top_world_share'] * 100:.0f}% of the world total of {E['world_last']['mtco2']:,.0f} million tonnes.")
        chart = bars(E["top"][:12], "The twelve largest territorial fossil CO2 emitters", lambda v: f"{v:,.0f} Mt")
        tbl = table(["Country", "Territorial fossil CO2, Mt"], [[e(n), f"{v:,.1f}"] for n, v in E["top"]], num_cols=(1,))
        body = f"""{head('Emissions', f"Greenhouse gas emissions across {E['countries']} countries", 'territorial fossil CO2 from the Global Carbon Budget, and separate non-CO2 gases from EDGAR. The two measures are not added together.')}
<section class="section wrap">
{frame('emissions', f'Largest emitters, {E["co2_last_year"]}', source_line(E, f"{E['co2_rows']} CO2 rows from {E['first_year']}, {E['edgar_rows']} EDGAR rows to {E['edgar_last_year']}."), chart, tbl, take)}
<p>{e(E['not'])}</p>
<p><a href="atlas.html">Back to the Atlas →</a></p>
</section>"""
        return layout("emissions", "Greenhouse Gas Emissions by Country · MacroEconomics",
                      f"Territorial fossil CO2 and non-CO2 greenhouse gases by country since {E['first_year']}, from the Global Carbon Budget and EDGAR (CC-BY-4.0).",
                      body, crumb="Emissions")

    def page_internet():
        take = (f"World internet use reached {I['world_last']['pct']:.1f}% in {I['world_last']['year']}. "
                f"The highest country figure is {I['highest'][0]} at {I['highest'][1]:.1f}%; the lowest is "
                f"{I['lowest'][0]} at {I['lowest'][1]:.1f}%.")
        chart = bars([(d["year"], d["pct"]) for d in I["world_series"]],
                     "World internet users as a share of population, percent", lambda v: f"{v:.1f}%")
        tbl = table(["Country", "Internet users, %"], [[e(n), f"{v:.1f}"] for n, v in I["latest"][-20:][::-1]], num_cols=(1,))
        body = f"""{head('Internet', 'Internet use by country and world', 'the share of people using the internet, from ITU figures compiled through the World Bank, plus world and regional aggregates.')}
<section class="section wrap">
{frame('internet', 'World internet users, % of population', source_line(I, f"{I['adoption_rows']} country-year rows, {I['latest_rows']} latest rows and {I['regions_rows']} aggregate rows."), chart, tbl, take)}
<p>{e(I['not'])}</p>
<p><a href="atlas.html">Back to the Atlas →</a></p>
</section>"""
        return layout("internet", "Internet Users by Country · MacroEconomics",
                      f"Internet users as a share of population by country since {I['first_year']} and world aggregates to {I['world_last']['year']} (ITU Website Terms of Use).",
                      body, crumb="Internet users")

    def page_hdi():
        take = (f"In {HDI['last_year']}, {HDI['highest'][0]} had the highest HDI at {HDI['highest'][1]:.3f} and "
                f"{HDI['lowest'][0]} the lowest at {HDI['lowest'][1]:.3f}. "
                f"{HDI['groups']['Very High']} of {HDI['country_rows']} entities are in the Very High group.")
        chart = bars([(n, v) for n, v in HDI["latest"][-12:]], "The twelve highest Human Development Index values", lambda v: f"{v:.3f}")
        tbl = table(["Group", "Entities"], [[e(k), str(v)] for k, v in sorted(HDI["groups"].items())], num_cols=(1,))
        body = f"""{head('Human development', f"{len(HDI['indicators'])} indices across {HDI['country_rows']} entities", 'the Human Development Index and its companion indices from the UNDP Human Development Report, since 1990.')}
<section class="section wrap">
{frame('hdi', f'Latest HDI values, {HDI["last_year"]}', source_line(HDI, f"{HDI['rows']} long-format rows, {HDI['hdi_rows']} HDI country rows and {HDI['country_rows']} country metadata rows."), chart, tbl, take)}
<p>{e(HDI['not'])}</p>
<p><a href="atlas.html">Back to the Atlas →</a></p>
</section>"""
        return layout("hdi", "Human Development Index · MacroEconomics",
                      f"The UNDP Human Development Index and its components since {HDI['first_year']}, with group counts (CC-BY-3.0).",
                      body, crumb="Human Development Index")

    return {"atlas": page_atlas, "datasets": page_datasets, "gambling": page_gambling,
            "hours": page_hours, "emissions": page_emissions, "internet": page_internet, "hdi": page_hdi}
