"""The comprehensive comparison viewer, its indicator catalogue, and the three
new dataset pages. Imported by build.py through make(B)."""
import json
import pathlib

SRC = pathlib.Path(__file__).resolve().parent
C = json.loads((SRC / "data" / "compare.json").read_text(encoding="utf-8"))
RAW = SRC / "raw" / "compare"

def pkg(name):
    return json.loads((RAW / name).read_text(encoding="utf-8"))


def make(B):
    layout, frame, table, e = B.layout, B.frame, B.table, B.e

    def head(kicker, h1, plain, warn=""):
        return (f'<header class="page-head wrap"><p class="kicker">{kicker}</p><h1>{h1}</h1>'
                f'<p class="plain"><strong>In plain words:</strong> {plain}</p>'
                + (f'<p class="warn"><strong>What this is not:</strong> {warn}</p>' if warn else "") + '</header>')

    def page_compare():
        plain = ("one long-format file holds " + str(len(C["indicators"])) + " indicators for "
                 + str(len(C["entities"])) + " entities. Add entities, choose two indicators to plot "
                 "against each other, or one to follow over time.")
        warn = ("every figure comes from a source file; a year with no figure is a gap, never an "
                "estimate. Indicators are measured in different units and years, so the scatter "
                "uses each entity's own latest year.")
        head_html = head('Compare', 'Compare any countries, any indicators', plain, warn)
        body = f"""{head_html}
<section class="section wrap" id="compare-viewer">
  <div class="cv-controls">
    <div class="field"><label for="cv-pick">Add an entity</label>
      <input id="cv-pick" list="cv-entities" type="text" placeholder="Type a country name" autocomplete="off">
      <datalist id="cv-entities"></datalist>
      <button type="button" class="btn" id="cv-add">Add</button></div>
    <div class="field"><label for="cv-mode">View</label>
      <select id="cv-mode"><option value="scatter">Two indicators against each other</option><option value="timeline">One indicator over time</option></select></div>
    <div class="field"><label for="cv-x">Indicator X</label><select id="cv-x"></select></div>
    <div class="field" id="cv-y-wrap"><label for="cv-y">Indicator Y</label><select id="cv-y"></select></div>
  </div>
  <ul class="cv-chips" id="cv-list" aria-label="Selected entities"></ul>
  <p class="source" id="cv-status" role="status" aria-live="polite">Loading data…</p>
  <div class="chart" id="cv-chart"></div>
  <details class="twin"><summary>Show the numbers as a table</summary>
    <div class="table-wrap" role="region" aria-label="Comparison values" tabindex="0"><table id="cv-table"></table></div>
  </details>
  <p class="source">Data: <a href="data/compare.json">compare.json</a>, built by <code>_src/clean_compare.py</code>. Every indicator keeps its own source and licence, listed in <a href="indicators.html">the indicator catalogue</a>.</p>
  <noscript><p class="warn">The viewer draws its charts in the browser. Without JavaScript, the numbers are in <a href="data/compare.json">compare.json</a> and in the <a href="indicators.html">catalogue</a>.</p></noscript>
</section>"""
        return layout("compare", "Compare Countries and Indicators · MacroEconomics",
                      f"Compare {len(C['entities'])} entities across {len(C['indicators'])} indicators from every dataset on the site, with sources and licences stated.",
                      body, crumb="Compare", scripts='<script src="js/compare.js" defer></script>')

    def page_indicators():
        rows = [[f'<a href="{e(m["page"])}">{e(m["label"])}</a>', e(m["unit"] or "—"), str(m["entities"]),
                 str(m["observations"]), e(m["dataset"]), e(m["licence"])] for m in C["indicators"]]
        tbl = table(["Indicator", "Unit", "Entities", "Observations", "Dataset", "Licence"],
                    rows, num_cols=(2, 3))
        groups = {}
        for m in C["indicators"]:
            groups.setdefault(m["licence"], []).append(m)
        body = f"""{head('Indicators', f'{len(C["indicators"])} indicators, from every dataset', 'the full list behind the comparison viewer: what each measures, how many entities and observations it has, and which source and licence it carries.')}
<section class="section wrap">
  {frame('indicators', 'Indicator catalogue', 'Sources and licences are read from compare.json, which is computed from the raw CSVs and cleaned data by _src/clean_compare.py.', '', tbl)}
  <p>By licence: {', '.join(f'{e(k)} ({len(v)})' for k, v in sorted(groups.items()))}.</p>
  <p><a href="compare.html">Open the comparison viewer →</a> · <a href="atlas.html">The Atlas →</a></p>
</section>"""
        return layout("indicators", "Indicator Catalogue · MacroEconomics",
                      f"Every one of the {len(C['indicators'])} indicators in the comparison viewer, with its unit, coverage, source dataset and licence.",
                      body, crumb="Indicators")

    def page_employment():
        import csv
        emp = list(csv.DictReader((RAW / "employment-us-aat1.csv").open(encoding="utf-8")))
        vals = [(float(r["unemployed_percent"]), int(r["year"])) for r in emp if r["unemployed_percent"]]
        peak, low = max(vals), min(vals)
        last = emp[-1]
        take = (f"The series covers {len(emp)} years, {emp[0]['year']} to {last['year']}. "
                f"Unemployment peaked at {peak[0]:.1f}% in {peak[1]} and fell to {low[0]:.1f}% in {low[1]}; "
                f"the latest figure is {float(last['unemployed_percent']):.1f}% in {last['year']}.")
        chart = B.hbars([{"label": str(r["year"]), "value": float(r["unemployed_percent"])}
                         for r in emp[-16:] if r["unemployed_percent"]], "label", "value",
                        lambda v: f"{v:.1f}%", aria="US unemployment rate, latest sixteen years")
        tbl = table(["Year", "Population (k)", "Labour force (k)", "Employed (k)", "Unemployed (%)"],
                    [[r["year"], r["population"], r["labor_force"], r["employed_total"], r["unemployed_percent"]]
                     for r in emp[-20:]], num_cols=(1, 2, 3, 4))
        body = f"""{head('US employment', 'US employment and unemployment since 1941', 'the annual AAT1 table from the US Bureau of Labor Statistics: population, labour force, employment and unemployment, in thousands of people.')}
<section class="section wrap">
{frame('employment', 'Unemployment rate, latest sixteen years', 'US Bureau of Labor Statistics AAT1 via datasets/employment-us. Licence: ODC-PDDL (odc-pddl). Annual national estimates, not seasonally adjusted monthly figures and not state-level data.', chart, tbl, take)}
<p><a href="compare.html">Compare this with other indicators →</a> · <a href="atlas.html">The Atlas →</a></p>
</section>"""
        return layout("employment", "US Employment since 1941 · MacroEconomics",
                      f"US population, labour force, employment and unemployment from {emp[0]['year']} to {last['year']}, from the BLS AAT1 table (ODC-PDDL).",
                      body, crumb="US employment")

    def page_poverty():
        import csv
        agg = list(csv.DictReader((RAW / "extreme-poverty-aggregates.csv").open(encoding="utf-8")))
        sur = list(csv.DictReader((RAW / "extreme-poverty-country-surveys.csv").open(encoding="utf-8")))
        w = [r for r in agg if r["region_code"] == "WLD" and r["poverty_line"] == "3" and r["headcount_ratio"]]
        first, last = w[0], w[-1]
        countries = len(set(r["country_code"] for r in sur))
        take = (f"At the $3 a day line, the world headcount ratio fell from {float(first['headcount_ratio']) * 100:.1f}% "
                f"in {first['year']} to {float(last['headcount_ratio']) * 100:.1f}% in {last['year']}. "
                f"The survey file holds {len(sur):,} rows from {countries} countries.")
        chart = B.hbars([{"label": str(r["year"]), "value": float(r["headcount_ratio"]) * 100}
                         for r in w[::max(1, len(w) // 12)]], "label", "value",
                        lambda v: f"{v:.1f}%", aria="World extreme poverty headcount ratio at $3 a day")
        tbl = table(["Year", "Headcount ratio %", "People in poverty", "Poverty line"],
                    [[r["year"], f"{float(r['headcount_ratio']) * 100:.2f}", f"{int(float(r['pop_in_poverty'])):,}", f"${r['poverty_line']}"]
                     for r in w[-12:]], num_cols=(1, 2))
        body = f"""{head('Extreme poverty', 'Extreme poverty, by country and for the world', 'the share of people below a poverty line, from the World Bank Poverty and Inequality Platform: world aggregates and country surveys.')}
<section class="section wrap">
{frame('poverty', 'World headcount ratio at $3 a day', 'World Bank Poverty and Inequality Platform (September 2026 update, 2021 PPPs) via datasets/extreme-poverty. Licence: CC-BY-4.0. Different poverty lines ($3, $4.20, $8.30 a day) are not comparable with each other; surveys are not annual and the latest year differs by country.', chart, tbl, take)}
<p><a href="compare.html">Compare poverty with other indicators →</a> · <a href="atlas.html">The Atlas →</a></p>
</section>"""
        return layout("poverty", "Extreme Poverty · MacroEconomics",
                      f"World and country extreme poverty from {first['year']} to {last['year']} at the $3 a day line, from the World Bank PIP (CC-BY-4.0).",
                      body, crumb="Extreme poverty")

    def page_energy():
        import csv
        def rd(n):
            return list(csv.DictReader((RAW / n).open(encoding="utf-8")))
        oil = rd("energy-bp-oil-consumption.csv")
        silver = rd("energy-metals-silver.csv")
        us = rd("energy-us-primary-energy-by-source.csv")
        prices = {n: len(rd("energy-bp-" + n)) for n in
                  ("coal-prices.csv", "gas-prices.csv", "oil-spot-prices.csv")}
        last_silver = next(r for r in reversed(silver) if r["price"])
        take = (f"The BP files hold {len(oil):,} oil-consumption rows through 2019. Silver rose from "
                f"${float(silver[0]['price']):.2f} an ounce in {silver[0]['date'][:7]} to "
                f"${float(last_silver['price']):.3f} in {last_silver['date'][:7]}. "
                f"US primary energy by source covers {len(us)} years, {us[0]['year']} to {us[-1]['year']}.")
        chart = B.hbars([{"label": str(r["year"]), "value": float(r["total_quad_btu"])}
                         for r in us if r["total_quad_btu"]], "label", "value",
                        lambda v: f"{v:.2f} quads", aria="US primary energy consumption by source, quadrillion Btu")
        tbl = table(["Sub-dataset", "Files", "Licence", "Rows"],
                    [["BP Statistical Review of World Energy", "7", "other (BP)",
                      f"{len(oil):,} oil rows; {sum(prices.values())} price rows"],
                     ["Precious metals prices", "3", "ODC-PDDL", "silver, platinum, palladium monthly"],
                     ["US primary energy consumption", "2", "odc-pddl", f"{len(us)} years of by-source totals"]],
                    num_cols=(3,))
        body = f"""{head('Energy and commodities', 'Three energy and commodity collections', 'the umbrella repository holds BP world energy, precious-metals prices and the long US energy history. Each keeps its own source and licence, so they are listed separately rather than merged.')}
<section class="section wrap">
{frame('energy', 'US primary energy by source, quadrillion Btu', 'Sources: BP Statistical Review of World Energy 2020 (licence: other), Stooq monthly metal prices (ODC-PDDL), and the US EIA historical energy tables (odc-pddl). Consumption figures are territorial; metal prices are nominal US dollars per troy ounce; the three collections are not adjusted to a common unit.', chart, tbl, take)}
<p><a href="compare.html">Compare BP energy indicators with others →</a> · <a href="atlas.html">The Atlas →</a></p>
</section>"""
        return layout("energy", "Energy and Commodities · MacroEconomics",
                      "BP world energy, precious-metals prices and the US primary energy history, with each sub-dataset's source and licence stated.",
                      body, crumb="Energy and commodities")

    return {"compare": page_compare, "indicators": page_indicators,
            "employment": page_employment, "poverty": page_poverty, "energy": page_energy}
