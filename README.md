# MacroEconomics

Open economic datasets, charted with their sources, licences and methods.

Live at https://macroeconomics.shadw.app/ once deployed.

## What is here

| Page | Data | Shows |
|---|---|---|
| Home | oil reserves | the ten largest proved reserves by the US EIA, with OPEC's and BP's counts as ticks; they disagree on Canada by a factor of 38 |
| Oil | `oil.json` | reserves for 41 countries by three counts, and production for the ten largest producers (September 2023) |
| Inflation | `inflation.json` | what 100 units of money from 1960 buys each year in four countries, and yearly inflation for 18 World Bank rows |
| Ports | `ports.json` | the Container Port Performance Index 2021, two ranking methods side by side, 287 ports |
| CFA franc | `cfa_franc.json` | the euro peg, the two zones and 14 countries, history, criticisms and the case made for it, with a French summary |
| Funding public goods | `funding.json` | a quadratic funding calculator, the rule (corrected), and nine other funding mechanisms |
| Crypto strategies | `funding.json` | eight strategies, each beside how it loses; not advice |
| Market returns | `market_returns.json` | 99 annual US market returns from 1927 to 2025, the mean, the best and worst years, and the compounded dollar |
| Gold | `gold_prices.json` | 192 annual gold prices from 1833 to 2025 in nominal US dollars per troy ounce |
| Atlas | `atlas_index.json` | every page grouped and searchable, and the map from each dataset to the page that charts it |
| Data files | — | the cleaned JSON behind every chart, grouped by section |
| Gambling revenue | `atlas_gambling.json` | US operator win by state and vertical since 2018 |
| Hours worked | `atlas_hours.json` | annual hours per worker in 45 countries, OECD average since 1970 |
| Emissions | `atlas_emissions.json` | territorial fossil CO2 and EDGAR non-CO2 gases |
| Internet users | `atlas_internet.json` | internet use as a share of population, by country and world |
| HDI | `atlas_hdi.json` | UNDP Human Development Index and its companion indices since 1990 |
| About the data | `repairs.json`, `macro_repairs.json` | every source, gap and repair |
| Explorer | `macro_countries.json` | any of 216 countries, or two side by side: GDP, GDP per person, population, inflation, CO2 per person |
| Economies | `macro_countries.json` | the 15 largest economies, shares of world GDP since 1960, rank movers, GDP per person |
| People | `macro_countries.json` | the most populous countries, regional shares since 1960, shrinking and fast-growing countries |
| Prices | `macro_countries.json`, `macro_markets.json` | inflation in every country, worst years on record, world inflation, US prices since 1913 |
| Markets | `macro_markets.json` | Brent and WTI since 1987, gold since 1833, the S&P 500 and P/E10 since 1871, Henry Hub gas, each in today's dollars too |
| Money | `macro_markets.json` | 22 currencies against the US dollar since 2000 |
| Jobs | `macro_markets.json` | US unemployment and participation since 1941 |
| Climate | `macro_countries.json`, `macro_markets.json` | global fossil CO2 since 1750, Mauna Loa CO2, emissions against income, largest and per-person emitters |
| More data | `macro_world.json` | the hub for the seven pages below, with the 25 World Bank indicators and who compiles each |
| Growth | `macro_world.json` | world real GDP growth since 1961, fastest and slowest growers 2000 to 2019, GDP per person at purchasing power |
| Trade | `macro_world.json` | trade as a share of GDP since 1970, the most open economies, current-account surpluses and deficits, foreign direct investment |
| Government | `macro_world.json` | military spending since 1960, tax revenue, tax against income, central government debt |
| Living standards | `macro_world.json` | life expectancy, child mortality, fertility, internet, electricity, Gini inequality, poverty |
| Work | `macro_world.json` | unemployment, youth unemployment, women's and men's participation, sector shares, farming against income |
| Rates | `macro_world.json` | the US 10-year yield since 1953, the real yield, US house prices before and after inflation |
| Warming | `macro_world.json` | NASA's temperature anomaly since 1880, decade averages, sea level since 1880 |

## The data

The inherited files are kept unchanged in `_src/raw/`. Three of them could not be parsed: `OilReserves.json` and `WBInflationDataHistoric.json` were malformed, and `HistoricInflationDataSchema.json` is empty. `_src/clean.py` repairs them into `_src/data/*.json` and writes every repair to `_src/data/repairs.json`. It never fills a gap: missing years stay missing, unitless values are dropped and listed. The inherited formula for quadratic funding was wrong and is corrected (Buterin, Hitzig and Weyl, 2019). `PricePrediction.py` fits a straight line to a CSV that is not in the repo; it is kept in `_src/raw/` and not published.

The inflation file holds only the World Bank's rows from Aruba to Bangladesh, and the ports file 287 of the 370 ranked ports. Completing them needs a fresh download from the World Bank.

The repository before the 2026-12-07 comparison expansion is on `legacy-2026-12-07-3` (earlier states: `legacy-2026-12-07-2`, `legacy-2026-12-07`, `legacy-2026-10-30`).

The wider-economy pages use open datasets from the World Bank, US EIA, BLS, NOAA, the Federal Reserve, Robert Shiller, the Global Carbon Project and Our World in Data (via the Open Knowledge Foundation's `datasets` repositories). `_src/fetch_macro.py` downloads them unchanged into `_src/raw/macro/` (the 7.6 MB daily exchange-rate file is not committed; rerun the fetch to get it), and `_src/clean_macro.py` writes `_src/data/macro_countries.json` and `macro_markets.json`. It never fills a gap; every repair is on the About the data page. Each source keeps its own licence (CC-BY-4.0 or PDDL).

The second wave uses 25 World Bank World Development Indicators through the public API (CC-BY-4.0; each indicator's own metadata, including the organisation that compiles it, is kept in `_src/raw/world/indicators.json`), plus four Open Knowledge Foundation datasets: US 10-year Treasury yields and Case-Shiller house prices (FRED), NASA GISTEMP temperature and the EPA's sea level (PDDL). `_src/fetch_world.py` downloads them (only empty observations and unused columns are dropped); `_src/clean_world.py` writes `_src/data/macro_world.json` and lists every decision in `macro_world_repairs.json`. No value is edited. Years in which fewer than 90% of the usual reporting countries have a figure are left out of world and group lines, because those aggregates are computed from the early reporters and can jump (world trade reads 56.7% of GDP in 2024 and 68.5% in 2025 with 138 countries instead of about 180).

### Market returns and gold (2026-12-07)

Two more Open Knowledge Foundation dataset repositories were added unchanged:
[us-market-returns](https://github.com/datasets/us-market-returns) and
[gold-prices](https://github.com/datasets/gold-prices). `_src/fetch_market.py` downloads the five
CSVs and both `datapackage.json` files into `_src/raw/macro/`; `_src/clean_market.py` computes
`_src/data/market_returns.json` and `_src/data/gold_prices.json` from them. No value is filled or
edited. `_src/market_pages.py` builds the two pages using the same layout and chart frame as the
rest of the site.

The licences differ and are stated on each page and on the About page of the Next edition:

- US market returns: **no licence stated** in `datapackage.json`; copyright Eugene F. Fama and
  Kenneth R. French, published openly by the Kenneth R. French Data Library, which asks to be cited.
- Gold prices: **Open Data Commons Public Domain Dedication and License (ODC-PDDL-1.0)**, from the
  World Bank Commodity Markets Pink Sheet and the Timothy Green historical price table.

Both series are in nominal US units: neither is inflation-adjusted. `_src/check_figures.py`
recomputes every headline figure from the raw CSVs, not from the cleaned JSON.

### Five atlas datasets and the page index

`_src/fetch_atlas.py` downloads five more dataset repositories unchanged into `_src/raw/atlas/`;
`_src/clean_atlas.py` computes `atlas_*.json` and `atlas_index.json` from the CSVs, and
`_src/atlas_pages.py` builds five topic pages plus the two index pages. No value is filled or
edited. Each page states its own source and licence, and what the figure is not:

| Dataset | Licence | Source |
|---|---|---|
| us-gambling-revenue | PDDL-1.0 | US state gaming agencies |
| hours-worked-by-country | OECD Terms of Use | OECD Data Explorer |
| ghg-emissions-by-country | CC-BY-4.0 | Global Carbon Budget 2026 and EDGAR |
| internet-users-by-country | ITU Website Terms of Use | ITU via the World Bank WDI API |
| human-development-index | CC-BY-3.0 | UNDP Human Development Report Office |

`atlas.html` is the index: all 33 pages grouped into six sections, a live filter, and a table
linking each dataset to its cleaned JSON, licence, raw files and page. `datasets.html` lists the
committed JSON data files. Every page's navigation now has an Atlas link and a third group for
the five new datasets, so the site can be reached from anywhere.

### The comparison viewer and three more datasets

`compare.html` is the comprehensive viewer. It reads **one** long-format file,
`data/compare.json`, built by `_src/clean_compare.py` from the cleaned data and
raw CSVs: **42 indicators for 217 entities**, each with its own source and
licence. Add any countries (up to eight), choose two indicators to plot against
each other, or one to follow over time; the catalogue at `indicators.html` lists
every indicator with its unit, coverage, source dataset and licence. A year with
no figure is a gap, never an estimate. The viewer draws its SVG in the browser
and has a no-JavaScript fallback to the JSON and the catalogue.

Three more dataset repositories were fetched unchanged into `_src/raw/compare/`
by `_src/fetch_compare.py`, and `_src/compare_pages.py` builds their pages:

| Dataset | Licence | What is here |
|---|---|---|
| employment-us | odc-pddl | BLS AAT1: 86 annual rows, 1941–2025 |
| extreme-poverty | CC-BY-4.0 | World Bank PIP: 1,380 aggregate rows, 7,764 country-survey rows from 172 countries |
| energy-and-commodities | three sub-datasets: other (BP), ODC-PDDL, odc-pddl | BP world energy, Stooq precious metals, US EIA historical primary energy |

The energy repository is an umbrella: each of its three sub-datasets keeps its
own datapackage and licence, so they are listed separately rather than merged.
The Atlas index now holds eight dataset entries, and its page count tracks the
number of built pages (checked by `check_figures.py`).

## Building

```bash
python _src/fetch_macro.py   # only to refresh the macro data; needs network
python _src/clean.py
python _src/fetch_world.py   # only to refresh the second wave; needs network
python _src/clean_macro.py
python _src/clean_world.py
python _src/clean_market.py
python _src/clean_atlas.py
python _src/clean_compare.py
python _src/build.py
python _src/check_figures.py
```

`_src/fetch_market.py` re-downloads the two market datasets. The 7.6 MB `fx_daily.csv` is ignored by
git; `python _src/fetch_macro.py` or a direct download from `datasets/exchange-rates` restores it
before `clean_macro.py` can run.

`build.py` (Python 3, standard library only) writes the pages (39 at present), sitemap, `robots.txt`, `llms.txt`, atlas filter script, comparison viewer and favicon into `site/`, draws every chart as inline SVG from the data, and fails on a broken link, a missing `#anchor`, a duplicate id or invalid JSON-LD. `_src/check_figures.py` recomputes every figure the pages print and compares it with the built HTML (130 checks, all from raw CSVs). `_src/og_card.py` (needs Pillow) draws the social card.

### Next.js edition

`web/` is a Next.js App Router generator, not part of the deployed root. It reads copies of the two
cleaned JSON files in `web/data/`, builds with `output: "export"` and `images.unoptimized`, and
exports to `site/next/`, which is committed so the host needs no build step:

```bash
cd web
npm install
npm run build
# copy out/ to ../site/next/, then copy favicon.svg into each page folder
```

Its twelve pages — Home, Atlas, Compare, five atlas datasets (`/atlas/<slug>/`),
Market returns, Gold and Sources & method — use the same numbers as the static
pages. `web/data/` holds copies of the cleaned JSON; `web/public/compare.json`
feeds the interactive comparison view. The favicon is linked relatively on every
page. The static home links to it at `next/`.

## Deploying

Static. Root `vercel.json` (`outputDirectory: site`) and `site/vercel.json` (`outputDirectory: .`) deploy it with the Root Directory blank or set to `site`, on Vercel or Shadw. There are no framework markers at the root.

`DESIGN-LOG.md` and `panel/` record the design run that produced the site.

## License

Working rules for agents are in [CLAUDE.md](CLAUDE.md).

MIT. See [LICENSE](LICENSE) and [CONTRIBUTING.md](CONTRIBUTING.md).
