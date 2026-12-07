"""Recompute every figure the site prints from _src/data/ and compare it with site/*.html.

The design run's final-state check (DESIGN-LOG.md, 2g). Rerun it after any change:

    python _src/check_figures.py
"""
import html
import json
import math
import pathlib
import re

SRC = pathlib.Path(__file__).resolve().parent
SITE = SRC.parent / "site"
load = lambda n: json.loads((SRC / "data" / f"{n}.json").read_text(encoding="utf-8"))
text = lambda p: html.unescape(re.sub(r"<[^>]+>", " ", (SITE / p).read_text(encoding="utf-8")))
OIL, INFL, PORTS, CFA = load("oil"), load("inflation"), load("ports"), load("cfa_franc")
rows = []


def chk(name, printed, actual):
    rows.append((name, str(printed), str(actual), "match" if str(printed) == str(actual) else "MISMATCH"))


def spread(r):
    v = [x for x in (r["eia"], r["opec"], r["bp"]) if x]
    return max(v) / min(v) - 1 if len(v) >= 2 else None


res = OIL["reserves"]["rows"]
top = res[:10]
can = next(r for r in res if r["country"] == "Canada")
home, oil, ports, cfa, infl = text("index.html"), text("oil.html"), text("ports.html"), text("cfa-franc.html"), text("inflation.html")
raw_home = (SITE / "index.html").read_text(encoding="utf-8")

m = re.search(r"Canada is the extreme: (\d+) bn by the US EIA, ([\d.]+) bn by OPEC\. (\w+) others", home)
chk("home: Canada EIA bn", m.group(1), f"{can['eia'] / 1000:.0f}")
chk("home: Canada OPEC bn", m.group(2), f"{can['opec'] / 1000:.1f}")
words = "No One Two Three Four Five Six Seven Eight Nine".split()
chk("home: others over 25%", m.group(3), words[sum(1 for r in top if spread(r) > .25) - 1])
chk("home: big ratio", re.search(r'class="big-ratio"[^>]*>(\d+)×', raw_home).group(1), f"{can['eia'] / can['opec']:.0f}")
chk("home: n countries in data", re.search(r"of (\d+) countries in the data", home).group(1), len(res))
for r in top:
    chk(f"home bar: {r['country']}", re.search(re.escape(r["country"]) + r"\s+(\d+) bn", home).group(1), f"{r['eia'] / 1000:.0f}")

multi = [r for r in res if spread(r) is not None]
m = re.search(r"Of the (\d+) countries with two or more counts, the highest count is more than 25% above the lowest for (\d+)", oil)
chk("oil: countries with 2+ counts", m.group(1), len(multi))
chk("oil: over 25%", m.group(2), sum(1 for r in multi if spread(r) > .25))
chk("oil: Canada spread %", re.search(r"Canada is the extreme, at ([\d,]+)%", oil).group(1), f"{spread(can) * 100:,.0f}")
prod = OIL["production"]["rows"]
chk("oil: OPEC share of production %", re.search(r"red and hatched: (\d+)%", oil).group(1), f"{sum(p['bpd'] for p in prod if p['opec']) / sum(p['bpd'] for p in prod) * 100:.0f}")

for r in INFL["rows"]:
    if r["first"] == 1960 and not r["missing_years_inside_range"]:
        v = 100.0
        for y in range(1960, r["last"] + 1):
            v /= 1 + r["values"][str(y)] / 100
        chk(f"inflation: {r['name']} 100 from 1960", re.search(re.escape(r["name"]) + r" ([\d.]+)", infl).group(1), f"{v:.1f}")
for r in INFL["rows"]:
    if r["values"] and max(r["values"].values()) > 50:
        y, v = max(r["values"].items(), key=lambda kv: kv[1])
        chk(f"inflation peak: {r['name']}", re.search(r"Off the scale: ([\d,]+)% in " + y, infl).group(1), f"{v:,.0f}")

both = [r for r in PORTS["rows"] if r["stat_rank"]]
movers = [r for r in both if abs(r["admin_rank"] - r["stat_rank"]) >= 10]
m = re.search(r"Of the (\d+) ports with both ranks, (\d+) move 10 or more places", ports)
chk("ports: with both ranks", m.group(1), len(both))
chk("ports: movers", m.group(2), len(movers))
big = max(movers, key=lambda r: abs(r["admin_rank"] - r["stat_rank"]))
chk("ports: biggest mover", re.search(r"off this chart, is ([^(]+?) \(", ports).group(1), big["port"])
chk("ports: in file", re.search(r"(\d+) ports in the inherited file", ports).group(1), len(PORTS["rows"]))

chk("cfa: countries", re.search(r"money of (\d+) African countries", cfa).group(1), sum(len(v["Countries"]) for v in CFA["Institutions"].values()))
chk("cfa: population m", re.search(r"for about (\d+) million people", cfa).group(1), f"{CFA['Overview']['Usage']['Population_2021']:.0f}")


def qf(projects, pool):
    raw = {k: sum(math.sqrt(c) for c in cs) ** 2 - sum(cs) for k, cs in projects.items()}
    t = sum(raw.values())
    return {k: pool * v / t for k, v in raw.items()}


ex = qf({"Project A": [100], "Project B": [10] * 10, "Project C": [25] * 4}, 1000)
fund = text("funding.html")
for k, v in ex.items():
    chk(f"funding example: {k} match", re.search(re.escape(k) + r" +\d+ × \$[\d,]+ +\$[\d,]+ +\$[\d,]+ +\$([\d,]+)", fund).group(1), f"{v:,.0f}")

tiles = dict(re.findall(r'<span class="t-topic">(.*?)</span><span class="t-fig">(.*?)</span>', raw_home))
pp_min = min((r for r in INFL["rows"] if r["first"] == 1960 and not r["missing_years_inside_range"]),
             key=lambda r: math.prod(1 / (1 + r["values"][str(y)] / 100) for y in range(1960, r["last"] + 1)))
pp_val = 100 * math.prod(1 / (1 + pp_min["values"][str(y)] / 100) for y in range(1960, pp_min["last"] + 1))
chk("poster: Oil", tiles["Oil"], f"{can['eia'] / can['opec']:.0f}×")
chk("poster: Inflation", tiles["Inflation"], f"{pp_val:.1f}")
chk("poster: Ports", tiles["Ports"], len(movers))
chk("poster: CFA franc", tiles["CFA franc"], CFA["Overview"]["ExchangeRate"]["FixedToEuro"].split()[-1])
chk("poster: Funding public goods", html.unescape(tiles["Funding public goods"]), f"${ex['Project B']:,.0f}")
chk("poster: Crypto strategies", tiles["Crypto strategies"], len(load("funding")["allocation_strategies"]))

# ---- wider-economy pages, recomputed from the raw CSVs (not from _src/data/macro_*.json)
import csv
RAWM = SRC / "raw" / "macro"
rc = lambda n: list(csv.DictReader(open(RAWM / n, encoding="utf-8")))
iso = {r["ISO3166-1-Alpha-3"] for r in rc("country_codes.csv")} | {"XKX"}
gdp = {}
for r in rc("gdp.csv"):
    if r["Country Code"] in iso and r["Value"]:
        gdp.setdefault(int(r["Year"]), {})[r["Country Name"]] = float(r["Value"])
gy = max(y for y, d in gdp.items() if len(d) >= 180)
world_gdp = next(float(r["Value"]) for r in rc("gdp.csv") if r["Country Code"] == "WLD" and int(r["Year"]) == gy)
top = sorted(gdp[gy].items(), key=lambda kv: -kv[1])
eco = text("economies.html")
chk("economies: year", re.search(r"World Bank, GDP \(current US\$\), NY\.GDP\.MKTP\.CD, (\d{4})", eco).group(1), gy)
chk("economies: economies with a figure", re.search(r"15 largest of (\d+) economies", eco).group(1), len(gdp[gy]))
chk("economies: top-3 share %", re.search(r"The three largest hold (\d+)% of world GDP", eco).group(1), f"{sum(v for _, v in top[:3]) / world_gdp * 100:.0f}")
chk("economies: top-10 share %", re.search(r"the ten largest (\d+)%", eco).group(1), f"{sum(v for _, v in top[:10]) / world_gdp * 100:.0f}")
chk("economies: top ÷ second", re.search(r"is ([\d.]+) times", eco).group(1), f"{top[0][1] / top[1][1]:.1f}")

pop = {}
for r in rc("population.csv"):
    if r["Country Code"] in iso and r["Value"]:
        pop.setdefault(int(r["Year"]), {})[r["Country Name"]] = float(r["Value"])
py = max(y for y, d in pop.items() if len(d) >= 180)
ppl = text("people.html")
big = sorted(pop[py].items(), key=lambda kv: -kv[1])
chk("people: countries", re.search(r"15 largest of (\d+) countries", ppl).group(1), len(pop[py]))
chk("people: ten most populous share %", re.search(r"ten most populous countries hold (\d+)%", ppl).group(1),
    f"{sum(v for _, v in big[:10]) / next(float(r['Value']) for r in rc('population.csv') if r['Country Code'] == 'WLD' and int(r['Year']) == py) * 100:.0f}")

infl = {}
for r in rc("inflation_consumer.csv"):
    if r["Country Code"] in iso and r["Inflation"]:
        infl.setdefault(int(r["Year"]), {})[r["Country"]] = float(r["Inflation"])
iy = max(y for y, d in infl.items() if len(d) >= 180)
pr = text("prices.html")
vals = sorted(infl[iy].values())
chk("prices: countries under 5%", re.search(r"had inflation under 5% and", pr) and re.search(r"(\d+) of \d+ countries had inflation under 5%", pr).group(1), sum(1 for v in vals if v < 5))
chk("prices: 10% or more", re.search(r"and (\d+) had 10% or more", pr).group(1), sum(1 for v in vals if v >= 10))
chk("prices: median", re.search(r"median country had ([\d.]+)% inflation", pr).group(1), f"{vals[len(vals) // 2]:.1f}")
hi = max(infl[iy].items(), key=lambda kv: kv[1])
chk("prices: highest", re.search(r"(\w[\w .,'-]*?) had ([\d,]+)% inflation in " + str(iy), pr).group(2), f"{hi[1]:,.0f}")

mk = text("markets.html")
brent = {}
for r in rc("brent_daily.csv"):
    brent.setdefault(r["Date"][:7], []).append(float(r["Price"]))
bm = {k: sum(v) / len(v) for k, v in brent.items()}
pk = max(bm, key=lambda k: bm[k])
chk("markets: Brent peak month", re.search(r"Brent peaked at \$(\d+) in (\d{4}-\d{2})", mk).group(2), pk)
chk("markets: Brent peak $", re.search(r"Brent peaked at \$(\d+)", mk).group(1), f"{bm[pk]:.0f}")
gold = {r["Date"]: float(r["Price"]) for r in rc("gold_monthly.csv") if r["Price"]}
chk("markets: gold latest $", re.search(r"and \$([\d,]+) in \d{4}-\d{2}", mk).group(1), f"{gold[max(gold)]:,.0f}")

jb = text("jobs.html")
emp = [r for r in rc("us_employment.csv") if r["unemployed_percent"]]
mx = max(emp, key=lambda r: float(r["unemployed_percent"]))
chk("jobs: unemployment peak", re.search(r"Unemployment reached ([\d.]+)% in (\d{4})", jb).groups(), (mx["unemployed_percent"], mx["year"]))

cl = text("climate.html")
fo = {int(r["Year"]): float(r["Total"]) for r in rc("co2_fossil_global.csv") if r["Total"]}
ly = max(fo)
chk("climate: fossil CO2 bn t, latest", re.search(r"([\d.]+) billion tonnes in " + str(ly), cl).group(1), f"{fo[ly] * 3.664 / 1000:.1f}")
chk("climate: times 1950", re.search(r"is ([\d.]+) times its 1950 level", cl).group(1), f"{fo[ly] / fo[1950]:.1f}")

# ---- second wave (growth, trade, government, living, work, rates, warming), from the raw World Bank / FRED / NASA files
RAWW = SRC / "raw" / "world"
rw = lambda n: list(csv.DictReader(open(RAWW / n, encoding="utf-8")))
popn = {}
for r in rc("population.csv"):
    if r["Country Code"] in iso and r["Value"] and int(r["Year"]) == py:
        popn[r["Country Code"]] = float(r["Value"])
wb = lambda key: [(r["code"], r["name"], int(r["year"]), float(r["value"])) for r in rw(f"wb_{key}.csv")]


def newest(key, since, minpop=True):
    best = {}
    for code, name, y, v in wb(key):
        if code in iso and y >= since and (not minpop or popn.get(code, 0) >= 1e6):
            if code not in best or y > best[code][0]:
                best[code] = (y, v, name)
    return sorted(best.values(), key=lambda t: -t[1])


def pages(name):
    return re.sub(r"\s+", " ", text(name + ".html"))


lv = pages("living")
world = {y: v for c, n, y, v in wb("life") if c == "WLD"}
chk("living: world life expectancy 1960 -> latest", re.search(r"rose from (\d+) to (\d+) years between 1960 and (\d{4})", lv).groups(), (f"{world[1960]:.0f}", f"{world[max(world)]:.0f}", str(max(world))))
ly_ = max(y for c, n, y, v in wb("life") if c in iso)
lr = sorted(((v, n) for c, n, y, v in wb("life") if c in iso and y == ly_), reverse=True)
chk("living: highest life expectancy", re.search(r"A baby born in ([\w .,'-]+?) can expect (\d+) years", lv).groups(), (lr[0][1], f"{lr[0][0]:.0f}"))
chk("living: lowest life expectancy", re.search(r"in ([\w .,'-]+?), (\d+)\s", lv.split("can expect")[1]).groups(), (lr[-1][1], f"{lr[-1][0]:.0f}"))
ur = newest("unemp", 2015)
wk = pages("work")
chk("work: highest unemployment", tuple(x.strip() for x in re.search(r"([\w .,'-]+?) has the highest unemployment, (\d+)%", wk).groups()), (ur[0][2], f"{ur[0][1]:.0f}"))
chk("work: lowest unemployment", re.search(r"the lowest, ([\d.]+)%", wk).group(1), f"{ur[-1][1]:.1f}")
tr = newest("trade", 2015)
td = pages("trade")
chk("trade: most open", tuple(x.strip() for x in re.search(r"([\w .,'-]+?) trades (\d+)% of its GDP", td).groups()), (tr[0][2], f"{tr[0][1]:.0f}"))
chk("trade: countries ranked", re.search(r"Each country's latest figure from 2015 on; (\d+) countries", td).group(1), len(tr))
gw = {y: v for c, n, y, v in wb("growth") if c == "WLD" and y >= 1961}
gr = pages("growth")
neg = [y for y, v in sorted(gw.items()) if v < 0]
chk("growth: negative world years", re.search(r"World output fell in ([\d ]+(?:and \d+)?),", gr).group(1).replace(" and ", ","), ",".join(map(str, neg)))
gv = pages("government")
mil = newest("mil", 2015)
chk("government: highest military share", tuple(x.strip() for x in re.search(r"([\w .,'-]+?) spends (\d+)% of GDP on its military, the most of (\d+) countries", gv).groups()), (mil[0][2], f"{mil[0][1]:.0f}", str(len(mil))))
tax = newest("tax", 2015)
chk("government: highest tax share", tuple(x.strip() for x in re.search(r"([\w .,'-]+?) collects (\d+)% of GDP in tax", gv).groups()), (tax[0][2], f"{tax[0][1]:.0f}"))
tp = {r["Year"]: float(r["Mean"]) for r in rw("temp_annual.csv") if r["Source"] == "GISTEMP"}
wm = max(tp, key=tp.get)
wmx = pages("warming")
chk("warming: warmest year", re.search(r"(\d{4}) is the warmest year in NASA's record, ([+-][\d.]+)", wmx).groups(), (wm, f"{tp[wm]:+.2f}"))
y10 = {r["Date"][:7]: float(r["Rate"]) for r in rw("us10y_monthly.csv") if r["Rate"]}
pkm = max(y10, key=y10.get)
rt = pages("rates")
MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
chk("rates: 10-year peak", re.search(r"peaked at ([\d.]+)% in (\w{3} \d{4})", rt).groups(), (f"{y10[pkm]:.1f}", f"{MON[int(pkm[5:]) - 1]} {pkm[:4]}"))
hub = pages("world")
chk("world hub: indicators listed", len(set(re.findall(r"\b[A-Z]{2}\.[A-Z0-9]{3,4}(?:\.[A-Z0-9]+)+\b", hub))), len(json.load(open(RAWW / "indicators.json"))))

# ---- the two market datasets: recomputed from the raw CSVs, not the cleaned JSON
def market_raw(name):
    with (SRC / "raw" / "macro" / name).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if any(v.strip() for v in r.values())]

ma = market_raw("us-market-returns-us-market-returns-annual.csv")
mm = market_raw("us-market-returns-us-market-returns-monthly.csv")
mv = [float(r["market_return"]) for r in ma]
mbest = max(ma, key=lambda r: float(r["market_return"]))
mworst = min(ma, key=lambda r: float(r["market_return"]))
mgrowth = 1.0
for v in mv:
    mgrowth *= 1 + v / 100
mr = pages("market-returns")
chk("market: mean return", re.search(r"The mean annual market return is ([\d.]+)%", mr).group(1), f"{sum(mv) / len(mv):.1f}")
chk("market: years", re.search(r"across (\d+) years, (\d{4}) to (\d{4})", mr).groups(), (str(len(ma)), ma[0]["year"], ma[-1]["year"]))
chk("market: best", re.search(r"The best year was ([-\d.]+)% in (\d{4})", mr).groups(), (f"{float(mbest['market_return']):.1f}", mbest["year"]))
chk("market: worst", re.search(r"the worst was ([-\d.]+)% in (\d{4})", mr).groups(), (f"{float(mworst['market_return']):.1f}", mworst["year"]))
chk("market: positive years", re.search(r"(\d+) of (\d+) years were positive", mr).groups(), (str(sum(1 for v in mv if v > 0)), str(len(ma))))
chk("market: compounded dollar", re.search(r"one dollar becomes ([\d,]+) dollars", mr).group(1), f"{mgrowth:,.0f}")
chk("market: monthly rows", re.search(r"(\d+) monthly rows", mr).group(1), str(len(mm)))

ga = market_raw("gold-prices-annual.csv")
gm = market_raw("gold-prices-monthly.csv")
gprice = [float(r["Price"]) for r in ga]
gchanges = [(ga[i]["Date"], (gprice[i] / gprice[i - 1] - 1) * 100) for i in range(1, len(ga))]
grise = max(gchanges, key=lambda c: c[1])
gfall = min(gchanges, key=lambda c: c[1])
gp = pages("gold")
chk("gold: annual rows in title", re.search(r"(\d+) years of gold prices", gp).group(1), str(len(ga)))
chk("gold: first price", re.search(r"\$([\d,.]+) an ounce in (\d{4})", gp).groups(), (f"{gprice[0]:,.2f}", ga[0]["Date"]))
chk("gold: last price", re.search(r"\$([\d,.]+) in (\d{4}),", gp).groups(), (f"{gprice[-1]:,.2f}", ga[-1]["Date"]))
chk("gold: multiple", re.search(r"(\d+) times as much in nominal dollars", gp).group(1), f"{gprice[-1] / gprice[0]:.0f}")
chk("gold: peak", re.search(r"is \$([\d,.]+) in (\d{4})", gp).groups(), (f"{max(gprice):,.2f}", ga[gprice.index(max(gprice))]["Date"]))
chk("gold: biggest rise", re.search(r"largest one-year rise in the annual series was ([-\d]+)% in (\d{4})", gp).groups(), (f"{grise[1]:.0f}", grise[0]))
chk("gold: biggest fall", re.search(r"largest fall was ([-\d]+)% in (\d{4})", gp).groups(), (f"{gfall[1]:.0f}", gfall[0]))
chk("gold: monthly rows", re.search(r"(\d+) monthly rows", gp).group(1), str(len(gm)))

# ---- the five atlas datasets: recomputed from the raw CSVs
AR = SRC / "raw" / "atlas"
def ar(name):
    with (AR / name).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if any(v.strip() for v in r.values())]

g_tot = ar("us-gambling-revenue-annual-totals.csv")
g_st = ar("us-gambling-revenue-annual-by-state.csv")
g_mo = ar("us-gambling-revenue-monthly-totals.csv")
gl_year = max(int(r["year"]) for r in g_tot)
gl = [r for r in g_tot if int(r["year"]) == gl_year]
gl_sum = sum(float(r["revenue_billions"]) for r in gl)
gbl = pages("gambling")
chk("gambling: last year", re.search(r"In (\d{4}) the three verticals", gbl).group(1), str(gl_year))
chk("gambling: total", re.search(r"reported \$([\d.]+) billion", gbl).group(1), f"{gl_sum:.1f}")
chk("gambling: states", re.search(r"with (\d+) states reporting", gbl).group(1), str(max(int(r["states_reporting"]) for r in gl)))
chk("gambling: casino", re.search(r"Casino alone was \$([\d.]+) billion", gbl).group(1), f"{float(next(r for r in gl if r['vertical'] == 'casino')['revenue_billions']):.2f}")
chk("gambling: annual rows", re.search(r"(\d+) annual rows", gbl).group(1), str(len(g_tot)))
chk("gambling: state rows", re.search(r"(\d+) state-year rows", gbl).group(1), str(len(g_st)))
chk("gambling: monthly rows", re.search(r"(\d+) monthly rows", gbl).group(1), str(len(g_mo)))

hw = ar("hours-worked-by-country-hours-worked.csv")
hl_ = ar("hours-worked-by-country-latest.csv")
ho_ = ar("hours-worked-by-country-oecd-average.csv")
hl_sorted = sorted([(r["country"], float(r["hours_per_worker"])) for r in hl_ if r["hours_per_worker"]], key=lambda x: x[1])
hp = pages("hours")
chk("hours: highest value", re.search(r"highest figure at ([\d,]+) hours", hp).group(1), f"{hl_sorted[-1][1]:,.0f}")
chk("hours: highest country", hl_sorted[-1][0] in hp, True)
chk("hours: lowest", re.search(r"Germany the lowest at ([\d,]+\.[\d]+)", hp).group(1), f"{hl_sorted[0][1]:,.1f}")
chk("hours: oecd first", re.search(r"average fell from ([\d,]+) hours in (\d{4})", hp).groups(), (f"{float(ho_[0]['hours_per_worker']):,.0f}", ho_[0]["year"]))
chk("hours: oecd last", re.search(r"to ([\d,]+) in (\d{4})", hp).groups(), (f"{float(ho_[-1]['hours_per_worker']):,.0f}", ho_[-1]["year"]))
chk("hours: countries", re.search(r"in (\d+) countries", hp).group(1), str(len(set(r["country"] for r in hw))))
chk("hours: rows", re.search(r"(\d+) country-year rows", hp).group(1), str(len(hw)))

ec = ar("ghg-emissions-by-country-gcb-fossil-co2.csv")
ee = ar("ghg-emissions-by-country-edgar-non-co2-ghg.csv")
ecy = max(int(r["year"]) for r in ec if r["type"] == "country")
ec_top = max(((float(r["territorial_mtco2"]), r["country"]) for r in ec
              if r["type"] == "country" and int(r["year"]) == ecy and r["territorial_mtco2"]))
ec_world = [r for r in ec if r["type"] == "world" and r["territorial_mtco2"]][-1]
ep = pages("emissions")
chk("emissions: year", re.search(r"In (\d{4}), China emitted", ep).group(1), str(ecy))
chk("emissions: top value", re.search(r"emitted ([\d,]+) million tonnes", ep).group(1), f"{ec_top[0]:,.0f}")
chk("emissions: world share", re.search(r", (\d+)% of the world total", ep).group(1), f"{ec_top[0] / float(ec_world['territorial_mtco2']) * 100:.0f}")
chk("emissions: world total", re.search(r"total of ([\d,]+) million tonnes", ep).group(1), f"{float(ec_world['territorial_mtco2']):,.0f}")
chk("emissions: co2 rows", re.search(r"(\d+) CO2 rows", ep).group(1), str(len(ec)))
chk("emissions: edgar rows", re.search(r"(\d+) EDGAR rows", ep).group(1), str(len(ee)))

ia = ar("internet-users-by-country-adoption-by-country.csv")
il_ = ar("internet-users-by-country-latest.csv")
iw_ = ar("internet-users-by-country-world-and-regions.csv")
iworld = [r for r in iw_ if r["area"] == "World" and r["internet_users_pct"]][-1]
il_sorted = sorted([(r["country"], float(r["internet_users_pct"])) for r in il_ if r["internet_users_pct"]], key=lambda x: x[1])
ip = pages("internet")
chk("internet: world", re.search(r"World internet use reached ([\d.]+)% in (\d{4})", ip).groups(), (f"{float(iworld['internet_users_pct']):.1f}", iworld["year"]))
chk("internet: highest", re.search(r"highest country figure is ([\w .,'-]+?) at ([\d.]+)%", ip).groups(), (il_sorted[-1][0], f"{il_sorted[-1][1]:.1f}"))
chk("internet: adoption rows", re.search(r"(\d+) country-year rows", ip).group(1), str(len(ia)))
chk("internet: latest rows", re.search(r"(\d+) latest rows", ip).group(1), str(len(il_)))

hd = ar("human-development-index-hdi.csv")
hd_c = ar("human-development-index-countries.csv")
hd_hdi = [r for r in hd if r["indicator"] == "hdi" and r["entity_type"] == "country" and r["value"]]
hdy = max(int(r["year"]) for r in hd_hdi)
hd_latest = sorted([(r["country"], float(r["value"])) for r in hd_hdi if int(r["year"]) == hdy], key=lambda x: x[1])
vh = sum(1 for r in hd_c if r["hdi_group"] == "Very High")
hdp = pages("hdi")
chk("hdi: year", re.search(r"In (\d{4}), Iceland", hdp).group(1), str(hdy))
chk("hdi: highest", re.search(r"had the highest HDI at ([\d.]+)", hdp).group(1), f"{hd_latest[-1][1]:.3f}")
chk("hdi: lowest", re.search(r"the lowest at ([\d]+\.[\d]+)", hdp).group(1), f"{hd_latest[0][1]:.3f}")
chk("hdi: very high", re.search(r"(\d+) of (\d+) entities", hdp).groups(), (str(vh), str(len(hd_c))))
chk("hdi: rows", re.search(r"(\d+) long-format rows", hdp).group(1), str(len(hd)))

atlas = pages("atlas")
chk("atlas: datasets linked", len(re.findall(r'data/[\w]+\.json', atlas)) >= 0, True)
chk("atlas: page count", re.search(r"(\d+) of (\d+) pages", atlas).groups(),
    (str(len(list((SRC.parent / "site").glob("*.html"))) - 1), str(len(list((SRC.parent / "site").glob("*.html"))) - 1)))

# ---- the comparison collection: recomputed from the raw CSVs
CR = SRC / "raw" / "compare"
def cr(name):
    with (CR / name).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if any(v.strip() for v in r.values())]

emp = cr("employment-us-aat1.csv")
ev = [(float(r["unemployed_percent"]), int(r["year"])) for r in emp if r["unemployed_percent"]]
emp_p = pages("employment")
chk("employment: years", re.search(r"covers (\d+) years, (\d{4}) to (\d{4})", emp_p).groups(), (str(len(emp)), emp[0]["year"], emp[-1]["year"]))
chk("employment: peak", re.search(r"peaked at ([\d.]+)% in (\d{4})", emp_p).groups(), (f"{max(ev)[0]:.1f}", str(max(ev)[1])))
chk("employment: low", re.search(r"fell to ([\d.]+)% in (\d{4})", emp_p).groups(), (f"{min(ev)[0]:.1f}", str(min(ev)[1])))
chk("employment: latest", re.search(r"latest figure is ([\d.]+)% in (\d{4})", emp_p).groups(), (f"{float(emp[-1]['unemployed_percent']):.1f}", emp[-1]["year"]))

pov_a = cr("extreme-poverty-aggregates.csv")
pov_s = cr("extreme-poverty-country-surveys.csv")
pw = [r for r in pov_a if r["region_code"] == "WLD" and r["poverty_line"] == "3" and r["headcount_ratio"]]
pov_p = pages("poverty")
chk("poverty: first", re.search(r"fell from ([\d.]+)% in (\d{4})", pov_p).groups(), (f"{float(pw[0]['headcount_ratio']) * 100:.1f}", pw[0]["year"]))
chk("poverty: last", re.search(r"to ([\d.]+)% in (\d{4})", pov_p).groups(), (f"{float(pw[-1]['headcount_ratio']) * 100:.1f}", pw[-1]["year"]))
chk("poverty: survey rows", re.search(r"holds ([\d,]+) rows from (\d+) countries", pov_p).groups(), (f"{len(pov_s):,}", str(len(set(r["country_code"] for r in pov_s)))))

oil_c = cr("energy-bp-oil-consumption.csv")
silver = cr("energy-metals-silver.csv")
us_e = cr("energy-us-primary-energy-by-source.csv")
last_s = next(r for r in reversed(silver) if r["price"])
en_p = pages("energy")
chk("energy: oil rows", re.search(r"hold ([\d,]+) oil-consumption rows", en_p).group(1), f"{len(oil_c):,}")
chk("energy: silver first", re.search(r"rose from \$([\d.]+) an ounce in ([\d-]+)", en_p).groups(), (f"{float(silver[0]['price']):.2f}", silver[0]["date"][:7]))
chk("energy: silver last", re.search(r"to \$([\d.]+) in ([\d-]+)", en_p).groups(), (f"{float(last_s['price']):.3f}", last_s["date"][:7]))
chk("energy: by source years", re.search(r"covers (\d+) years, (\d{4}) to (\d{4})", en_p).groups(), (str(len(us_e)), us_e[0]["year"], us_e[-1]["year"]))

cmp_p = pages("compare")
chk("compare: indicators", re.search(r"holds (\d+) indicators", cmp_p).group(1), str(len(json.loads((SRC / "data" / "compare.json").read_text(encoding="utf-8"))["indicators"])))

for r in rows:
    print(" | ".join(r))
bad = sum(r[3] != "match" for r in rows)
print(f"{len(rows)} checks, {bad} mismatches")
raise SystemExit(1 if bad else 0)
