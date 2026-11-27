"""The second wave of pages: growth, trade, government, living, work, rates, warming, and the hub that lists them.

Every number a page prints is computed here from _src/data/macro_world.json (built by clean_world.py);
check_figures.py recomputes the headline figures from the raw files. Imported by build.py.
"""
import json
import math
import pathlib
from collections import defaultdict

import macro_pages as mp_
from macro_pages import (COUNTRIES, BY, GDP_Y, POP_Y, MK, at, bars, lines, scatter, people, pct, usd, mo, e)

SRC = pathlib.Path(__file__).resolve().parent
WD = json.loads((SRC / "data" / "macro_world.json").read_text(encoding="utf-8"))
WREP = json.loads((SRC / "data" / "macro_world_repairs.json").read_text(encoding="utf-8"))
IND = WD["indicators"]
WC = {c["code"]: c for c in WD["countries"]}
WA = {a["code"]: a for a in WD["aggregates"]}
WLD = WA["WLD"]
GROUPS = [("XD", "High income"), ("XT", "Upper middle income"), ("XN", "Lower middle income"), ("XM", "Low income")]
MIN_POP = 1e6
SINCE = 2015


# ---------- reading the world file

def wat(code, key, y):
    s = (WC.get(code) or WA.get(code))["s"].get(key)
    if not s:
        return None
    i = y - s["y0"]
    return s["v"][i] if 0 <= i < len(s["v"]) else None


def wlast(code, key, since=SINCE):
    """(year, value) of the newest figure from `since` on, else None."""
    s = (WC.get(code) or WA.get(code))["s"].get(key)
    if not s:
        return None
    for i in range(len(s["v"]) - 1, -1, -1):
        y = s["y0"] + i
        if y < since:
            return None
        if s["v"][i] is not None:
            return y, s["v"][i]
    return None


_COMPLETE = {}


def complete_year(key):
    """Newest year in which at least 90% of the countries that usually report (median of 2015-2022) have a figure.
    Regional and world aggregates for a thinner year are computed from the early reporters and can jump
    (world trade 56.7% of GDP in 2024, 68.5% in 2025 with 138 countries against about 180), so no chart draws them."""
    if key not in _COMPLETE:
        n = defaultdict(int)
        for c in WC.values():
            sr = c["s"].get(key)
            if sr:
                for i, v in enumerate(sr["v"]):
                    if v is not None:
                        n[sr["y0"] + i] += 1
        ref = sorted(n.get(y, 0) for y in range(2015, 2023))[4]
        _COMPLETE[key] = max(y for y, k in n.items() if k >= 0.9 * ref)
    return _COMPLETE[key]


def pts(code, key, y0=None, y1=None):
    s = (WC.get(code) or WA.get(code))["s"].get(key)
    if not s:
        return []
    y1 = complete_year(key) if y1 is None else y1
    return [(s["y0"] + i, v) for i, v in enumerate(s["v"]) if v is not None and (y0 is None or s["y0"] + i >= y0) and (y1 is None or s["y0"] + i <= y1)]


def big(c):
    return (at(c, "pop", POP_Y) or 0) >= MIN_POP


def latest_year(key, min_n=150, upto=None):
    n = defaultdict(int)
    for code, c in WC.items():
        s = c["s"].get(key)
        if s:
            for i, v in enumerate(s["v"]):
                if v is not None:
                    n[s["y0"] + i] += 1
    return max(y for y, k in n.items() if k >= min_n and (upto is None or y <= upto))


def latest_rank(key, since=SINCE, minpop=True):
    """[(country, year, value)] highest first, each country's own latest figure from `since` on."""
    out = []
    for c in COUNTRIES:
        if minpop and not big(c):
            continue
        r = wlast(c["code"], key, since)
        if r:
            out.append((c, r[0], r[1]))
    return sorted(out, key=lambda t: -t[2])


def year_rank(key, y, minpop=True):
    out = [(c, wat(c["code"], key, y)) for c in COUNTRIES if (big(c) or not minpop) and wat(c["code"], key, y) is not None]
    return sorted(out, key=lambda t: -t[1])


MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def fm(k):
    """'2026-09' or a decimal year to 'Sep 2026'."""
    if not isinstance(k, str):
        y = int(k + 1e-6)
        k = f"{y}-{int(round((k - y) * 12)) + 1:02d}"
    return f"{MON[int(k[5:7]) - 1]} {k[:4]}"


def corr(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))


def org(key):
    o = IND[key]["organisation"]
    first = o.split(";")[0]
    for cut in (", uri:", " note:", ", note:"):
        first = first.split(cut)[0]
    return first.strip() or IND[key]["source"]


def src(*keys):
    parts = [f'<code>{IND[k]["id"]}</code> “{e(IND[k]["name"])}”' for k in keys]
    orgs = sorted({org(k) for k in keys})
    return f"World Bank, World Development Indicators (CC-BY-4.0): {'; '.join(parts)}. Compiled from: {e('; '.join(orgs))}."


def noteyear(y, ref):
    return f" ({y})" if y != ref else ""


def series_lines(key, y0, ys=(), groups=GROUPS, world=True, countries=()):
    out = []
    if world:
        out.append({"name": "World", "pts": pts("WLD", key, y0), "red": True})
    for code, name in groups:
        if code in WA and WA[code]["s"].get(key):
            out.append({"name": name, "pts": pts(code, key, y0)})
    for code in countries:
        c = BY[code]
        out.append({"name": c["name"], "pts": pts(code, key, y0)})
    return [s for s in out if s["pts"]]


def tbl_years(B, series, years, fmt):
    cols = [e(s["name"]) for s in series]
    rows = []
    for y in years:
        rows.append([str(y)] + [fmt(dict(s["pts"])[y]) if y in dict(s["pts"]) else "" for s in series])
    return B.table(["Year"] + cols, rows, num_cols=tuple(range(1, len(series) + 1)))


def make(B):
    layout, frame, table = B.layout, B.frame, B.table

    def head(kicker, h1, plain):
        return f'<header class="page-head wrap"><p class="kicker">{kicker}</p><h1>{h1}</h1><p class="plain"><strong>In plain words:</strong> {plain}</p></header>'

    def rank_frame(fid, key, title, source, fmt, *, n=12, since=SINCE, minpop=True, both=True, take=None, unit="", pid=None, signed=False):
        rows = latest_rank(key, since, minpop)
        title = title(rows) if callable(title) else title
        source = source.replace("{}", str(len(rows)))
        top, bot = rows[:n], (rows[-n:][::-1] if both else [])
        ref = max(r[1] for r in rows)
        items = [{"label": c["name"], "value": v, "red": False, "note": noteyear(y, ref)} for c, y, v in top]
        items += [{"label": c["name"], "value": v, "red": True, "note": noteyear(y, ref)} for c, y, v in reversed(bot)]
        aria = (f"{IND[key]['name']}, each country's latest figure from {since} on, {len(rows)} countries: the {len(top)} highest, "
                + "; ".join(f"{c['name']} {fmt(v)}" for c, y, v in top[:4]) + (f"; and the {len(bot)} lowest, " + "; ".join(f"{c['name']} {fmt(v)}" for c, y, v in bot[:3]) if both else "") + ".")
        chart = bars(items, aria, fmt=fmt, signed=signed, pid=pid or fid)
        tab = table(["Country", "Year", IND[key]["name"][:60]], [[e(c["name"]), str(y), fmt(v)] for c, y, v in top + (bot[::-1] if both else [])], num_cols=(1, 2))
        return frame(fid, title, source, chart, tab, take), rows

    # ================= growth
    def page_growth():
        gy0 = 1991
        ser = series_lines("growth", gy0, groups=[("XD", "High income"), ("XM", "Low income")])
        wpts = dict(pts("WLD", "growth", 1961))
        neg = [y for y, v in sorted(wpts.items()) if v < 0]
        c1 = lines(ser, f"Real GDP growth, annual percent, {gy0} to {max(wpts)}: " + "; ".join(f"{s['name']} {s['pts'][-1][1]:.1f}% in {s['pts'][-1][0]}" for s in ser) + f". World output fell in {', '.join(map(str, neg))}.",
                   yfmt=lambda v: f"{v:g}%", lfmt=lambda v: f"{v:.1f}%", xticks=[1995, 2005, 2015, max(wpts)], hline=0, gap=1.5)
        t1 = tbl_years(B, ser, [y for y in (1991, 1995, 2000, 2005, 2009, 2010, 2015, 2019, 2020, 2021, 2022, max(wpts)) if all(y in dict(s["pts"]) for s in ser)], lambda v: f"{v:.1f}%")
        f1 = frame("gw", f"World output fell in {' and '.join(map(str, neg))}, and in no other year since 1961" if neg else "World output has grown every year since 1961",
                   src("growth") + " Growth of GDP at constant prices, so prices are taken out.", c1, t1,
                   f"The world grew {wpts[2019]:.1f}% in 2019, {wpts[2020]:.1f}% in 2020 and {wpts[2021]:.1f}% in 2021. Low-income countries grew {dict(pts('XM', 'growth'))[2019]:.1f}% in 2019 and {dict(pts('XM', 'growth'))[2020]:.1f}% in 2020.")
        # average growth 2000-2019
        avg = []
        for c in COUNTRIES:
            if not big(c):
                continue
            v = [x for y, x in pts(c["code"], "growth", 2000, 2019)]
            if len(v) >= 18:
                avg.append((c, sum(v) / len(v), len(v)))
        avg.sort(key=lambda t: -t[1])
        top, bot = avg[:12], avg[-12:][::-1]
        c2 = bars([{"label": c["name"], "value": v, "red": False} for c, v, n in top] + [{"label": c["name"], "value": v, "red": True} for c, v, n in reversed(bot)],
                  f"Average annual real GDP growth 2000 to 2019, percent, {len(avg)} countries: the 12 fastest, led by {top[0][0]['name']} at {top[0][1]:.1f}%, and the 12 slowest, ending with {bot[0][0]['name']} at {bot[0][1]:.1f}%.",
                  fmt=lambda v: f"{v:.1f}%", signed=True, pid="avg")
        t2 = table(["Country", "Average growth 2000-2019", "Years with data"], [[e(c["name"]), f"{v:.2f}%", str(n)] for c, v, n in top + bot[::-1]], num_cols=(1, 2))
        n_neg = sum(1 for c, v, n in avg if v < 1)
        f2 = frame("ga", f"{e(top[0][0]['name'])} grew {top[0][1]:.1f}% a year from 2000 to 2019; {e(bot[0][0]['name'])} {bot[0][1]:+.1f}%",
                   src("growth") + f" Simple average of the annual rates (not compounded), 2000 to 2019, for the {len(avg)} countries of a million people or more with at least 18 of 20 years. The window stops before the pandemic.", c2, t2,
                   f"Median average growth across the {len(avg)} was {sorted(v for c, v, n in avg)[len(avg) // 2]:.1f}% a year; {n_neg} countries averaged under 1%.")
        # GDP per person, PPP
        py = min(complete_year("gdp_ppp_pc"), latest_year("gdp_ppp_pc"))
        pr = year_rank("gdp_ppp_pc", py)
        rt, rb = pr[:12], pr[-12:][::-1]
        c3 = bars([{"label": c["name"], "value": v, "red": False} for c, v in rt] + [{"label": c["name"], "value": v, "red": True} for c, v in reversed(rb)],
                  f"GDP per person in {py}, international dollars at purchasing power parity: the 12 highest, led by {rt[0][0]['name']} at {rt[0][1]:,.0f}, and the 12 lowest, ending with {rb[0][0]['name']} at {rb[0][1]:,.0f}.",
                  fmt=lambda v: f"${v:,.0f}", pid="ppp")
        t3 = table(["Country", f"GDP per person, PPP, {py}"], [[e(c["name"]), f"${v:,.0f}"] for c, v in rt + rb[::-1]], num_cols=(1,))
        f3 = frame("gp", f"Output per person in {e(rt[0][0]['name'])} is {rt[0][1] / rb[0][1]:.0f} times that in {e(rb[0][0]['name'])}, once prices are compared", src("gdp_ppp_pc") + f" Current international dollars, {py}, {len(pr)} countries of a million people or more.", c3, t3,
                   "PPP converts at what money buys at home, not at the market exchange rate, so the gap is smaller than the one on the Economies page.")
        body = f"""{head("Growth", "How fast economies really grow", "Money GDP can rise just because prices do. Real growth takes prices out. These charts use the World Bank's real growth and its purchasing-power comparisons of output per person.")}
<section class="section wrap">
{f1}
{f2}
{f3}
  <p class="source">World Bank, World Development Indicators. <a href="data.html#growth">What was repaired</a></p>
</section>"""
        return layout("growth", "Real Economic Growth by Country: Output per Person at Purchasing Power · MacroEconomics",
                      f"World and country real GDP growth since 1961, the fastest and slowest growers 2000 to 2019, and GDP per person at purchasing power parity for {len(pr)} countries.", body, crumb="Growth")

    # ================= trade
    def page_trade():
        ser = series_lines("trade", 1970, groups=[("XD", "High income"), ("XM", "Low income")])
        w = dict(pts("WLD", "trade", 1970))
        pk = max(w, key=w.get)
        c1 = lines(ser, f"Trade in goods and services as percent of GDP, 1970 to {max(w)}: world {w[1970]:.0f}% in 1970, peak {w[pk]:.0f}% in {pk}, {w[max(w)]:.0f}% in {max(w)}.",
                   yfmt=lambda v: f"{v:g}%", lfmt=lambda v: f"{v:.0f}%", xticks=[1970, 1990, 2010, max(w)], gap=1.5)
        t1 = tbl_years(B, ser, [y for y in (1970, 1980, 1990, 2000, 2008, 2009, 2015, 2020, max(w)) if all(y in dict(s["pts"]) for s in ser)], lambda v: f"{v:.0f}%")
        f1 = frame("tw", f"World trade reached {w[pk]:.0f}% of world GDP in {pk}, up from {w[1970]:.0f}% in 1970", src("trade") + " Exports plus imports of goods and services, as a share of GDP. Trade is counted twice (as an export and an import), so the share can exceed 100%.", c1, t1,
                   f"It was {w[max(w)]:.0f}% in {max(w)}, {w[pk] - w[max(w)]:.0f} points below the peak.")
        f2, rows = rank_frame("to", "trade", lambda rows: f"{e(rows[0][0]['name'])} trades {rows[0][2]:.0f}% of its GDP; {e(rows[-1][0]['name'])} {rows[-1][2]:.0f}%", src("trade") + f" Each country's latest figure from {SINCE} on; {{}} countries of a million people or more.", lambda v: f"{v:.0f}%", n=12, take="Trade here is exports plus imports, so entrepôts such as Hong Kong, whose trade passes through and out again, can exceed 100%. The lowest are mostly large closed or war-hit economies.")
        cy = complete_year("cab")
        cr = year_rank("cab", cy)
        sur, dfc = cr[:10], cr[-10:][::-1]
        c3 = bars([{"label": c["name"], "value": v, "red": False} for c, v in sur] + [{"label": c["name"], "value": v, "red": True} for c, v in reversed(dfc)],
                  f"Current account balance as percent of GDP in {cy}: the ten largest surpluses, led by {sur[0][0]['name']} at {sur[0][1]:.1f}%, and the ten largest deficits, ending with {dfc[0][0]['name']} at {dfc[0][1]:.1f}%.",
                  fmt=lambda v: f"{v:+.1f}%", signed=True, pid="cab")
        t3 = table(["Country", f"Current account, % of GDP, {cy}"], [[e(c["name"]), f"{v:+.1f}%"] for c, v in sur + dfc[::-1]], num_cols=(1,))
        f3 = frame("ca", f"{e(sur[0][0]['name'])} ran a current-account surplus of {sur[0][1]:.0f}% of GDP in {cy}; {e(dfc[0][0]['name'])} a deficit of {abs(dfc[0][1]):.0f}%", src("cab") + f" {cy}, {len(cr)} countries of a million people or more.", c3, t3,
                   "A surplus means a country sold the world more than it bought (and so lent or invested the difference abroad); a deficit means the reverse.")
        fw = dict(pts("WLD", "fdi", 1970))
        fk = max(fw, key=fw.get)
        ser2 = series_lines("fdi", 1990, groups=[("XD", "High income"), ("XM", "Low income")])
        c4 = lines(ser2, f"Foreign direct investment, net inflows, percent of GDP, 1990 to {max(fw)}: world {fw[1990]:.1f}% in 1990, peak {fw[fk]:.1f}% in {fk}, {fw[max(fw)]:.1f}% in {max(fw)}.",
                   yfmt=lambda v: f"{v:g}%", lfmt=lambda v: f"{v:.1f}%", xticks=[1990, 2000, 2010, max(fw)], gap=1.5)
        t4 = tbl_years(B, ser2, [y for y in (1990, 1995, 2000, 2007, 2010, 2015, 2020, max(fw)) if all(y in dict(s["pts"]) for s in ser2)], lambda v: f"{v:.1f}%")
        f4 = frame("fd", f"Foreign direct investment into the world peaked at {fw[fk]:.1f}% of GDP in {fk}; it was {fw[max(fw)]:.1f}% in {max(fw)}", src("fdi") + " Net inflows: new investment by foreigners in a country's businesses, minus what they withdrew.", c4, t4,
                   f"In {max(fw)}, high-income countries received {dict(pts('XD', 'fdi'))[max(fw)]:.1f}% of their GDP and low-income countries {dict(pts('XM', 'fdi'))[max(fw)]:.1f}%.")
        body = f"""{head("Trade", "What countries sell, buy and invest across borders", "A country's trade is what it sells to and buys from the rest of the world. The current account is the balance of that. Foreign direct investment is firms buying or building businesses abroad.")}
<section class="section wrap">
{f1}
{f2}
{f3}
{f4}
  <p class="source">World Bank, World Development Indicators; the underlying statistics are the IMF's balance of payments and national accounts. <a href="data.html#trade">What was repaired</a></p>
</section>"""
        return layout("trade", "Trade, Current Accounts and Foreign Investment by Country · MacroEconomics",
                      f"World trade since 1970 as a share of GDP, the most and least open of {len(rows)} economies, the largest current-account surpluses and deficits in {cy}, and foreign direct investment.", body, crumb="Trade")

    # ================= government
    def page_government():
        mw = dict(pts("WLD", "mil", 1960))
        ser = [{"name": "World", "pts": pts("WLD", "mil", 1960), "red": True}] + [{"name": BY[c]["name"], "pts": pts(c, "mil", 1960)} for c in ("USA", "CHN", "RUS", "IND")]
        ser = [s for s in ser if s["pts"]]
        ly = max(mw)
        c1 = lines(ser, f"Military spending as percent of GDP, 1960 to {ly}: " + "; ".join(f"{s['name']} {s['pts'][-1][1]:.1f}% in {s['pts'][-1][0]}" for s in ser) + ".",
                   yfmt=lambda v: f"{v:g}%", lfmt=lambda v: f"{v:.1f}%", xticks=[1960, 1980, 2000, ly], gap=1.5)
        t1 = tbl_years(B, ser, [y for y in (1960, 1970, 1980, 1990, 2000, 2010, 2020, ly) if all(y in dict(s["pts"]) for s in ser)], lambda v: f"{v:.1f}%")
        f1 = frame("mw", f"The world spent {mw[ly]:.1f}% of GDP on its militaries in {ly}, against {mw[1990]:.1f}% in 1990 and {mw[1960]:.1f}% in 1960", src("mil") + " The SIPRI figure: spending on armed forces and their upkeep, current and capital, as a share of GDP.", c1, t1,
                   f"The United States spent {dict(pts('USA', 'mil'))[ly]:.1f}% in {ly}, China {dict(pts('CHN', 'mil'))[ly]:.1f}%.")
        f2, rows = rank_frame("mt", "mil", lambda rows: f"{e(rows[0][0]['name'])} spends {rows[0][2]:.0f}% of GDP on its military, the most of {len(rows)} countries ({rows[0][1]})", src("mil") + f" Each country's latest figure from {SINCE} on, {{}} countries of a million people or more; the highest 12 only.", lambda v: f"{v:.1f}%", n=12, both=False, take="Spending in a war year is a share of a shrunken or fast-changing GDP, so it can jump from year to year. The year of each figure is on the bar when it is not the newest.")
        f3, trows = rank_frame("tx", "tax", lambda trows: f"{e(trows[0][0]['name'])} collects {trows[0][2]:.0f}% of GDP in tax; {e(trows[-1][0]['name'])} {trows[-1][2]:.0f}%", src("tax") + f" Central government tax revenue, latest figure from {SINCE} on, {{}} countries of a million people or more.", lambda v: f"{v:.0f}%", n=12, take="Central-government tax only: it leaves out regional governments, social contributions and (for oil states) resource revenue that is not taxed, so a low figure is not always a low-tax country.")
        pts_ = []
        for c, y, v in trows:
            g = mp_.gdp_pc(c, GDP_Y)
            if g:
                pts_.append({"x": g, "y": v, "code": c["code"], "name": f"{c['name']}: {v:.0f}% of GDP, ${g:,.0f} per person"})
        r = corr([math.log10(p["x"]) for p in pts_], [p["y"] for p in pts_])
        hi, lo = max(pts_, key=lambda p: p["y"]), min(pts_, key=lambda p: p["y"])
        sc = scatter(pts_, f"Tax revenue as percent of GDP against GDP per person ({GDP_Y}, log scale) for {len(pts_)} countries; highest {hi['name']}, lowest {lo['name']}; correlation {r:.2f}.",
                     f"GDP per person, {GDP_Y} (US dollars, log scale)", "Tax revenue, % of GDP", label_codes=(hi["code"], lo["code"], "USA", "IND", "DEU"))
        f4 = frame("ts", "Richer countries collect more of their output in tax, but with a wide spread", f"{len(pts_)} countries. Tax revenue: latest figure from {SINCE}; GDP per person: World Bank, {GDP_Y} (current US dollars).", sc,
                   table(["Country", "GDP per person, US$", "Tax, % of GDP"], [[e(p["name"].split(":")[0]), f"{p['x']:,.0f}", f"{p['y']:.1f}%"] for p in sorted(pts_, key=lambda p: -p["y"])], num_cols=(1, 2)),
                   f"The correlation between the logarithm of GDP per person and tax revenue is {r:.2f}. Many low-income countries collect under 15% of GDP; many rich ones more than 25%.")
        f5, drows = rank_frame("db", "debt", lambda drows: f"Of {len(drows)} reporting countries, {e(drows[0][0]['name'])} owes the most: {drows[0][2]:.0f}% of GDP", src("debt") + f" Central government debt, latest figure from {SINCE} on, {{}} countries of a million people or more (most countries do not report it to the World Bank); the highest 12 only.", lambda v: f"{v:.0f}%", n=12, both=False, take="Gross central-government debt, not net of what the government owns; and only the countries that report it appear, so this is not a ranking of the world.")
        body = f"""{head("Government", "What governments spend, collect and owe", "Governments raise money in tax, spend it on armies and services, and borrow the difference. Each chart is a share of GDP, so a big country and a small one can be compared.")}
<section class="section wrap">
{f1}
{f2}
{f3}
{f4}
{f5}
  <p class="source">World Bank, World Development Indicators; SIPRI; IMF Government Finance Statistics. <a href="data.html#government">What was repaired</a></p>
</section>"""
        return layout("government", "Government Spending, Tax and Debt by Country · MacroEconomics",
                      f"Military spending since 1960, tax revenue for {len(trows)} countries, tax against income, and central government debt as a share of GDP.", body, crumb="Government")

    # ================= living
    def page_living():
        out = []
        ser = series_lines("life", 1960)
        w = dict(pts("WLD", "life", 1960))
        ly = max(w)
        hi, lo = dict(pts("XD", "life")), dict(pts("XM", "life"))
        c1 = lines(ser, f"Life expectancy at birth, years, 1960 to {ly}: " + "; ".join(f"{s['name']} {s['pts'][0][1]:.0f} in 1960, {s['pts'][-1][1]:.0f} in {ly}" for s in ser) + ".",
                   yfmt=lambda v: f"{v:g}", lfmt=lambda v: f"{v:.0f}", xticks=[1960, 1980, 2000, ly], ylo=30, yhi=85)
        t1 = tbl_years(B, ser, [1960, 1970, 1980, 1990, 2000, 2010, 2019, 2020, 2021, ly], lambda v: f"{v:.1f}")
        out.append(frame("lf", f"World life expectancy rose from {w[1960]:.0f} to {w[ly]:.0f} years between 1960 and {ly}", src("life") + " The axis starts at 30.", c1, t1,
                         f"The gap between high-income and low-income countries was {hi[1960] - lo[1960]:.0f} years in 1960 and is {hi[ly] - lo[ly]:.0f} years in {ly}. The world fell from {w[2019]:.1f} in 2019 to {w[2021]:.1f} in 2021."))
        lr = year_rank("life", ly, minpop=False)
        lt, lb = lr[:12], lr[-12:][::-1]
        c2 = bars([{"label": c["name"], "value": v, "red": False} for c, v in lt] + [{"label": c["name"], "value": v, "red": True} for c, v in reversed(lb)],
                  f"Life expectancy at birth in {ly}, years: the 12 highest, led by {lt[0][0]['name']} at {lt[0][1]:.1f}, and the 12 lowest, ending with {lb[0][0]['name']} at {lb[0][1]:.1f}.", fmt=lambda v: f"{v:.1f}", pid="lx")
        t2 = table(["Country", f"Life expectancy, {ly}"], [[e(c["name"]), f"{v:.1f}"] for c, v in lt + lb[::-1]], num_cols=(1,))
        out.append(frame("lx", f"A baby born in {e(lt[0][0]['name'])} can expect {lt[0][1]:.0f} years; in {e(lb[0][0]['name'])}, {lb[0][1]:.0f}", src("life") + f" {ly}, {len(lr)} countries.", c2, t2, f"{lt[0][1] - lb[0][1]:.0f} years apart."))
        ser = series_lines("u5", 1990)
        u = dict(pts("WLD", "u5", 1990))
        uy = max(u)
        c3 = lines(ser, f"Deaths of children under five per 1,000 live births, 1990 to {uy}: world {u[1990]:.0f} in 1990, {u[uy]:.0f} in {uy}.", yfmt=lambda v: f"{v:g}", lfmt=lambda v: f"{v:.0f}", xticks=[1990, 2000, 2010, uy])
        t3 = tbl_years(B, ser, [1990, 2000, 2010, 2020, uy], lambda v: f"{v:.0f}")
        out.append(frame("u5", f"Deaths of children under five fell from {u[1990]:.0f} to {u[uy]:.0f} per 1,000 births between 1990 and {uy}", src("u5") + " UN Inter-agency Group for Child Mortality Estimation.", c3, t3,
                         f"That is {u[1990] / u[uy]:.1f} times fewer. In low-income countries it is still {dict(pts('XM', 'u5'))[uy]:.0f}, in high-income countries {dict(pts('XD', 'u5'))[uy]:.0f}."))
        ser = series_lines("fert", 1960)
        fw = dict(pts("WLD", "fert", 1960))
        fy = max(fw)
        c4 = lines(ser, f"Births per woman, 1960 to {fy}: world {fw[1960]:.1f} in 1960, {fw[fy]:.1f} in {fy}.", yfmt=lambda v: f"{v:g}", lfmt=lambda v: f"{v:.1f}", xticks=[1960, 1980, 2000, fy], ylo=0, hline=2.1)
        t4 = tbl_years(B, ser, [1960, 1970, 1980, 1990, 2000, 2010, 2020, fy], lambda v: f"{v:.2f}")
        below = sum(1 for c in COUNTRIES if wat(c["code"], "fert", fy) is not None and wat(c["code"], "fert", fy) < 2.1)
        nf = sum(1 for c in COUNTRIES if wat(c["code"], "fert", fy) is not None)
        out.append(frame("fe", f"Women have {fw[fy]:.1f} children on average, down from {fw[1960]:.1f} in 1960", src("fert") + " The dashed line is 2.1, roughly what keeps a population steady without migration.", c4, t4,
                         f"In {fy}, {below} of {nf} countries were below 2.1."))
        ser = series_lines("net", 2005)
        nw = dict(pts("WLD", "net", 2005))
        ny = max(nw)
        c5 = lines(ser, f"Internet users as percent of population, 2005 to {ny}: world {nw[2005]:.0f}% in 2005, {nw[ny]:.0f}% in {ny}; low income {dict(pts('XM', 'net'))[ny]:.0f}% in {ny}.", yfmt=lambda v: f"{v:g}%", lfmt=lambda v: f"{v:.0f}%", xticks=[2005, 2010, 2015, ny], ylo=0, yhi=100)
        t5 = tbl_years(B, ser, [2005, 2010, 2015, 2020, ny], lambda v: f"{v:.0f}%")
        out.append(frame("nt", f"Internet users rose from {nw[2005]:.0f}% to {nw[ny]:.0f}% of the world's people between 2005 and {ny}", src("net") + " ITU estimates of people who used the internet in the previous three months.", c5, t5,
                         f"In low-income countries it is {dict(pts('XM', 'net'))[ny]:.0f}%; in high-income countries {dict(pts('XD', 'net'))[ny]:.0f}%."))
        er = [(c, y, v) for c, y, v in sorted(latest_rank("elec", 2020), key=lambda t: t[2])]
        c6 = bars([{"label": c["name"], "value": v, "red": True, "note": noteyear(y, 2024)} for c, y, v in er[:12][::-1]],
                  f"Share of the population with electricity, latest figure from 2020, the 12 lowest of {len(er)} countries: " + "; ".join(f"{c['name']} {v:.0f}%" for c, y, v in er[:4]) + ".", fmt=lambda v: f"{v:.0f}%", pid="el")
        t6 = table(["Country", "Year", "Population with electricity"], [[e(c["name"]), str(y), f"{v:.0f}%"] for c, y, v in er[:12]], num_cols=(1, 2))
        n50 = sum(1 for c, y, v in er if v < 50)
        out.append(frame("el", f"In {e(er[0][0]['name'])}, only {er[0][2]:.0f}% of people have electricity", src("elec") + f" Latest figure from 2020 on, {len(er)} countries of a million people or more; the lowest 12 shown.", c6, t6,
                         f"{n50} of the {len(er)} countries are below 50%."))
        f7, grows = rank_frame("gi", "gini", lambda grows: f"{e(grows[0][0]['name'])} is the most unequal of {len(grows)} surveyed countries (Gini {grows[0][2]:.0f}); {e(grows[-1][0]['name'])} the most equal ({grows[-1][2]:.0f})", src("gini") + f" Household surveys; each country's latest figure from 2010 on, {{}} countries of a million people or more; years differ by country. 0 is perfect equality, 100 is one person holding everything.", lambda v: f"{v:.0f}", n=12, since=2010, take="Surveys differ in whether they measure income or consumption, which tends to give a lower Gini for consumption, so compare countries with care.")
        out.append(f7)
        pv = latest_rank("poverty", SINCE)
        c8 = bars([{"label": c["name"], "value": v, "red": True, "note": noteyear(y, 2024)} for c, y, v in pv[:12]],
                  f"Share of the population living on less than $3.00 a day (2021 prices), latest figure from {SINCE}, the 12 highest of {len(pv)} countries: " + "; ".join(f"{c['name']} {v:.0f}%" for c, y, v in pv[:4]) + ".", fmt=lambda v: f"{v:.0f}%", pid="pv")
        t8 = table(["Country", "Year", "Below $3.00 a day"], [[e(c["name"]), str(y), f"{v:.0f}%"] for c, y, v in pv[:12]], num_cols=(1, 2))
        out.append(frame("pv", f"In {e(pv[0][0]['name'])}, {pv[0][2]:.0f}% of people live on under $3.00 a day", src("poverty") + f" Household surveys; latest figure from {SINCE}, {len(pv)} countries of a million people or more; years differ by country; the 12 highest shown.", c8, t8,
                         f"{sum(1 for c, y, v in pv if v >= 20)} of the {len(pv)} countries have a fifth or more of their people below that line."))
        body = f"""{head("Living standards", "How long people live, and what they have", "Output per person only tells part of the story. These charts follow how long people live, how many children survive, who has electricity and internet, and how evenly income is shared.")}
<section class="section wrap">
{"".join(out)}
  <p class="source">World Bank, World Development Indicators; each figure names the organisation behind it. <a href="data.html#living">What was repaired</a></p>
</section>"""
        return layout("living", "Living Standards: Life Expectancy, Child Deaths, Inequality and Poverty · MacroEconomics",
                      f"Life expectancy since 1960 and by country, child mortality, fertility, internet and electricity access, income inequality and poverty from World Bank data.", body, crumb="Living standards")

    # ================= work
    def page_work():
        out = []
        ser = series_lines("unemp", 1991)
        w = dict(pts("WLD", "unemp", 1991))
        uy = max(w)
        pk = max(w, key=w.get)
        c1 = lines(ser, f"Unemployment, percent of the labour force (ILO modelled), 1991 to {uy}: world {w[pk]:.1f}% at its peak in {pk}, {w[uy]:.1f}% in {uy}.", yfmt=lambda v: f"{v:g}%", lfmt=lambda v: f"{v:.1f}%", xticks=[1991, 2000, 2010, uy], ylo=0)
        t1 = tbl_years(B, ser, [1991, 2000, 2010, 2019, 2020, 2021, uy], lambda v: f"{v:.1f}%")
        out.append(frame("un", f"World unemployment peaked at {w[pk]:.1f}% in {pk} and was {w[uy]:.1f}% in {uy}", src("unemp") + " Modelled estimates, so every country is on the same definition.", c1, t1,
                         f"High-income countries: {dict(pts('XD', 'unemp'))[uy]:.1f}%; low-income: {dict(pts('XM', 'unemp'))[uy]:.1f}%."))
        f2, rows = rank_frame("ur", "unemp", lambda rows: f"{e(rows[0][0]['name'])} has the highest unemployment, {rows[0][2]:.0f}%; {e(rows[-1][0]['name'])} the lowest, {rows[-1][2]:.1f}%", src("unemp") + f" Each country's latest figure from {SINCE} on, {{}} countries of a million people or more.", lambda v: f"{v:.0f}%", n=12, take="These are modelled ILO estimates on one definition; a country's own survey can give a different number.")
        out.append(f2)
        f3, yrows = rank_frame("yu", "youth", lambda yrows: f"Youth unemployment is {yrows[0][2]:.0f}% in {e(yrows[0][0]['name'])}", src("youth") + f" Share of the labour force aged 15 to 24 without work; latest figure from {SINCE} on, {{}} countries of a million people or more; the highest 12 only.", lambda v: f"{v:.0f}%", n=12, both=False)
        out.append(f3)
        fp, mpp = dict(pts("WLD", "fpart", 1990)), dict(pts("WLD", "mpart", 1990))
        py = max(fp)
        ser = [{"name": "Men", "pts": pts("WLD", "mpart", 1990)}, {"name": "Women", "pts": pts("WLD", "fpart", 1990), "red": True}]
        c4 = lines(ser, f"World labour force participation of people aged 15 and over, percent, 1990 to {py}: women {fp[1990]:.0f}% in 1990 and {fp[py]:.0f}% in {py}; men {mpp[1990]:.0f}% and {mpp[py]:.0f}%.", yfmt=lambda v: f"{v:g}%", lfmt=lambda v: f"{v:.0f}%", xticks=[1990, 2000, 2010, py], ylo=0, yhi=100)
        t4 = tbl_years(B, ser, [1990, 2000, 2010, 2020, py], lambda v: f"{v:.0f}%")
        out.append(frame("pa", f"{mpp[py]:.0f}% of men and {fp[py]:.0f}% of women are in the world's labour force", src("fpart", "mpart") + " ILO modelled estimates; people aged 15 and over who work or look for work.", c4, t4,
                         f"The gap was {mpp[1990] - fp[1990]:.0f} points in 1990 and {mpp[py] - fp[py]:.0f} points in {py}."))
        gaps = []
        for c in COUNTRIES:
            if not big(c):
                continue
            a, b = wlast(c["code"], "fpart", SINCE), wlast(c["code"], "mpart", SINCE)
            if a and b and a[0] == b[0]:
                gaps.append((c, a[0], b[1] - a[1], a[1], b[1]))
        gaps.sort(key=lambda t: -t[2])
        gt = gaps[:12]
        c5 = bars([{"label": c["name"], "value": g, "red": True, "note": noteyear(y, 2025)} for c, y, g, f_, m_ in gt],
                  f"Gap in labour force participation, men minus women, percentage points, latest from {SINCE}, the 12 widest of {len(gaps)} countries: " + "; ".join(f"{c['name']} {g:.0f}" for c, y, g, f_, m_ in gt[:4]) + ".", fmt=lambda v: f"{v:.0f} pts", pid="gp")
        t5 = table(["Country", "Year", "Women", "Men", "Gap, points"], [[e(c["name"]), str(y), f"{f_:.0f}%", f"{m_:.0f}%", f"{g:.0f}"] for c, y, g, f_, m_ in gt], num_cols=(1, 2, 3, 4))
        out.append(frame("gg", f"In {e(gt[0][0]['name'])}, {gt[0][4]:.0f}% of men but {gt[0][3]:.0f}% of women are in the labour force", src("fpart", "mpart") + f" Latest year from {SINCE} for which both exist, {len(gaps)} countries of a million people or more; the 12 widest gaps.", c5, t5,
                         f"The median gap across the {len(gaps)} countries is {sorted(g for c, y, g, f_, m_ in gaps)[len(gaps) // 2]:.0f} points."))
        # structure
        sh = {k: dict(pts("WLD", k, 1980)) for k in ("agri", "ind", "serv")}
        sy = max(y for y in sh["serv"] if y in sh["agri"] and y in sh["ind"])
        ser = [{"name": "Services", "pts": [(y, v) for y, v in sorted(sh["serv"].items())]}, {"name": "Industry", "pts": [(y, v) for y, v in sorted(sh["ind"].items())]},
               {"name": "Agriculture", "pts": [(y, v) for y, v in sorted(sh["agri"].items())], "red": True}]
        c6 = lines(ser, f"Share of world value added by sector, percent, 1980 to {sy}: agriculture {sh['agri'][min(sh['agri'])]:.0f}% to {sh['agri'][sy]:.0f}%, industry {sh['ind'][min(sh['ind'])]:.0f}% to {sh['ind'][sy]:.0f}%, services {sh['serv'][min(sh['serv'])]:.0f}% to {sh['serv'][sy]:.0f}%.",
                   yfmt=lambda v: f"{v:g}%", lfmt=lambda v: f"{v:.0f}%", xticks=[1980, 1995, 2010, sy], ylo=0)
        t6 = tbl_years(B, ser, [y for y in (1986, 1990, 2000, 2010, 2020, sy) if all(y in dict(s["pts"]) for s in ser)], lambda v: f"{v:.1f}%")
        out.append(frame("sx", f"Services produce {sh['serv'][sy]:.0f}% of the world's output, industry {sh['ind'][sy]:.0f}% and farming {sh['agri'][sy]:.0f}% ({sy})", src("agri", "ind", "serv") + " Value added as a share of GDP; the three do not sum to exactly 100 because of taxes and rounding.", c6, t6,
                         f"Farming's share fell from {sh['agri'][min(sh['agri'])]:.0f}% in {min(sh['agri'])}."))
        ay = min(complete_year("agri"), GDP_Y)
        pl = []
        for c in COUNTRIES:
            v, g = wat(c["code"], "agri", ay), mp_.gdp_pc(c, ay) if at(c, "gdp", ay) and at(c, "pop", ay) else None
            if v is not None and g and big(c) and v > 0:
                pl.append({"x": g, "y": v, "code": c["code"], "name": f"{c['name']}: farming {v:.0f}% of GDP, ${g:,.0f} per person"})
        r = corr([math.log10(p["x"]) for p in pl], [p["y"] for p in pl])
        hi = max(pl, key=lambda p: p["y"])
        sc = scatter(pl, f"Agriculture's share of GDP against GDP per person, {ay}, log scale, {len(pl)} countries; highest {hi['name']}; correlation {r:.2f}.", f"GDP per person, {ay} (US dollars, log scale)", "Agriculture, % of GDP", label_codes=(hi["code"], "USA", "IND", "CHN", "NGA"))
        out.append(frame("ag", "The poorer the country, the more of its output is farming", f"{len(pl)} countries of a million people or more, {ay}: agriculture, forestry and fishing value added, % of GDP, against GDP per person.", sc,
                         table(["Country", "GDP per person, US$", "Farming, % of GDP"], [[e(p["name"].split(":")[0]), f"{p['x']:,.0f}", f"{p['y']:.1f}%"] for p in sorted(pl, key=lambda p: -p["y"])], num_cols=(1, 2)),
                         f"The correlation between the logarithm of GDP per person and farming's share is {r:.2f}."))
        body = f"""{head("Work", "Jobs, who does them, and what economies are made of", "These charts follow who has a job, who is looking for one, how many women are in the workforce, and whether an economy is mostly farms, factories or services.")}
<section class="section wrap">
{"".join(out)}
  <p class="source">World Bank, World Development Indicators; International Labour Organization modelled estimates. <a href="data.html#work">What was repaired</a></p>
</section>"""
        return layout("work", "Work: Unemployment, Women in the Workforce and the Makeup of Economies · MacroEconomics",
                      f"World and country unemployment, youth unemployment, men's and women's labour force participation, and the shares of agriculture, industry and services, from World Bank and ILO data.", body, crumb="Work")

    # ================= rates
    def page_rates():
        y10 = MK_W["us10y"]
        cpi = MK["us_cpi"]
        ks = [k for k in sorted(y10) if k in cpi]
        yoy = {k: (cpi[k] / cpi[f"{int(k[:4]) - 1}-{k[5:]}"] - 1) * 100 for k in ks if f"{int(k[:4]) - 1}-{k[5:]}" in cpi}
        yk = sorted(y10)
        pk = max(yk, key=lambda k: y10[k])
        lk = yk[-1]
        ser = [{"name": "10-year yield", "pts": [(mo(k), y10[k]) for k in yk], "red": True}, {"name": "Inflation, prior 12 months", "pts": [(mo(k), yoy[k]) for k in sorted(yoy) if k >= yk[0]]}]
        c1 = lines(ser, f"US 10-year Treasury yield and CPI inflation over the previous twelve months, percent, {yk[0]} to {lk}: the yield peaked at {y10[pk]:.2f}% in {fm(pk)} and was {y10[lk]:.2f}% in {fm(lk)}.",
                   yfmt=lambda v: f"{v:g}%", lfmt=lambda v: f"{v:.1f}%", xticks=[1960, 1980, 2000, 2020], gap=0.5, ylo=-3)
        t1 = B.table(["Month", "10-year yield", "Inflation, prior 12 months"], [[k, f"{y10[k]:.2f}%", f"{yoy[k]:.1f}%" if k in yoy else ""] for k in ("1953-04", "1960-01", "1970-01", "1981-09", "1990-01", "2000-01", "2010-01", "2020-08", "2022-01", lk)], num_cols=(1, 2))
        f1 = frame("y10", f"The US 10-year yield peaked at {y10[pk]:.1f}% in {fm(pk)}, and was {y10[lk]:.1f}% in {fm(lk)}", f"Federal Reserve via FRED series GS10 (monthly average of the constant-maturity yield), from the Open Knowledge Foundation's <code>bond-yields-us-10y</code> (PDDL); inflation from the BLS CPI on the Markets page.", c1, t1,
                   f"The yield is the interest the US government pays to borrow for ten years. It was {y10[yk[0]]:.2f}% in {fm(yk[0])}.")
        real = [(k, y10[k] - yoy[k]) for k in sorted(yoy) if k in y10]
        worst, best = min(real, key=lambda t: t[1]), max(real, key=lambda t: t[1])
        c2 = lines([{"name": "Real yield", "pts": [(mo(k), v) for k, v in real], "red": True}], f"Ten-year Treasury yield minus the previous twelve months' inflation, percentage points, {real[0][0]} to {real[-1][0]}: lowest {worst[1]:.1f} in {fm(worst[0])}, highest {best[1]:.1f} in {fm(best[0])}.",
                   yfmt=lambda v: f"{v:g}", lfmt=lambda v: f"{v:.1f}", xticks=[1960, 1980, 2000, 2020], gap=0.5, hline=0)
        t2 = B.table(["Month", "Yield minus inflation, points"], [[k, f"{v:+.1f}"] for k, v in real if k[5:] == "01" and int(k[:4]) % 10 == 0] + [[real[-1][0], f"{real[-1][1]:+.1f}"]], num_cols=(1,))
        neg_share = sum(1 for k, v in real if v < 0) / len(real) * 100
        f2 = frame("ry", f"Ten-year lenders earned less than the past year's inflation in {neg_share:.0f}% of months; the worst was {fm(worst[0])}", "Computed here: the monthly 10-year yield minus the year-on-year change in the US CPI for the same month. It is a look-back measure (inflation that has happened), not the market's expectation of inflation.", c2, t2,
                   f"Highest {best[1]:+.1f} points in {fm(best[0])}; lowest {worst[1]:+.1f} in {fm(worst[0])}.")
        hp = MK_W["house"]
        hk = [k for k in sorted(hp) if k in cpi]
        base = hk[0]
        nom = [(mo(k), hp[k] / hp[base] * 100) for k in hk]
        rl = [(mo(k), hp[k] / cpi[k] / (hp[base] / cpi[base]) * 100) for k in hk]
        c3 = lines([{"name": "Nominal", "pts": nom}, {"name": "After inflation", "pts": rl, "red": True}], f"US house price index rebased to {base} = 100, {base} to {hk[-1]}: nominal {nom[-1][1]:.0f}, after inflation {rl[-1][1]:.0f}.",
                   yfmt=lambda v: f"{v:g}", lfmt=lambda v: f"{v:.0f}", xticks=[1980, 1990, 2000, 2010, 2020], ylo=0, gap=0.5)
        t3 = B.table(["Month", "Nominal (1975-01 = 100)", "After inflation (1975-01 = 100)"], [[k, f"{hp[k] / hp[base] * 100:.0f}", f"{hp[k] / cpi[k] / (hp[base] / cpi[base]) * 100:.0f}"] for k in ("1975-01", "1980-01", "1990-01", "2000-01", "2006-07", "2012-02", "2020-01", hk[-1])], num_cols=(1, 2))
        lo_real = min(rl, key=lambda t: t[1])
        f3 = frame("hp", f"US house prices rose {nom[-1][1] / 100:.1f} times between {fm(base)} and {fm(hk[-1])}; after inflation, {rl[-1][1] / 100:.1f} times", "S&P CoreLogic Case-Shiller national home price index (not seasonally adjusted) via the Open Knowledge Foundation's <code>house-prices-us</code> (PDDL); deflated by the US CPI on the Markets page (computed here).", c3, t3,
                   f"After inflation the index peaked at {max(rl, key=lambda t: t[1])[1]:.0f} in {fm(max(rl, key=lambda t: t[1])[0])}; its lowest was {lo_real[1]:.0f} in {fm(lo_real[0])}.")
        body = f"""{head("Rates", "What borrowing costs, and what homes cost", "The interest on a ten-year government loan sets the price of most borrowing. Taking inflation off shows whether a lender really gained. House prices need the same adjustment to be compared across decades.")}
<section class="section wrap">
{f1}
{f2}
{f3}
  <p class="source">Federal Reserve (FRED); S&amp;P CoreLogic Case-Shiller; BLS; Open Knowledge Foundation. <a href="data.html#rates">What was repaired</a></p>
</section>"""
        return layout("rates", "US Interest Rates and House Prices Since 1953 · MacroEconomics",
                      f"The US 10-year Treasury yield since 1953 against inflation, the real yield, and US house prices since 1975, before and after inflation.", body, crumb="Rates")

    # ================= warming
    def page_warming():
        t = {int(k): v for k, v in MK_W["temp"]["GISTEMP"].items()}
        ty0, ty1 = min(t), max(t)
        wm = sorted(t, key=lambda y: -t[y])
        top10 = wm[:10]
        since15 = sum(1 for y in top10 if y >= 2015)
        c1 = lines([{"name": "Anomaly", "pts": sorted(t.items()), "red": True}], f"Global temperature anomaly against the 1951 to 1980 average, degrees Celsius, NASA GISTEMP, {ty0} to {ty1}: {t[ty0]:+.2f} in {ty0}, warmest {t[wm[0]]:+.2f} in {wm[0]}, {t[ty1]:+.2f} in {ty1}.",
                   yfmt=lambda v: f"{v:+g}°" if v else "0°", lfmt=lambda v: f"{v:+.2f}°", xticks=[1880, 1920, 1960, 2000, ty1], hline=0, gap=1.5)
        t1 = B.table(["Year", "Anomaly, °C"], [[str(y), f"{t[y]:+.2f}"] for y in (1880, 1900, 1920, 1940, 1960, 1980, 2000, 2010, 2015, 2020, 2023, 2024, ty1)] , num_cols=(1,))
        f1 = frame("tm", f"{wm[0]} is the warmest year in NASA's record, {t[wm[0]]:+.2f} °C against 1951–1980; {'all ten' if since15 == 10 else str(since15) + ' of the ten'} of the warmest years are since 2015", "NASA GISS GISTEMP global annual mean anomaly, via the Open Knowledge Foundation's <code>global-temp</code> (PDDL). The baseline is 1951 to 1980, so zero is not 'pre-industrial'.", c1, t1,
                   f"The ten warmest years in this series: {', '.join(str(y) for y in sorted(top10))}.")
        dec = defaultdict(list)
        for y, v in t.items():
            dec[y // 10 * 10].append(v)
        drows = [(d, sum(v) / len(v), len(v)) for d, v in sorted(dec.items())]
        c2 = bars([{"label": f"{d}s" + (f" ({n} yrs)" if n < 10 else ""), "value": v, "red": d >= 2000} for d, v, n in drows],
                  f"Average temperature anomaly by decade, °C against 1951 to 1980: " + "; ".join(f"{d}s {v:+.2f}" for d, v, n in drows) + ".", fmt=lambda v: f"{v:+.2f}°", signed=True, pid="dc")
        t2 = table(["Decade", "Years", "Average anomaly, °C"], [[f"{d}s", str(n), f"{v:+.2f}"] for d, v, n in drows], num_cols=(1, 2))
        f2 = frame("dc", f"The {drows[-1][0]}s so far average {drows[-1][1]:+.2f} °C, against {drows[0][1]:+.2f} °C in the {drows[0][0]}s", "Decade averages computed here from the GISTEMP annual anomalies; the last decade is incomplete and marked with its years.", c2, t2,
                   f"Every decade since the {min(d for d, v, n in drows if all(drows[i][1] < drows[i + 1][1] for i in range(len(drows) - 1) if drows[i][0] >= d))}s has been warmer than the one before.")
        s = MK_W["sea"]
        sy = sorted(int(k) for k in s)
        mm = {y: s[str(y)] * 25.4 for y in sy}
        c3 = lines([{"name": "Sea level", "pts": sorted(mm.items()), "red": True}], f"Global average sea level relative to 1880, millimetres, {sy[0]} to {sy[-1]}: {mm[sy[-1]]:.0f} mm in {sy[-1]}.", yfmt=lambda v: f"{v:g}", lfmt=lambda v: f"{v:.0f} mm", xticks=[1880, 1920, 1960, sy[-1]], ylo=0, gap=1.5)
        t3 = B.table(["Year", "Sea level vs 1880, mm"], [[str(y), f"{mm[y]:.0f}"] for y in (1880, 1900, 1920, 1940, 1960, 1980, 2000, sy[-1])], num_cols=(1,))
        f3 = frame("sl", f"Sea level rose {mm[sy[-1]]:.0f} mm between {sy[0]} and {sy[-1]} in the EPA's compilation", "US EPA, Climate Change Indicators, from CSIRO tide-gauge reconstruction and satellite series, via the Open Knowledge Foundation's <code>sea-level-rise</code> (PDDL). Inches in the file, converted at 25.4 mm. The series ends in 2013.", c3, t3,
                   f"That is {mm[sy[-1]] / (sy[-1] - sy[0]):.1f} mm a year on average; it is a shorter record than the temperature series because the file ends in {sy[-1]}.")
        body = f"""{head("Warming", "How much the world has warmed, and the sea with it", "These are the two longest global measures of a changing climate: average temperature, and the height of the sea. Both are measured against a past baseline, so zero means 'the same as then'.")}
<section class="section wrap">
{f1}
{f2}
{f3}
  <p class="source">NASA GISS; US EPA / CSIRO; Open Knowledge Foundation. CO2 and emissions are on the <a href="climate.html">Climate</a> page. <a href="data.html#climate">What was repaired</a></p>
</section>"""
        return layout("warming", "Global Temperature and Sea Level Since 1880 · MacroEconomics",
                      f"NASA's global temperature anomaly {ty0} to {ty1}, decade averages, and sea level rise since 1880.", body, crumb="Warming")

    # ================= hub
    def page_world():
        cards = []
        gw = dict(pts("WLD", "growth", 1961))
        cards.append(("growth.html", "Growth", f"{gw[2020]:.1f}%", f"world real GDP growth in 2020; the world's output fell in {' and '.join(str(y) for y, v in sorted(gw.items()) if v < 0)} only."))
        tw = dict(pts("WLD", "trade", 1970))
        cards.append(("trade.html", "Trade", f"{max(tw.values()):.0f}%", f"of world GDP was trade at the {max(tw, key=tw.get)} peak, up from {tw[1970]:.0f}% in 1970."))
        mw = dict(pts("WLD", "mil", 1960))
        cards.append(("government.html", "Government", f"{mw[max(mw)]:.1f}%", f"of world GDP went on militaries in {max(mw)}; {mw[1990]:.1f}% in 1990."))
        lw = dict(pts("WLD", "life", 1960))
        cards.append(("living.html", "Living standards", f"{lw[max(lw)]:.0f} yrs", f"world life expectancy in {max(lw)}, from {lw[1960]:.0f} in 1960."))
        uw = dict(pts("WLD", "unemp", 1991))
        cards.append(("work.html", "Work", f"{uw[max(uw)]:.1f}%", f"world unemployment in {max(uw)} (ILO model)."))
        yk = sorted(MK_W["us10y"])
        cards.append(("rates.html", "Rates", f"{MK_W['us10y'][yk[-1]]:.1f}%", f"US 10-year yield in {fm(yk[-1])}; the peak was {max(MK_W['us10y'].values()):.1f}%."))
        tt = {int(k): v for k, v in MK_W["temp"]["GISTEMP"].items()}
        cards.append(("warming.html", "Warming", f"{max(tt.values()):+.2f} °C", f"against 1951–1980 in {max(tt, key=tt.get)}, the warmest year in NASA's record."))
        items = "".join(f'<li><a class="tile" href="{h}"><span class="t-topic">{t}</span><span class="t-fig">{f}</span><span class="t-claim">{c}</span></a></li>' for h, t, f, c in cards)
        used = "".join(f"<tr><th scope=\"row\">{e(m['name'])}</th><td><code>{m['id']}</code></td><td>{e(org(k))}</td><td class=\"num\">{m['lastupdated']}</td></tr>" for k, m in IND.items())
        body = f"""{head("More data", "Society, work and the state", f"Beyond output and prices: how fast economies grow, how they trade, what governments spend and owe, how long people live, how many have jobs, what borrowing costs and how far the world has warmed. {len(IND)} World Bank indicators and four more open datasets, each with its source on the page.")}
<section class="section wrap">
  <ul class="poster wide-poster">{items}</ul>
</section>
<section class="section wrap prose" aria-labelledby="ind-h">
  <h2 id="ind-h">The {len(IND)} World Bank indicators used</h2>
  <p>Each is fetched by <code>_src/fetch_world.py</code> through the World Bank's public API, kept unchanged in <code>_src/raw/world/</code> with the indicator's own metadata, and described on <a href="data.html#world">About the data</a>.</p>
  <div class="table-wrap" role="region" aria-label="World Bank indicators used" tabindex="0"><table><thead><tr><th scope="col">Indicator</th><th scope="col">Code</th><th scope="col">Compiled from</th><th scope="col" class="num">Updated</th></tr></thead><tbody>{used}</tbody></table></div>
</section>"""
        return layout("world", "More Data: Growth, Trade, Government, Living Standards, Work, Rates and Warming · MacroEconomics",
                      f"{len(IND)} World Bank indicators and four open datasets on growth, trade, government finance, living standards, work, interest rates, house prices, temperature and sea level.", body, crumb="More data")

    MK_W = WD["markets"]
    return {"growth": page_growth, "trade": page_trade, "government": page_government, "living": page_living, "work": page_work,
            "rates": page_rates, "warming": page_warming, "world": page_world}


def long_csv():
    keys = list(IND)
    rows = ["code,country,region,year," + ",".join(keys)]
    for c in COUNTRIES:
        ws = WC.get(c["code"], {"s": {}})["s"]
        ys = set()
        for k in keys:
            s = ws.get(k)
            if s:
                ys.update(s["y0"] + i for i, v in enumerate(s["v"]) if v is not None)
        for y in sorted(ys):
            rows.append(",".join([c["code"], '"' + c["name"].replace('"', '""') + '"', '"' + c["region"] + '"', str(y)] + ["" if wat(c["code"], k, y) is None else repr(wat(c["code"], k, y)) for k in keys]))
    return "\n".join(rows) + "\n"
