"""Two topic pages built from the market datasets, using the same chrome as the
rest of the site. Imported by build.py through make(B)."""
import json
import pathlib

SRC = pathlib.Path(__file__).resolve().parent
M = json.loads((SRC / "data" / "market_returns.json").read_text(encoding="utf-8"))
G = json.loads((SRC / "data" / "gold_prices.json").read_text(encoding="utf-8"))


def bars_svg(values, width=1000, height=360, zero_y=200, scale=3.0):
    """One bar per year around a zero line; negative years in red."""
    n = len(values)
    w = width / n
    parts = [f'<line class="g-base" x1="0" x2="{width}" y1="{zero_y}" y2="{zero_y}"/>']
    for i, (label, v) in enumerate(values):
        h = abs(v) * scale
        x = i * w
        y = zero_y - h if v >= 0 else zero_y
        cls = "g-red" if v < 0 else "g-ink"
        parts.append(f'<rect class="{cls}" x="{x:.2f}" y="{y:.2f}" width="{max(w - 1, 1):.2f}" height="{h:.2f}"><title>{label}: {v:.2f}%</title></rect>')
    parts.append(f'<text class="lbl" x="0" y="{height - 8}">{values[0][0]}</text>')
    parts.append(f'<text class="lbl" x="{width}" y="{height - 8}" text-anchor="end">{values[-1][0]}</text>')
    return f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="Annual US market returns, {values[0][0]} to {values[-1][0]}, drawn as bars above and below zero.">' + "".join(parts) + "</svg>"


def line_svg(values, width=1000, height=360):
    """Annual gold price as a line."""
    lo, hi = 0, max(v for _, v in values) * 1.05
    x0, y0 = values[0][0], values[-1][0]
    def px(y):
        return (y - x0) / (y0 - x0) * width
    def py(v):
        return height - 20 - (v - lo) / (hi - lo) * (height - 30)
    pts = " ".join(f"{px(y):.1f},{py(v):.1f}" for y, v in values)
    return (f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="Annual gold price in US dollars per ounce, {x0} to {y0}.">'
            f'<line class="g-base" x1="0" x2="{width}" y1="{height - 20}" y2="{height - 20}"/>'
            f'<polyline class="g-line" fill="none" points="{pts}"/>'
            f'<text class="lbl" x="0" y="{height - 4}">{x0}</text>'
            f'<text class="lbl" x="{width}" y="{height - 4}" text-anchor="end">{y0}</text>'
            f'<text class="val" x="{width}" y="{py(values[-1][1]) - 8:.1f}" text-anchor="end">${values[-1][1]:,.0f}</text></svg>')


def make(B):
    layout, frame, table, e = B.layout, B.frame, B.table, B.e

    def page_market():
        a = M["annual"]
        best, worst = M["best"], M["worst"]
        take = (f"The mean annual market return is {M['mean_return']:.1f}% across {M['annual_count']} years, "
                f"{M['first_year']} to {M['last_year']}. The best year was {best['market_return']:.1f}% in {best['year']}; "
                f"the worst was {worst['market_return']:.1f}% in {worst['year']}. "
                f"{M['positive_years']} of {M['annual_count']} years were positive.")
        chart = bars_svg([(r["year"], r["market_return"]) for r in a])
        tbl = table(["Year", "Market return %", "Excess return %", "Risk-free %", "SMB %", "HML %"],
                    [[r["year"], f"{r['market_return']:.2f}", f"{r['market_excess_return']:.2f}",
                      f"{r['risk_free_rate']:.2f}", f"{r['smb']:.2f}", f"{r['hml']:.2f}"] for r in a],
                    num_cols=(1, 2, 3, 4, 5))
        source = (f"Annual total market return, percent. {e(M['source'])}. "
                  f"{e(M['licence'])}. {M['annual_count']} annual rows; {M['monthly_count']} monthly rows "
                  f"({M['first_month']} to {M['last_month']}) are in the source but not charted here. "
                  "Nominal returns, before costs and taxes; not inflation-adjusted. "
                  f"<a href=\"{M['source_url']}\">Source</a>")
        body = f"""<header class="page-head wrap">
  <p class="kicker">Market returns</p>
  <h1>A century of US market returns, and the years that broke the average</h1>
  <p class="plain"><strong>In plain words:</strong> each bar is one year's total return on the US market. Bars below the line are years the market fell.</p>
  <p class="warn"><strong>This is not investment advice.</strong> These are historical nominal returns, before costs and taxes, and say nothing about what comes next.</p>
</header>
<section class="section wrap">
{frame('returns', 'Annual market return, percent', source, chart, tbl, take)}
<p>Compounded across all {M['annual_count']} years, one dollar becomes {M['growth_of_1']:,.0f} dollars before costs and taxes. That is an arithmetic consequence of the series, not a forecast.</p>
</section>"""
        return layout("market-returns", "US Market Returns since 1927 · MacroEconomics",
                      f"Annual US market returns from {M['first_year']} to {M['last_year']} from the Kenneth R. French Data Library: {M['annual_count']} years, mean {M['mean_return']:.1f}%, best {best['year']}, worst {worst['year']}.",
                      body, crumb="Market returns")

    def page_gold():
        g = G["annual"]
        peak = G["peak"]
        take = (f"Gold was ${G['first_price']:,.2f} an ounce in {G['first_year']} and ${G['last_price']:,.2f} in {G['last_year']}, "
                f"{G['multiple']:.0f} times as much in nominal dollars. The highest annual price in the series is "
                f"${peak['price']:,.2f} in {peak['year']}.")
        chart = line_svg([(r["year"], r["price"]) for r in g])
        tbl = table(["Year", "US$ per troy ounce"], [[r["year"], f"{r['price']:,.3f}"] for r in g], num_cols=(1,))
        source = (f"Annual average gold price, US dollars per troy ounce. {e(G['source'])}. "
                  f"Licence: {e(G['licence'])}. {G['annual_count']} annual rows; {G['monthly_count']} monthly rows "
                  f"({G['first_month']} to {G['last_month']}) are in the source but not charted here. "
                  "Nominal dollars, not inflation-adjusted; the early years come from a historical price table, not a survey. "
                  f"<a href=\"{G['source_url']}\">Source</a>")
        body = f"""<header class="page-head wrap">
  <p class="kicker">Gold</p>
  <h1>{G['annual_count']} years of gold prices, in dollars an ounce</h1>
  <p class="plain"><strong>In plain words:</strong> the line is the annual average price of one troy ounce of gold in US dollars, from {G['first_year']} to {G['last_year']}.</p>
  <p class="warn"><strong>Nominal dollars.</strong> These prices are not adjusted for inflation, so the long rise is partly the changing value of the dollar.</p>
</header>
<section class="section wrap">
{frame('gold', 'Gold price, US dollars per troy ounce', source, chart, tbl, take)}
<p>The largest one-year rise in the annual series was {G['biggest_rise'][1]:.0f}% in {G['biggest_rise'][0]}; the largest fall was {G['biggest_fall'][1]:.0f}% in {G['biggest_fall'][0]}.</p>
</section>"""
        return layout("gold", "Gold Prices since 1833 · MacroEconomics",
                      f"Annual gold prices from {G['first_year']} to {G['last_year']} from the World Bank Pink Sheet and a historical price table, charted with the source and licence stated.",
                      body, crumb="Gold")

    return {"market-returns": page_market, "gold": page_gold}
