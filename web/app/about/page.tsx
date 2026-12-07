import type { Metadata } from 'next';
import { MARKET, GOLD, fmt } from '@/lib/data';

export const metadata: Metadata = {
  title: 'Sources and method',
  description: 'Sources, licences and method for the US market returns and gold prices series.',
};

export default function About() {
  return (
    <>
      <section className="hero wrap">
        <p className="kicker">Sources &amp; method</p>
        <h1>Where the numbers come from</h1>
        <p className="lede">
          Two datasets were downloaded as CSVs into <code>_src/raw/macro/</code> and kept unchanged.
          <code> _src/clean_market.py</code> computes every figure from those files;{' '}
          <code>_src/check_figures.py</code> recomputes each headline figure from the raw CSVs and
          compares it with the built HTML.
        </p>
      </section>

      <section className="band wrap">
        <h2>US market returns</h2>
        <table className="spec">
          <tbody>
            <tr><th scope="row">Source</th><td>{MARKET.source}</td></tr>
            <tr><th scope="row">Licence</th><td>{MARKET.licence}</td></tr>
            <tr><th scope="row">Files</th><td>us-market-returns-annual.csv, us-market-returns-monthly.csv, datapackage.json</td></tr>
            <tr><th scope="row">Annual rows</th><td>{MARKET.annual_count} ({MARKET.first_year}–{MARKET.last_year})</td></tr>
            <tr><th scope="row">Monthly rows</th><td>{MARKET.monthly_count} ({MARKET.first_month}–{MARKET.last_month})</td></tr>
            <tr><th scope="row">What it is not</th><td>Nominal total returns before costs and taxes; not inflation-adjusted; not investment advice.</td></tr>
          </tbody>
        </table>
      </section>

      <section className="band wrap">
        <h2>Gold prices</h2>
        <table className="spec">
          <tbody>
            <tr><th scope="row">Source</th><td>{GOLD.source}</td></tr>
            <tr><th scope="row">Licence</th><td>{GOLD.licence}</td></tr>
            <tr><th scope="row">Files</th><td>annual.csv, monthly.csv, monthly-processed.csv, datapackage.json</td></tr>
            <tr><th scope="row">Annual rows</th><td>{GOLD.annual_count} ({GOLD.first_year}–{GOLD.last_year})</td></tr>
            <tr><th scope="row">Monthly rows</th><td>{GOLD.monthly_count} ({GOLD.first_month}–{GOLD.last_month})</td></tr>
            <tr><th scope="row">What it is not</th><td>Nominal US dollars per troy ounce, not inflation-adjusted; early years are from a historical price table.</td></tr>
          </tbody>
        </table>
      </section>

      <section className="band wrap">
        <h2>Reproduce it</h2>
        <pre className="chart"><code>{`python _src/fetch_market.py     # re-download the CSVs
python _src/clean_market.py     # compute _src/data/*.json
python _src/build.py            # build the static site
python _src/check_figures.py    # recompute every headline figure
cd web && npm install && npm run build   # export the Next edition into site/next/`}</code></pre>
        <p className="source">
          The compounded dollar figure is the product of (1 + r/100) across all{' '}
          {MARKET.annual_count} annual returns: {fmt(MARKET.growth_of_1, 0)} dollars. The gold
          multiple is {fmt(GOLD.last_price, 2)} ÷ {fmt(GOLD.first_price, 2)} ={' '}
          {fmt(GOLD.multiple, 0)} times. Neither is a forecast.
        </p>
      </section>
    </>
  );
}
