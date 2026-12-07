import Link from 'next/link';
import { MARKET, GOLD, fmt } from '@/lib/data';

export default function Home() {
  return (
    <>
      <section className="hero wrap">
        <p className="kicker">Next.js edition</p>
        <h1>Two long series, read from the source files</h1>
        <p className="lede">
          US market returns from {MARKET.first_year} to {MARKET.last_year}, and gold prices from{' '}
          {GOLD.first_year} to {GOLD.last_year}. Every figure on this site is computed from the
          downloaded CSVs, and each page names its source and licence.
        </p>
        <div className="btn-row">
          <Link className="btn" href="/atlas/">Browse the atlas</Link>
          <Link className="btn" href="/market-returns/">Market returns</Link>
          <Link className="btn" href="/gold/">Gold prices</Link>
        </div>
      </section>

      <section className="band wrap">
        <h2>Two datasets added</h2>
        <div className="grid">
          <article className="card">
            <h3>US market returns</h3>
            <p>
              {MARKET.annual_count} annual observations from the Kenneth R. French Data Library,
              compiled by datasets/us-market-returns. Mean annual return {fmt(MARKET.mean_return)}%;
              {MARKET.monthly_count} monthly rows are also in the source.
            </p>
            <Link href="/market-returns/">Read the series →</Link>
          </article>
          <article className="card">
            <h3>Gold prices</h3>
            <p>
              {GOLD.annual_count} annual prices from the World Bank Pink Sheet and a historical
              price table, compiled by datasets/gold-prices. ${fmt(GOLD.first_price, 2)} an ounce
              in {GOLD.first_year}, ${fmt(GOLD.last_price, 2)} in {GOLD.last_year}.
            </p>
            <Link href="/gold/">Read the series →</Link>
          </article>
        </div>
      </section>

      <section className="band wrap">
        <h2>Atlas datasets</h2>
        <div className="grid">
          {[
            ['/atlas/gambling/', 'Gambling revenue', 'US operator win by state and vertical'],
            ['/atlas/hours/', 'Hours worked', 'Annual hours per worker in 45 countries'],
            ['/atlas/emissions/', 'Emissions', 'Territorial fossil CO2 and EDGAR non-CO2 gases'],
            ['/atlas/internet/', 'Internet users', 'Share of population online, by country'],
            ['/atlas/hdi/', 'Human development', 'The UNDP HDI and its companion indices'],
          ].map(([href, label, blurb]) => (
            <article className="card" key={href}><h3>{label}</h3><p>{blurb}</p><Link href={href}>Read the series →</Link></article>
          ))}
        </div>
      </section>

      <section className="band wrap">
        <h2>How this edition is built</h2>
        <p>
          The Python scripts in <code>_src/</code> clean the raw CSVs into JSON. This Next.js app in{' '}
          <code>web/</code> reads those JSON files and exports static HTML into{' '}
          <code>site/next/</code>, which is committed so the host needs no build step. The original
          static site remains at the root of <code>site/</code>.
        </p>
        <p><Link href="/about/">Sources, licences and method →</Link></p>
      </section>
    </>
  );
}
