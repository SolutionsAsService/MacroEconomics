import type { Metadata } from 'next';
import { MARKET, fmt } from '@/lib/data';

export const metadata: Metadata = {
  title: 'US market returns since 1927',
  description: `${MARKET.annual_count} annual US market returns from the Kenneth R. French Data Library, charted with the source stated.`,
};

function Chart() {
  const w = 1000, h = 360, zero = 200, scale = 3;
  const step = w / MARKET.annual.length;
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`Annual US market returns, ${MARKET.first_year} to ${MARKET.last_year}, as bars above and below zero.`}>
        <line className="g-base" x1="0" x2={w} y1={zero} y2={zero} />
        {MARKET.annual.map((r, i) => {
          const bar = Math.abs(r.market_return) * scale;
          return (
            <rect key={r.year} className={r.market_return < 0 ? 'g-red' : 'g-ink'}
              x={i * step} y={r.market_return >= 0 ? zero - bar : zero}
              width={Math.max(step - 1, 1)} height={bar}>
              <title>{r.year}: {fmt(r.market_return, 2)}%</title>
            </rect>
          );
        })}
        <text className="lbl" x="0" y={h - 8}>{MARKET.first_year}</text>
        <text className="lbl" x={w} y={h - 8} textAnchor="end">{MARKET.last_year}</text>
      </svg>
    </div>
  );
}

export default function MarketReturns() {
  return (
    <>
      <section className="hero wrap">
        <p className="kicker">Market returns</p>
        <h1>A century of US market returns</h1>
        <p className="lede">
          Each bar is one year&apos;s total return on the US market, in percent. Bars below the line
          are years the market fell. These are nominal returns, before costs and taxes.
        </p>
        <dl className="stats">
          <div><dt>Years</dt><dd>{MARKET.annual_count}</dd></div>
          <div><dt>Mean return</dt><dd>{fmt(MARKET.mean_return)}%</dd></div>
          <div><dt>Positive years</dt><dd>{MARKET.positive_years}</dd></div>
          <div><dt>Best year</dt><dd>{fmt(MARKET.best.market_return)}%</dd></div>
          <div><dt>Worst year</dt><dd>{fmt(MARKET.worst.market_return)}%</dd></div>
        </dl>
      </section>

      <section className="band wrap">
        <h2>Annual total market return, percent</h2>
        <Chart />
        <p className="source">
          {MARKET.source}. {MARKET.licence}. {MARKET.annual_count} annual rows;{' '}
          {MARKET.monthly_count} monthly rows ({MARKET.first_month} to {MARKET.last_month}) are in
          the source but not charted here. Not investment advice; not inflation-adjusted.
        </p>
        <p>
          The best year was {fmt(MARKET.best.market_return)}% in {MARKET.best.year}; the worst was{' '}
          {fmt(MARKET.worst.market_return)}% in {MARKET.worst.year}. Compounded across all{' '}
          {MARKET.annual_count} years, one dollar becomes {fmt(MARKET.growth_of_1, 0)} dollars before
          costs and taxes. That is arithmetic on the series, not a forecast.
        </p>
      </section>

      <section className="band wrap">
        <h2>Recent years</h2>
        <table className="spec">
          <thead><tr><th scope="col">Year</th><th scope="col" className="num">Market %</th><th scope="col" className="num">Excess %</th><th scope="col" className="num">Risk-free %</th></tr></thead>
          <tbody>
            {MARKET.annual.slice(-15).reverse().map((r) => (
              <tr key={r.year}>
                <th scope="row">{r.year}</th>
                <td className="num">{fmt(r.market_return, 2)}</td>
                <td className="num">{fmt(r.market_excess_return, 2)}</td>
                <td className="num">{fmt(r.risk_free_rate, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}
