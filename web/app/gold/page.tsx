import type { Metadata } from 'next';
import { GOLD, fmt } from '@/lib/data';

export const metadata: Metadata = {
  title: 'Gold prices since 1833',
  description: `${GOLD.annual_count} annual gold prices from the World Bank Pink Sheet and a historical price table, charted in nominal US dollars.`,
};

function Chart() {
  const w = 1000, h = 360;
  const hi = Math.max(...GOLD.annual.map((r) => r.price)) * 1.05;
  const x0 = GOLD.annual[0].year, x1 = GOLD.annual[GOLD.annual.length - 1].year;
  const px = (y: number) => ((y - x0) / (x1 - x0)) * w;
  const py = (v: number) => h - 20 - (v / hi) * (h - 30);
  const points = GOLD.annual.map((r) => `${px(r.year).toFixed(1)},${py(r.price).toFixed(1)}`).join(' ');
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`Annual gold price, US dollars per troy ounce, ${x0} to ${x1}.`}>
        <line className="g-base" x1="0" x2={w} y1={h - 20} y2={h - 20} />
        <polyline className="g-line" fill="none" points={points} />
        <text className="lbl" x="0" y={h - 4}>{x0}</text>
        <text className="lbl" x={w} y={h - 4} textAnchor="end">{x1}</text>
        <text className="val" x={w} y={py(GOLD.last_price) - 8} textAnchor="end">${fmt(GOLD.last_price, 0)}</text>
      </svg>
    </div>
  );
}

export default function Gold() {
  return (
    <>
      <section className="hero wrap">
        <p className="kicker">Gold</p>
        <h1>{GOLD.annual_count} years of gold prices</h1>
        <p className="lede">
          The annual average price of one troy ounce of gold in US dollars, from {GOLD.first_year} to{' '}
          {GOLD.last_year}. Nominal dollars: these prices are not adjusted for inflation.
        </p>
        <dl className="stats">
          <div><dt>Annual rows</dt><dd>{GOLD.annual_count}</dd></div>
          <div><dt>{GOLD.first_year}</dt><dd>${fmt(GOLD.first_price, 2)}</dd></div>
          <div><dt>{GOLD.last_year}</dt><dd>${fmt(GOLD.last_price, 0)}</dd></div>
          <div><dt>Multiple, nominal</dt><dd>{fmt(GOLD.multiple, 0)}×</dd></div>
        </dl>
      </section>

      <section className="band wrap">
        <h2>Gold price, US dollars per troy ounce</h2>
        <Chart />
        <p className="source">
          {GOLD.source}. Licence: {GOLD.licence}. {GOLD.annual_count} annual rows;{' '}
          {GOLD.monthly_count} monthly rows ({GOLD.first_month} to {GOLD.last_month}) are in the
          source but not charted here. The early years come from a historical price table, not a survey.
        </p>
        <p>
          The highest annual price in the series is ${fmt(GOLD.peak.price, 2)} in {GOLD.peak.year}.
          The largest one-year rise in the annual series was {fmt(GOLD.biggest_rise[1], 0)}% in{' '}
          {GOLD.biggest_rise[0]}; the largest fall was {fmt(GOLD.biggest_fall[1], 0)}% in{' '}
          {GOLD.biggest_fall[0]}.
        </p>
      </section>

      <section className="band wrap">
        <h2>Recent years</h2>
        <table className="spec">
          <thead><tr><th scope="col">Year</th><th scope="col" className="num">US$ per troy ounce</th></tr></thead>
          <tbody>
            {GOLD.annual.slice(-15).reverse().map((r) => (
              <tr key={r.year}><th scope="row">{r.year}</th><td className="num">{fmt(r.price, 2)}</td></tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}
