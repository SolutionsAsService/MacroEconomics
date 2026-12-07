import Link from 'next/link';
import { notFound } from 'next/navigation';
import { ATLAS } from '@/lib/atlas';

const fmt = (n: number, d = 1) => n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const pairs = (a: (string | number)[][]): [string, number][] => a.map(([n, v]) => [String(n), Number(v)]);

type View = {
  name: string; kicker: string; lede: string; licence: string; source: string;
  source_url: string; raw_files: string[]; note: string;
  figures: { label: string; value: string }[];
  chartTitle: string; bars: { label: string; value: number }[]; barFmt: (v: number) => string;
  rows: { label: string; value: string }[];
};

const VIEWS: Record<string, View> = {
  gambling: {
    name: 'US gambling revenue', kicker: 'Gambling revenue',
    lede: `Operator win reported by state agencies, ${ATLAS.gambling.first_year}–${ATLAS.gambling.last_year}, by vertical: casino, sports betting and online gaming.`,
    licence: ATLAS.gambling.licence, source: ATLAS.gambling.source.join('; ').slice(0, 400),
    source_url: ATLAS.gambling.source_url, raw_files: ATLAS.gambling.raw_files, note: ATLAS.gambling.not,
    figures: [
      { label: 'Last year', value: String(ATLAS.gambling.last_year) },
      { label: 'Operator win', value: `$${fmt(ATLAS.gambling.last_total)} bn` },
      { label: 'States', value: String(ATLAS.gambling.states) },
      { label: 'Annual rows', value: String(ATLAS.gambling.annual_rows) },
    ],
    chartTitle: 'Casino revenue, $bn',
    bars: ATLAS.gambling.by_vertical.casino.map((r) => ({ label: String(r.year), value: r.billions })),
    barFmt: (v) => `$${fmt(v)} bn`,
    rows: ATLAS.gambling.last_totals.map((t) => ({ label: String(t[0]), value: `$${fmt(Number(t[1]), 3)} bn from ${t[2]} states` })),
  },
  hours: {
    name: 'Hours worked by country', kicker: 'Hours worked',
    lede: `Average annual hours actually worked per worker in ${ATLAS.hours.countries} countries, and the OECD average since ${ATLAS.hours.oecd_series[0].year}.`,
    licence: ATLAS.hours.licence, source: ATLAS.hours.source.join('; ').slice(0, 400),
    source_url: ATLAS.hours.source_url, raw_files: ATLAS.hours.raw_files, note: ATLAS.hours.not,
    figures: [
      { label: 'Highest', value: String(ATLAS.hours.highest[0]) },
      { label: 'Hours, highest', value: fmt(Number(ATLAS.hours.highest[1]), 0) },
      { label: 'Lowest', value: String(ATLAS.hours.lowest[0]) },
      { label: 'Country-year rows', value: String(ATLAS.hours.rows) },
    ],
    chartTitle: 'Latest hours per worker, twelve highest',
    bars: pairs(ATLAS.hours.latest).slice(-12).reverse().map(([n, v]) => ({ label: n, value: v })),
    barFmt: (v) => `${fmt(v, 0)} h`,
    rows: pairs(ATLAS.hours.latest).slice(-10).reverse().map(([n, v]) => ({ label: n, value: `${fmt(v, 1)} hours` })),
  },
  emissions: {
    name: 'Greenhouse gas emissions by country', kicker: 'Emissions',
    lede: `Territorial fossil CO2 across ${ATLAS.emissions.countries} countries since ${ATLAS.emissions.first_year}, plus separate EDGAR non-CO2 gases.`,
    licence: ATLAS.emissions.licence, source: ATLAS.emissions.source.join('; ').slice(0, 400),
    source_url: ATLAS.emissions.source_url, raw_files: ATLAS.emissions.raw_files, note: ATLAS.emissions.not,
    figures: [
      { label: 'Latest year', value: String(ATLAS.emissions.co2_last_year) },
      { label: 'Largest emitter', value: String(ATLAS.emissions.top_country[0]) },
      { label: 'Its CO2', value: `${fmt(Number(ATLAS.emissions.top_country[1]), 0)} Mt` },
      { label: 'World total', value: `${fmt(ATLAS.emissions.world_last.mtco2, 0)} Mt` },
    ],
    chartTitle: `Largest emitters, ${ATLAS.emissions.co2_last_year}`,
    bars: pairs(ATLAS.emissions.top).slice(0, 12).map(([n, v]) => ({ label: n, value: v })),
    barFmt: (v) => `${fmt(v, 0)} Mt`,
    rows: pairs(ATLAS.emissions.top).slice(0, 10).map(([n, v]) => ({ label: n, value: `${fmt(v, 1)} Mt` })),
  },
  internet: {
    name: 'Internet users by country', kicker: 'Internet users',
    lede: `Share of people using the internet by country since ${ATLAS.internet.first_year}, with world and regional aggregates.`,
    licence: ATLAS.internet.licence, source: ATLAS.internet.source.join('; ').slice(0, 400),
    source_url: ATLAS.internet.source_url, raw_files: ATLAS.internet.raw_files, note: ATLAS.internet.not,
    figures: [
      { label: 'World, latest', value: `${fmt(ATLAS.internet.world_last.pct)}%` },
      { label: 'World year', value: String(ATLAS.internet.world_last.year) },
      { label: 'Latest countries', value: String(ATLAS.internet.latest.length) },
      { label: 'Country-year rows', value: String(ATLAS.internet.adoption_rows) },
    ],
    chartTitle: 'World internet users, % of population',
    bars: ATLAS.internet.world_series.map((d) => ({ label: String(d.year), value: d.pct })),
    barFmt: (v) => `${fmt(v)}%`,
    rows: pairs(ATLAS.internet.latest).slice(-10).map(([n, v]) => ({ label: n, value: `${fmt(v)}%` })),
  },
  hdi: {
    name: 'Human Development Index', kicker: 'Human development',
    lede: `${ATLAS.hdi.indicators.length} UNDP indices across ${ATLAS.hdi.country_rows} entities since ${ATLAS.hdi.first_year}.`,
    licence: ATLAS.hdi.licence, source: ATLAS.hdi.source.join('; ').slice(0, 400),
    source_url: ATLAS.hdi.source_url, raw_files: ATLAS.hdi.raw_files, note: ATLAS.hdi.not,
    figures: [
      { label: 'Latest year', value: String(ATLAS.hdi.last_year) },
      { label: 'Highest', value: String(ATLAS.hdi.highest[0]) },
      { label: 'Highest HDI', value: fmt(Number(ATLAS.hdi.highest[1]), 3) },
      { label: 'Very High group', value: String(ATLAS.hdi.groups['Very High']) },
    ],
    chartTitle: `Latest HDI values, ${ATLAS.hdi.last_year}`,
    bars: pairs(ATLAS.hdi.latest).slice(-12).map(([n, v]) => ({ label: n, value: v })),
    barFmt: (v) => fmt(v, 3),
    rows: Object.entries(ATLAS.hdi.groups).sort().map(([k, v]) => ({ label: k, value: `${v} entities` })),
  },
};

export function generateStaticParams() {
  return Object.keys(VIEWS).map((slug) => ({ slug }));
}

function Chart({ view }: { view: View }) {
  const max = Math.max(...view.bars.map((b) => b.value)) || 1;
  return (
    <div className="chart">
      <svg viewBox="0 0 1000 360" role="img" aria-label={view.chartTitle}>
        <line className="g-base" x1="180" x2="180" y1="0" y2={view.bars.length * 30} />
        {view.bars.map((b, i) => (
          <g key={b.label + i}>
            <text className="lbl" x="170" y={i * 30 + 20} textAnchor="end">{b.label}</text>
            <rect className={i === 0 ? 'g-red' : 'g-ink'} x="180" y={i * 30 + 5} width={(b.value / max) * 680} height="20" />
            <text className="val" x={180 + (b.value / max) * 680 + 8} y={i * 30 + 21}>{view.barFmt(b.value)}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}

export default async function DatasetPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const view = VIEWS[slug];
  if (!view) notFound();
  return (
    <>
      <section className="hero wrap">
        <p className="kicker">{view.kicker}</p>
        <h1>{view.name}</h1>
        <p className="lede">{view.lede}</p>
        <dl className="stats">
          {view.figures.map((f) => <div key={f.label}><dt>{f.label}</dt><dd>{f.value}</dd></div>)}
        </dl>
      </section>
      <section className="band wrap">
        <h2>{view.chartTitle}</h2>
        <Chart view={view} />
        <p className="source">Source: {view.source}. Licence: {view.licence}. {view.raw_files.length} raw files in <code>_src/raw/atlas/</code>. <a href={view.source_url}>Repository</a></p>
        <p><strong>What this is not:</strong> {view.note}</p>
      </section>
      <section className="band wrap">
        <h2>Numbers</h2>
        <table className="spec">
          <tbody>{view.rows.map((r) => <tr key={r.label}><th scope="row">{r.label}</th><td>{r.value}</td></tr>)}</tbody>
        </table>
        <p><Link href="/atlas/">Back to the Atlas →</Link></p>
      </section>
    </>
  );
}
