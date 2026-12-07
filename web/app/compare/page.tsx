import type { Metadata } from 'next';
import Link from 'next/link';
import data from '@/data/compare-meta.json';
import Viewer from './Viewer';

export const metadata: Metadata = {
  title: 'Compare',
  description: `Compare ${data.entities.length} entities across ${data.indicators.length} indicators from every dataset on the site.`,
};

export default function ComparePage() {
  return (
    <>
      <section className="hero wrap">
        <p className="kicker">Compare</p>
        <h1>Any countries, any two indicators</h1>
        <p className="lede">One long-format file holds {data.indicators.length} indicators for {data.entities.length} entities. Add countries, choose two indicators, and plot their latest figures against each other. Nothing is interpolated.</p>
      </section>

      <section className="band wrap">
        <Viewer />
        <p className="source">Data: <a href="/next/compare.json">compare.json</a>, built by <code>_src/clean_compare.py</code>. The <a href="../compare.html">static viewer</a> also draws time series and the full 42-indicator catalogue.</p>
      </section>

      <section className="band wrap">
        <h2>Indicators</h2>
        <table className="spec">
          <thead><tr><th scope="col">Indicator</th><th scope="col">Dataset</th><th scope="col">Licence</th><th scope="col" className="num">Entities</th></tr></thead>
          <tbody>
            {data.indicators.map((m) => (
              <tr key={m.id}>
                <th scope="row">{m.label}</th><td>{m.dataset}</td><td>{m.licence}</td><td className="num">{m.entities}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p><Link href="/atlas/">Back to the Atlas →</Link></p>
      </section>
    </>
  );
}
