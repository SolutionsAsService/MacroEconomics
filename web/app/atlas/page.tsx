import Link from 'next/link';
import { ATLAS, DATASETS } from '@/lib/atlas';

export const metadata = { title: 'Atlas', description: 'Every page and every dataset in the MacroEconomics Next edition, and how they are linked.' };

const SECTIONS = [
  { title: 'This edition', links: [['/', 'Home'], ['/atlas/', 'Atlas'], ['/market-returns/', 'Market returns'], ['/gold/', 'Gold'], ['/about/', 'Sources & method']] },
  { title: 'Atlas datasets', links: DATASETS.map((d) => [`/atlas/${d.slug}/`, d.name] as [string, string]) },
];

export default function AtlasPage() {
  return (
    <>
      <section className="hero wrap">
        <p className="kicker">Atlas</p>
        <h1>Every page, every dataset</h1>
        <p className="lede">An index of the Next.js edition and the map from each cleaned JSON file to the page that charts it.</p>
      </section>

      <section className="band wrap">
        <h2>Browse</h2>
        <div className="grid">
          {SECTIONS.map((s) => (
            <article className="card" key={s.title}>
              <h3>{s.title}</h3>
              <ul>{s.links.map(([href, label]) => <li key={href}><Link href={href}>{label}</Link></li>)}</ul>
            </article>
          ))}
        </div>
      </section>

      <section className="band wrap">
        <h2>How the data is linked</h2>
        <table className="spec">
          <thead><tr><th scope="col">Dataset / page</th><th scope="col">Cleaned JSON</th><th scope="col">Licence</th><th scope="col">Raw files</th></tr></thead>
          <tbody>
            {ATLAS.index.datasets.map((d) => (
              <tr key={d.page}>
                <th scope="row"><Link href={`/atlas/${d.page}/`}>{d.name}</Link></th>
                <td>{d.dataset}</td><td>{d.licence}</td><td>{d.raw_files.length}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="source">Each JSON is computed by <code>_src/clean_atlas.py</code> from CSVs kept unchanged in <code>_src/raw/atlas/</code>.</p>
      </section>
    </>
  );
}
