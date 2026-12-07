'use client';

import { useEffect, useMemo, useState } from 'react';

type Data = {
  entities: { code: string; name: string; region: string }[];
  indicators: { id: string; label: string; unit: string; dataset: string; licence: string; entities: number; observations: number }[];
  series: Record<string, Record<string, [number, number][]>>;
};

export default function Viewer() {
  const [data, setData] = useState<Data | null>(null);
  const [x, setX] = useState('wdi_gdp_ppp_pc');
  const [y, setY] = useState('atlas_hdi');
  const [codes, setCodes] = useState(['USA', 'CHN', 'IND', 'DEU', 'JPN', 'BRA']);
  const [pick, setPick] = useState('');
  const [status, setStatus] = useState('Loading data…');

  useEffect(() => {
    fetch('/next/compare.json').then((r) => r.json()).then((d: Data) => {
      setData(d);
      setStatus(d.indicators.length + ' indicators across ' + d.entities.length + ' entities loaded.');
    }).catch(() => setStatus('Could not load compare.json.'));
  }, []);

  const points = useMemo(() => {
    if (!data) return [];
    return codes.map((c) => {
      const a = data.series[x]?.[c], b = data.series[y]?.[c];
      if (!a?.length || !b?.length) return null;
      const pa = a[a.length - 1], pb = b[b.length - 1];
      return { code: c, name: data.entities.find((e) => e.code === c)?.name || c, xv: pa[1], yv: pb[1], ya: pa[0], yb: pb[0] };
    }).filter(Boolean) as { code: string; name: string; xv: number; yv: number; ya: number; yb: number }[];
  }, [data, x, y, codes]);

  const lo = points.length ? Math.min(...points.map((p) => p.xv)) : 0;
  const hi = points.length ? Math.max(...points.map((p) => p.xv)) : 1;
  const loY = points.length ? Math.min(...points.map((p) => p.yv)) : 0;
  const hiY = points.length ? Math.max(...points.map((p) => p.yv)) : 1;
  const px = (v: number) => 80 + ((v - lo) / (hi - lo || 1)) * 860;
  const py = (v: number) => 360 - ((v - loY) / (hiY - loY || 1)) * 310;

  function add() {
    if (!data) return;
    const hit = data.entities.find((e) => e.name.toLowerCase() === pick.trim().toLowerCase() || e.code.toLowerCase() === pick.trim().toLowerCase());
    if (!hit) { setStatus('No entity named ' + pick); return; }
    if (!codes.includes(hit.code)) setCodes([...codes, hit.code].slice(0, 12));
    setPick('');
  }

  return (
    <div>
      <div className="grid">
        <div className="field">
          <label htmlFor="nx-x">Indicator X</label>
          <select id="nx-x" value={x} onChange={(e) => setX(e.target.value)}>
            {data?.indicators.map((m) => <option key={m.id} value={m.id}>{m.label} ({m.dataset})</option>)}
          </select>
        </div>
        <div className="field">
          <label htmlFor="nx-y">Indicator Y</label>
          <select id="nx-y" value={y} onChange={(e) => setY(e.target.value)}>
            {data?.indicators.map((m) => <option key={m.id} value={m.id}>{m.label} ({m.dataset})</option>)}
          </select>
        </div>
        <div className="field">
          <label htmlFor="nx-pick">Add an entity</label>
          <input id="nx-pick" list="nx-entities" value={pick} onChange={(e) => setPick(e.target.value)} placeholder="Type a country name" />
          <datalist id="nx-entities">{data?.entities.map((e) => <option key={e.code} value={e.name} />)}</datalist>
          <button type="button" className="btn" onClick={add}>Add</button>
        </div>
      </div>
      <ul className="cv-chips">
        {codes.map((c) => (
          <li key={c}>{data?.entities.find((e) => e.code === c)?.name || c}
            <button type="button" aria-label={'Remove ' + c} onClick={() => setCodes(codes.filter((k) => k !== c))}>×</button></li>
        ))}
      </ul>
      <p className="source" role="status" aria-live="polite">{status}. Each point uses its own latest year; a year with no figure is a gap.</p>
      <div className="chart">
        <svg viewBox="0 0 1000 400" role="img" aria-label="Scatter plot of the two selected indicators">
          <line className="g-base" x1="80" x2="960" y1="360" y2="360" />
          <line className="g-base" x1="80" x2="80" y1="30" y2="360" />
          {points.map((p) => (
            <g key={p.code}>
              <circle cx={px(p.xv)} cy={py(p.yv)} r="6" className="g-red" />
              <text className="val" x={px(p.xv) + 9} y={py(p.yv) - 8}>{p.name}</text>
            </g>
          ))}
        </svg>
      </div>
      <table className="spec">
        <thead><tr><th scope="col">Entity</th><th scope="col">X</th><th scope="col">Year</th><th scope="col">Y</th><th scope="col">Year</th></tr></thead>
        <tbody>{points.map((p) => (
          <tr key={p.code}><th scope="row">{p.name}</th><td className="num">{p.xv.toLocaleString()}</td><td className="num">{p.ya}</td><td className="num">{p.yv.toLocaleString()}</td><td className="num">{p.yb}</td></tr>
        ))}</tbody>
      </table>
    </div>
  );
}
