import type { Metadata } from 'next';
import Link from 'next/link';
import './globals.css';

export const metadata: Metadata = {
  title: { default: 'MacroEconomics — Next edition', template: '%s · MacroEconomics' },
  description: 'US market returns since 1927 and gold prices since 1833, charted from open data with sources and methods stated.',
};

const NAV = [
  { href: '/', label: 'Home' },
  { href: '/atlas/', label: 'Atlas' },
  { href: '/compare/', label: 'Compare' },
  { href: '/market-returns/', label: 'Market returns' },
  { href: '/gold/', label: 'Gold' },
  { href: '/atlas/gambling/', label: 'Gambling' },
  { href: '/atlas/hours/', label: 'Hours' },
  { href: '/atlas/emissions/', label: 'Emissions' },
  { href: '/atlas/internet/', label: 'Internet' },
  { href: '/atlas/hdi/', label: 'HDI' },
  { href: '/about/', label: 'Sources & method' },
];

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        <link rel="icon" href="favicon.svg" type="image/svg+xml" />
      </head>
      <body>
        <a className="skip" href="#main">Skip to content</a>
        <header className="site-head">
          <div className="wrap head-row">
            <Link href="/" className="brand">MacroEconomics <span className="edition">Next edition</span></Link>
            <nav aria-label="Main">
              <ul className="nav">
                {NAV.map((n) => <li key={n.href}><Link href={n.href}>{n.label}</Link></li>)}
              </ul>
            </nav>
          </div>
        </header>
        <main id="main">{children}</main>
        <footer className="site-foot">
          <div className="wrap">
            <p>Macroeconomic data, sources and methods. Built by SolutionsAsService.</p>
            <p><a href="../index.html">Main site</a> · <a href="../data.html">About the data</a></p>
          </div>
        </footer>
      </body>
    </html>
  );
}
