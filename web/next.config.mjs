/** @type {import('next').NextConfig} */
const nextConfig = {
  output: 'export',
  images: { unoptimized: true },
  trailingSlash: true,
  // The exported site is served at site/next/, i.e. /next/ under the site root.
  basePath: '/next',
  poweredByHeader: false,
};

export default nextConfig;
