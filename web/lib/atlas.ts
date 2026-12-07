import gambling from '@/data/atlas_gambling.json';
import hours from '@/data/atlas_hours.json';
import emissions from '@/data/atlas_emissions.json';
import internet from '@/data/atlas_internet.json';
import hdi from '@/data/atlas_hdi.json';
import index from '@/data/atlas_index.json';

export const ATLAS = { gambling, hours, emissions, internet, hdi, index };

export const DATASETS = [
  { slug: 'gambling', ...gambling },
  { slug: 'hours', ...hours },
  { slug: 'emissions', ...emissions },
  { slug: 'internet', ...internet },
  { slug: 'hdi', ...hdi },
];
