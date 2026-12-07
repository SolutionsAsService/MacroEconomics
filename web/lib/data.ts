import market from '@/data/market_returns.json';
import gold from '@/data/gold_prices.json';

export const MARKET = market;
export const GOLD = gold;

export const fmt = (n: number, d = 1) =>
  n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
