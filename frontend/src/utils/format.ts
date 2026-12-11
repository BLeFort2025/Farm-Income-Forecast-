/**
 * Publication-grade number formatting utilities adhering to OFA & executive visual rules:
 * - Dollar amounts >= $1,000M ($1B) are ALWAYS expressed in billions (e.g. $21.4B, $1.3B, never $1,300M).
 * - Trailing .0 / .00 decimals are dropped on whole numbers ($2B, 22%, $0).
 * - Null/suppressed StatCan cells display clearly as "—" (never $0).
 */

function stripTrailingZero(str: string): string {
  return str.replace(/\.0+$/, '').replace(/(\.\d*?[1-9])0+$/, '$1');
}

export function formatCurrency(
  value: number | null | undefined,
  options: { signed?: boolean; prose?: boolean; compact?: boolean; decimals?: number } = {}
): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  const { signed = false, prose = false, compact = true, decimals } = options;

  if (Math.abs(value) < 0.5) return '$0';
  const sign = value < 0 ? '-' : signed && value > 0 ? '+' : '';
  const abs = Math.abs(value);

  if (!compact) {
    return `${sign}$${Math.round(abs).toLocaleString('en-CA')}`;
  }

  if (abs >= 1_000_000_000) {
    const b = abs / 1_000_000_000;
    const dec = decimals ?? (b >= 100 ? 1 : b >= 10 ? 1 : 2);
    const num = stripTrailingZero(b.toFixed(dec));
    return prose ? `${sign}$${num} billion` : `${sign}$${num}B`;
  }

  if (abs >= 1_000_000) {
    const m = abs / 1_000_000;
    const dec = decimals ?? (m >= 100 ? 0 : m >= 10 ? 1 : 1);
    const num = stripTrailingZero(m.toFixed(dec));
    // Guard against rounding 999.96M into "1000M"
    if (Number(num) >= 1000) {
      return prose ? `${sign}$1 billion` : `${sign}$1B`;
    }
    return prose ? `${sign}$${num} million` : `${sign}$${num}M`;
  }

  if (abs >= 1_000) {
    const k = abs / 1_000;
    const dec = decimals ?? (k >= 100 ? 0 : 1);
    const num = stripTrailingZero(k.toFixed(dec));
    // Guard against rounding 999.96K into "$1000K"
    if (Number(num) >= 1000) {
      return prose ? `${sign}$1 million` : `${sign}$1M`;
    }
    return `${sign}$${num}K`;
  }

  return `${sign}$${Math.round(abs).toLocaleString('en-CA')}`;
}

export function formatPercent(
  value: number | null | undefined,
  options: { signed?: boolean; decimals?: number } = {}
): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  const { signed = false, decimals = 1 } = options;
  const sign = value < 0 ? '-' : signed && value > 0 ? '+' : '';
  const num = stripTrailingZero(Math.abs(value).toFixed(decimals));
  return `${sign}${num}%`;
}

export function formatCount(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return Math.round(value).toLocaleString('en-CA');
}

export function formatRatio(value: number | null | undefined, suffix = ''): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return `${stripTrailingZero(value.toFixed(2))}${suffix}`;
}

export function formatSignedDelta(
  current: number | null | undefined,
  prior: number | null | undefined
): { dollar: string; pct: string | null; isPositive: boolean | null } {
  if (current === null || current === undefined || prior === null || prior === undefined) {
    return { dollar: '—', pct: null, isPositive: null };
  }
  const diff = current - prior;
  const pctVal = Math.abs(prior) > 1 ? (diff / Math.abs(prior)) * 100 : null;
  return {
    dollar: formatCurrency(diff, { signed: true }),
    pct: pctVal !== null ? formatPercent(pctVal, { signed: true }) : null,
    isPositive: diff >= 0,
  };
}

export function statcanStatusLabel(status: string | null | undefined): string {
  if (!status) return 'Not available';
  const map: Record<string, string> = {
    x: 'Suppressed for confidentiality (StatCan)',
    F: 'Too unreliable to publish (StatCan)',
    '..': 'Not available for period',
    '...': 'Not applicable',
    '0s': 'Rounded to zero',
  };
  return map[status] || `StatCan status: ${status}`;
}

/* Official OFA Brand Palette constants for ECharts */
export const OFA_COLORS = {
  crimson: '#D7182A',
  valencia: '#DC4949',
  bluewood: '#334B58',
  bluewoodDark: '#22343E',
  bluewoodLight: '#587281',
  tulip: '#ECA842',
  champagne: '#EDE6DE',
  ink: '#1A242B',
  muted: '#64748B',
  comparator: '#CBD5E1',
  gridline: '#ECE6DF',
  positive: '#334B58', // Institutional Pickled Bluewood for positive / net gains
  negative: '#D7182A', // OFA Crimson for declines / cost drags
  highlight: '#ECA842', // OFA Tulip Tree for direct payments / callouts
} as const;
