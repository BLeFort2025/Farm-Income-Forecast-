import React from 'react';
import { formatCurrency, formatPercent } from '../utils/format';

interface KpiCardProps {
  label: string;
  value: number | null | undefined;
  unit?: 'currency' | 'percent' | 'ratio' | 'count';
  yoyDiff?: number | null;
  yoyPct?: number | null;
  vs5YrPct?: number | null;
  subtitle?: string;
  accent?: 'crimson' | 'bluewood' | 'tulip' | 'neutral';
  invertColors?: boolean;
  onClick?: () => void;
  active?: boolean;
}

export const KpiCard: React.FC<KpiCardProps> = ({
  label,
  value,
  unit = 'currency',
  yoyDiff,
  yoyPct,
  vs5YrPct,
  subtitle,
  accent = 'neutral',
  invertColors = false,
  onClick,
  active = false,
}) => {
  const formattedVal =
    unit === 'percent'
      ? formatPercent(value)
      : unit === 'ratio'
      ? value != null
        ? `${value.toFixed(2).replace(/\.00$/, '')}x`
        : '—'
      : unit === 'count'
      ? value != null
        ? Math.round(value).toLocaleString('en-CA')
        : '—'
      : formatCurrency(value);

  const deltaPositive =
    yoyDiff !== undefined && yoyDiff !== null ? (invertColors ? yoyDiff <= 0 : yoyDiff >= 0) : null;

  const topBorderClass =
    accent === 'crimson'
      ? 'border-t-[3px] border-t-[#D7182A]'
      : accent === 'bluewood'
      ? 'border-t-[3px] border-t-[#334B58]'
      : accent === 'tulip'
      ? 'border-t-[3px] border-t-[#ECA842]'
      : 'border-t-[3px] border-t-[#E2DBD2]';

  return (
    <div
      onClick={onClick}
      className={`bg-white rounded-lg border border-[#E2DBD2] ${topBorderClass} p-4 transition-all ${
        onClick ? 'cursor-pointer hover:border-[#334B58] hover:shadow-sm' : ''
      } ${active ? 'ring-2 ring-[#D7182A]/25 border-[#D7182A]' : ''}`}
    >
      <div className="text-[11px] font-display font-semibold uppercase tracking-wider text-[#5B6B76] leading-tight">
        {label}
      </div>
      <div className="mt-1.5 text-2xl font-display font-extrabold text-[#1A242B] tabular-nums tracking-tight">
        {formattedVal}
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs tabular-nums">
        {yoyDiff !== undefined && yoyDiff !== null && (
          <span
            className={`inline-flex items-center px-1.5 py-0.5 rounded font-medium ${
              deltaPositive
                ? 'bg-[#334B58]/10 text-[#334B58]'
                : 'bg-[#D7182A]/10 text-[#D7182A]'
            }`}
          >
            {unit === 'percent'
              ? `${yoyDiff >= 0 ? '+' : ''}${yoyDiff.toFixed(1).replace(/\.0$/, '')} pp`
              : formatCurrency(yoyDiff, { signed: true })}
            {yoyPct !== undefined && yoyPct !== null && unit === 'currency' && (
              <span className="ml-1 opacity-85">({formatPercent(yoyPct, { signed: true })})</span>
            )}
          </span>
        )}
        {vs5YrPct !== undefined && vs5YrPct !== null && (
          <span className="text-[11px] text-[#64748B]">
            vs 5-yr avg: <strong className="text-[#334B58]">{formatPercent(vs5YrPct, { signed: true })}</strong>
          </span>
        )}
        {subtitle && <span className="text-[11px] text-[#64748B]">{subtitle}</span>}
      </div>
    </div>
  );
};
