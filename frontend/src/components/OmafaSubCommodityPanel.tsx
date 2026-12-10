import React, { useEffect, useMemo, useState } from 'react';
import { Layers } from 'lucide-react';
import { EChart } from './EChart';
import { formatCount, formatPercent, OFA_COLORS } from '../utils/format';

interface OmafaBrmSubCommodity {
  slug: string;
  sub_commodity: string;
  farm_type: string;
  description: string;
  matches_sector: boolean;
  history: Array<{
    year: number;
    farm_count: number | null;
    metrics: Record<string, number>;
  }>;
}

interface OmafaSubCommodityPanelProps {
  data: { available: boolean; sub_commodities: OmafaBrmSubCommodity[] } | null | undefined;
}

const KEY_COST_METRICS = [
  { key: 'Cost of Goods Sold (Seed, Fert, Feed, Livestock, Pesticides)', short: 'Cost of Goods Sold', color: '#D7182A' },
  { key: 'Direct Operating Expenses (Fuel, Labour, Drying, Packaging)', short: 'Direct Operating', color: '#334B58' },
  { key: 'Annual Cost of Capital (Rent & Depreciation)', short: 'Cost of Capital (Rent/Dep)', color: '#ECA842' },
  { key: 'Operating Overhead (Repairs, Utilities, Insurance, Property Tax)', short: 'Operating Overhead', color: '#587281' },
  { key: 'Interest Expenses', short: 'Interest Expenses', color: '#DC4949' },
  { key: 'Net Farm Income (EBT)', short: 'Net Farm Income (EBT)', color: '#1A242B' },
];

export const OmafaSubCommodityPanel: React.FC<OmafaSubCommodityPanelProps> = ({ data }) => {
  const list = data?.sub_commodities || [];
  const [selectedSlug, setSelectedSlug] = useState<string>('');
  const [mode, setMode] = useState<'pct' | 'indexed'>('pct');
  const [baseYear, setBaseYear] = useState<number>(2015);

  useEffect(() => {
    if (!list.length) return;
    const match = list.find((s) => s.matches_sector) || list[0];
    setSelectedSlug(match.slug);
  }, [list.map((s) => `${s.slug}:${s.matches_sector}`).join('|')]);

  const active = useMemo(
    () => list.find((s) => s.slug === selectedSlug) || list[0],
    [list, selectedSlug]
  );

  const chartOption = useMemo(() => {
    if (!active?.history?.length) return {};
    const years = active.history.map((h) => String(h.year));
    const baseRow = active.history.find((h) => h.year === baseYear) || active.history[0];

    // In Indexed mode, plot only the 5 positive expense pillars (EBT Net Farm Income can cross 0% and distort index scale)
    const activeMetrics =
      mode === 'indexed'
        ? KEY_COST_METRICS.filter((m) => !m.short.includes('Net Farm Income'))
        : KEY_COST_METRICS;

    const series = activeMetrics.map((m) => {
      const baseV = baseRow?.metrics?.[m.key];
      return {
        name: m.short,
        type: 'line',
        smooth: 0.15,
        showSymbol: false,
        lineStyle: {
          width: m.short.includes('Net Farm') || m.short.includes('Cost of Goods') ? 2.8 : 1.9,
          color: m.color,
          type: m.short.includes('Interest') ? 'dashed' : 'solid',
        },
        itemStyle: { color: m.color },
        data: active.history.map((h) => {
          const v = h.metrics[m.key];
          if (v === undefined || v === null) return null;
          if (mode === 'pct') return Number(v.toFixed(1));
          return baseV && Math.abs(baseV) > 0.05 ? Number(((v / baseV) * 100).toFixed(1)) : null;
        }),
      };
    });

    return {
      grid: { left: 14, right: 16, top: 38, bottom: 24, containLabel: true },
      tooltip: {
        trigger: 'axis',
        formatter: (params: any) =>
          `<strong>${params[0].axisValue}</strong><br/>` +
          params
            .map(
              (p: any) =>
                `<div style="display:flex;justify-content:space-between;gap:12px;font-size:11.5px;">
                  <span>${p.marker}${p.seriesName}</span>
                  <strong>${mode === 'pct' ? formatPercent(p.value) : p.value}</strong>
                </div>`
            )
            .join(''),
      },
      legend: { top: 0, textStyle: { fontSize: 10.5, color: '#334B58' } },
      xAxis: { type: 'category', data: years, axisLabel: { color: '#5B6B76', fontSize: 11 } },
      yAxis: {
        type: 'value',
        splitNumber: 4,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: {
          color: '#5B6B76',
          fontSize: 11,
          formatter: (v: number) => (mode === 'pct' ? `${v}%` : `${v}`),
        },
      },
      series,
    };
  }, [active, mode, baseYear]);

  if (!data?.available || !active) return null;

  const latest = active.history[active.history.length - 1];

  return (
    <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 space-y-4">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div>
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-display font-bold uppercase tracking-wider bg-[#334B58]/10 text-[#334B58]">
            <Layers className="w-3 h-3 text-[#D7182A]" />
            Ontario Sub-Commodity Benchmarks (OMAFA / Agricorp BRM · 2012–{latest?.year})
          </span>
          <h3 className="font-display font-extrabold text-base text-[#1A242B] mt-1">
            {active.sub_commodity} — Expense &amp; Margin Shares per $1 of Revenue
          </h3>
          {active.description && <p className="text-xs text-[#5B6B76] mt-0.5">{active.description}</p>}
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs shrink-0">
          <select
            aria-label="Select Ontario Sub-Commodity Benchmark"
            value={active.slug}
            onChange={(e) => setSelectedSlug(e.target.value)}
            className="px-2.5 py-1.5 rounded-lg border border-[#E2DBD2] bg-[#FAF8F5] font-display font-bold text-[#1A242B]"
          >
            {list.map((s) => (
              <option key={s.slug} value={s.slug}>
                {s.sub_commodity}
              </option>
            ))}
          </select>

          <div className="inline-flex rounded-lg border border-[#E2DBD2] overflow-hidden">
            <button
              onClick={() => setMode('pct')}
              className={`px-2.5 py-1.5 font-medium ${mode === 'pct' ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'}`}
            >
              % of Revenue
            </button>
            <button
              onClick={() => setMode('indexed')}
              className={`px-2.5 py-1.5 font-medium ${mode === 'indexed' ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'}`}
            >
              Indexed ({baseYear}=100)
            </button>
          </div>

          {mode === 'indexed' && (
            <select
              value={baseYear}
              onChange={(e) => setBaseYear(Number(e.target.value))}
              className="px-2 py-1.5 rounded-lg border border-[#E2DBD2] bg-white font-bold tabular-nums"
            >
              {active.history.map((h) => (
                <option key={h.year} value={h.year}>
                  {h.year}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      {/* Latest Benchmark Snapshot Strip */}
      {latest && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 text-xs tabular-nums">
          {KEY_COST_METRICS.map((m) => (
            <div key={m.key} className="rounded-lg bg-[#FAF8F5] border border-[#EDE6DE] p-2.5">
              <div className="text-[10px] font-semibold text-[#5B6B76] truncate" title={m.key}>
                {m.short}
              </div>
              <div className="text-sm font-display font-extrabold text-[#1A242B] mt-0.5">
                {formatPercent(latest.metrics[m.key])}
              </div>
              <div className="text-[10px] text-[#64748B]">
                {latest.year} ({formatCount(latest.farm_count)} farms)
              </div>
            </div>
          ))}
        </div>
      )}

      <EChart option={chartOption} height={265} />
    </div>
  );
};
