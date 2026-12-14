import React, { useEffect, useMemo, useState } from 'react';
import { Download } from 'lucide-react';
import { EChart } from '../components/EChart';
import { KpiCard } from '../components/KpiCard';
import { DollarBasis, SectorProfile } from '../types/api';
import { apiGet, exportCsvUrl } from '../utils/api';
import { formatCount, formatCurrency, formatPercent, formatRatio, OFA_COLORS } from '../utils/format';

interface BalanceSheetViewProps {
  geo: string;
  geoName: string;
  year: number;
  basis: DollarBasis;
  sector: SectorProfile;
}

export const BalanceSheetView: React.FC<BalanceSheetViewProps> = ({ geo, geoName, year, basis, sector }) => {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    apiGet('/api/balance-sheet', { geo, year, farm_type: sector.farm_type, basis }, ctrl.signal)
      .then(setData)
      .catch((err) => {
        if (err?.name !== 'AbortError') console.error(err);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [geo, year, sector.farm_type, basis]);

  const equityHistoryOption = useMemo(() => {
    if (!data?.history) return {};
    const h = data.history;
    const isFfs = data.mode === 'sector_ffs';
    return {
      grid: { left: 14, right: 16, top: 34, bottom: 24, containLabel: true },
      tooltip: {
        trigger: 'axis',
        formatter: (params: any) =>
          `<strong>${params[0].axisValue}</strong><br/>` +
          params.map((p: any) => `${p.marker}${p.seriesName}: <strong>${formatCurrency(p.value)}</strong>`).join('<br/>'),
      },
      legend: { top: 0, textStyle: { fontSize: 11, color: '#334B58' } },
      xAxis: { type: 'category', data: h.map((x: any) => String(x.year)), axisLabel: { color: '#5B6B76', fontSize: 11 } },
      yAxis: {
        type: 'value',
        splitNumber: 4,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => formatCurrency(v) },
      },
      series: [
        {
          name: isFfs ? 'Average Farm Net Worth' : 'Farm Sector Equity',
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 3, color: OFA_COLORS.bluewood },
          itemStyle: { color: OFA_COLORS.bluewood },
          areaStyle: { color: 'rgba(51, 75, 88, 0.12)' },
          data: h.map((x: any) => x.equity),
        },
        {
          name: isFfs ? 'Long-Term Assets (Land, Equip., Quota)' : 'Farm Real Estate Assets',
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 2, color: OFA_COLORS.tulip, type: 'dashed' },
          itemStyle: { color: OFA_COLORS.tulip },
          data: h.map((x: any) => x.real_estate),
        },
        {
          name: 'Total Liabilities (Debt)',
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 2.5, color: OFA_COLORS.crimson },
          itemStyle: { color: OFA_COLORS.crimson },
          data: h.map((x: any) => x.liabilities),
        },
      ],
    };
  }, [data]);

  const solvencyOption = useMemo(() => {
    if (!data?.history) return {};
    const h = data.history;
    return {
      grid: { left: 14, right: 44, top: 34, bottom: 24, containLabel: true },
      tooltip: {
        trigger: 'axis',
        formatter: (items: any[]) => {
          if (!items?.length) return '';
          const yr = items[0].axisValue;
          const lines = items.map((it) => {
            const v = it.value !== null && it.value !== undefined ? `${Number(it.value).toFixed(2)}x` : '—';
            return `${it.marker}${it.seriesName}: <strong>${v}</strong>`;
          });
          return `<strong>${yr}</strong><br/>${lines.join('<br/>')}`;
        },
      },
      legend: { top: 0, textStyle: { fontSize: 11, color: '#334B58' } },
      xAxis: { type: 'category', data: h.map((x: any) => String(x.year)), axisLabel: { color: '#5B6B76', fontSize: 11 } },
      yAxis: [
        {
          type: 'value',
          name: 'Debt / NCI (x)',
          nameTextStyle: { color: '#D7182A', fontSize: 10 },
          splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
          axisLabel: { color: '#D7182A', fontSize: 10.5, formatter: (v: number) => `${v}x` },
        },
        {
          type: 'value',
          name: 'Interest Coverage (x)',
          nameTextStyle: { color: '#334B58', fontSize: 10 },
          splitLine: { show: false },
          axisLabel: { color: '#334B58', fontSize: 10.5, formatter: (v: number) => `${v}x` },
        },
      ],
      series: [
        {
          name: 'Debt-to-Net Cash Income (x)',
          type: 'bar',
          barMaxWidth: 16,
          itemStyle: { color: 'rgba(215, 24, 42, 0.72)', borderRadius: [2, 2, 0, 0] },
          data: h.map((x: any) => (x.debt_to_nci != null ? Number(x.debt_to_nci.toFixed(2)) : null)),
        },
        {
          name: 'Interest Coverage Ratio (x)',
          type: 'line',
          yAxisIndex: 1,
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 2.5, color: OFA_COLORS.bluewood },
          itemStyle: { color: OFA_COLORS.bluewood },
          data: h.map((x: any) => x.interest_coverage),
        },
      ],
    };
  }, [data]);

  const lendersOption = useMemo(() => {
    if (!data?.lenders) return {};
    const rows = [...data.lenders].filter((l: any) => (l.current || 0) > 0).reverse();
    return {
      grid: { left: 12, right: 72, top: 10, bottom: 20, containLabel: true },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (p: any) =>
          `<strong>${p[0].name}</strong>: ${formatCurrency(p[0].value)} (${formatPercent(p[0].data.share)})`,
      },
      xAxis: {
        type: 'value',
        splitNumber: 3,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 10.5, formatter: (v: number) => formatCurrency(v) },
      },
      yAxis: {
        type: 'category',
        data: rows.map((r: any) => r.lender),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: '#1A242B', fontSize: 11 },
      },
      series: [
        {
          type: 'bar',
          barMaxWidth: 22,
          data: rows.map((r: any, idx: number) => ({
            value: r.current,
            share: r.share_pct,
            itemStyle: {
              color: idx === rows.length - 1 ? OFA_COLORS.crimson : idx === rows.length - 2 ? OFA_COLORS.bluewood : '#94A3B8',
              borderRadius: [0, 3, 3, 0],
            },
          })),
          label: {
            show: true,
            position: 'right',
            fontSize: 11,
            fontWeight: 600,
            color: '#1A242B',
            formatter: (p: any) => `${formatCurrency(p.value)} (${formatPercent(p.data.share, { decimals: 0 })})`,
          },
        },
      ],
    };
  }, [data]);

  if (loading || !data) {
    return <div className="py-20 text-center text-sm text-[#5B6B76]">Loading farm balance sheet & debt accounts...</div>;
  }

  const h = data.headline;
  const isSectorFfs = data.mode === 'sector_ffs';

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
            {isSectorFfs
              ? `Sector Farm Balance Sheet (Average per Farm) · Table 32-10-0102-01 (${data.year})`
              : 'Agricultural Sector Balance Sheet & Debt · Tables 32-10-0056-01 & 32-10-0051-01'}
          </div>
          <h2 className="mt-0.5 text-xl font-display font-extrabold text-[#1A242B]">
            {isSectorFfs
              ? `${geoName} ${sector.farm_type} Farms Averaged ${formatCurrency(h.equity, { prose: true })} Net Worth & ${formatCurrency(h.total_liabilities, { prose: true })} Debt (${data.year})`
              : `${geoName} Farm Sector Equity Reached ${formatCurrency(h.equity, { prose: true })} Alongside ${formatCurrency(h.total_liabilities, { prose: true })} in Debt (${year})`}
          </h2>
          <p className="text-xs text-[#5B6B76] mt-1">
            {isSectorFfs
              ? `${data.source_note}${h.farm_count ? ` · ${formatCount(h.farm_count)} farms represented.` : ''}`
              : 'Links annual cash earnings directly to balance-sheet solvency, land appreciation, lender market share, and interest coverage resilience.'}
          </p>
        </div>
        <a
          href={exportCsvUrl('balance_sheet', geo, year, basis, {
            farm_type: isSectorFfs ? sector.farm_type : undefined,
          })}
          className="px-3 py-1.5 rounded-lg text-xs font-medium border border-[#E2DBD2] text-[#334B58] hover:border-[#334B58] bg-white inline-flex items-center gap-1 shrink-0"
        >
          <Download className="w-3.5 h-3.5" /> CSV
        </a>
      </div>

      {/* Headline Solvency KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
        <KpiCard
          label="Total Farm Assets"
          value={h.total_assets}
          yoyDiff={h.total_assets != null && h.total_assets_prior != null ? h.total_assets - h.total_assets_prior : null}
          accent="bluewood"
        />
        <KpiCard
          label="Total Liabilities (Debt)"
          value={h.total_liabilities}
          yoyDiff={h.total_liabilities != null && h.total_liabilities_prior != null ? h.total_liabilities - h.total_liabilities_prior : null}
          invertColors
          accent="crimson"
        />
        <KpiCard
          label="Farm Sector Equity"
          value={h.equity}
          yoyDiff={h.equity != null && h.equity_prior != null ? h.equity - h.equity_prior : null}
          accent="bluewood"
        />
        <KpiCard
          label="Debt-to-Net Cash Income"
          value={h.debt_to_nci}
          unit="ratio"
          subtitle="Years of NCI to retire debt"
          accent="tulip"
        />
        <KpiCard
          label="Interest Coverage Ratio"
          value={h.interest_coverage}
          unit="ratio"
          subtitle={`Debt-to-Asset: ${formatPercent(h.debt_to_asset)}`}
          accent="neutral"
        />
      </div>

      {/* Assets/Equity Trend + Debt-to-NCI Solvency Pulse */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-6 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B]">
            {data.history?.length >= 2
              ? `${data.history[0].year}–${data.history[data.history.length - 1].year} `
              : ''}
            {isSectorFfs ? 'Net Worth, Long-Term Assets & Debt' : 'Equity, Real Estate & Debt Growth'} ({geoName})
          </h3>
          <EChart option={equityHistoryOption} height={310} />
        </div>
        <div className="xl:col-span-6 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B]">
            Cash Flow Debt Burden & Interest Coverage ({geoName})
          </h3>
          <p className="text-xs text-[#5B6B76] mt-0.5">
            Higher Debt/NCI means tighter cash leverage; higher Interest Coverage means greater debt-service cushion
          </p>
          <EChart option={solvencyOption} height={295} />
        </div>
      </div>

      {/* Asset Composition + Debt by Lender + Official StatCan Ratios */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {!isSectorFfs && (
        <div className="xl:col-span-6 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B] mb-1">
            Farm Debt Outstanding by Lender ({geoName}, {year})
          </h3>
          <p className="text-xs text-[#5B6B76] mb-2">Source: Table 32-10-0051-01</p>
          <EChart option={lendersOption} height={280} />
        </div>
        )}

        <div className={`${isSectorFfs ? 'xl:col-span-12' : 'xl:col-span-6'} bg-white rounded-xl border border-[#E2DBD2] p-5 space-y-4`}>
          <div>
            <h3 className="font-display font-bold text-base text-[#1A242B] mb-2">
              Asset Composition ({data.year})
            </h3>
            <div className="space-y-2">
              {data.assets_breakdown.map((a: any) => {
                const share = h.total_assets ? (a.current / h.total_assets) * 100 : 0;
                return (
                  <div key={a.item} className="flex items-center gap-2 text-xs">
                    <span className="w-48 truncate font-medium text-[#1A242B]">{a.label}</span>
                    <div className="flex-1 h-2 bg-[#EDE6DE] rounded-full overflow-hidden">
                      <div className="h-full bg-[#334B58] rounded-full" style={{ width: `${Math.max(1.5, share)}%` }} />
                    </div>
                    <span className="w-20 text-right font-bold tabular-nums text-[#1A242B]">
                      {formatCurrency(a.current)}
                    </span>
                    <span className="w-12 text-right tabular-nums text-[#64748B]">{formatPercent(share)}</span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="pt-3 border-t border-[#EDE6DE]">
            <h4 className="font-display font-bold text-xs uppercase text-[#334B58] mb-2">
              Official Statistics Canada Financial Ratios ({data.year})
            </h4>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 text-xs tabular-nums">
              {data.ratios.map((r: any) => (
                <div key={r.item} className="rounded bg-[#FAF8F5] border border-[#EDE6DE] p-2.5">
                  <div className="text-[10px] text-[#5B6B76]">{r.label}</div>
                  <div className="text-sm font-display font-extrabold text-[#1A242B] mt-0.5">
                    {r.unit === '%' ? formatPercent(r.current) : formatRatio(r.current, r.unit)}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
