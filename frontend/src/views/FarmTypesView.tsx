import React, { useEffect, useMemo, useState } from 'react';
import { Download } from 'lucide-react';
import { EChart } from '../components/EChart';
import { DollarBasis, SectorProfile } from '../types/api';
import { apiGet, exportCsvUrl } from '../utils/api';
import { formatCount, formatCurrency, formatPercent, OFA_COLORS } from '../utils/format';

interface FarmTypesViewProps {
  geo: string;
  geoName: string;
  year: number;
  basis: DollarBasis;
  sector: SectorProfile;
}

const REVENUE_CLASSES = [
  'All revenue classes',
  'Under $10,000',
  '$10,000 to $24,999',
  '$25,000 to $49,999',
  '$50,000 to $99,999',
  '$100,000 to $249,999',
  '$250,000 to $499,999',
  '$500,000 to $999,999',
  '$1,000,000 to $1,999,999',
  '$2,000,000 and over',
];

export const FarmTypesView: React.FC<FarmTypesViewProps> = ({ geo, geoName, year, basis, sector }) => {
  const [estimateType, setEstimateType] = useState<'Average per farm' | 'Total estimate'>('Average per farm');
  const [revenueClass, setRevenueClass] = useState<string>('All revenue classes');
  const [selectedFarmType, setSelectedFarmType] = useState<string>(
    sector.id !== 'all' ? sector.farm_type : 'Dairy'
  );
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (sector.id !== 'all') {
      setSelectedFarmType(sector.farm_type);
    }
  }, [sector.id, sector.farm_type]);

  const clampedYear = Math.max(2015, Math.min(2025, year));

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    apiGet(
      '/api/farm-types',
      {
        geo,
        year: clampedYear,
        revenue_class: revenueClass,
        estimate_type: estimateType,
        selected_farm_type: selectedFarmType,
        basis,
      },
      ctrl.signal
    )
      .then(setData)
      .catch((err) => {
        if (err?.name !== 'AbortError') console.error(err);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [geo, clampedYear, revenueClass, estimateType, selectedFarmType, basis]);

  const comparisonOption = useMemo(() => {
    if (!data?.comparison) return {};
    const rows = data.comparison
      .filter((r: any) => !['All Farm Types', 'All Crop Farms', 'All Livestock Farms'].includes(r.farm_type))
      .filter((r: any) => r.noi !== null)
      .sort((a: any, b: any) => (a.noi || 0) - (b.noi || 0));

    return {
      grid: { left: 12, right: 72, top: 34, bottom: 20, containLabel: true },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (params: any) => {
          const ft = params[0].name;
          const rec = rows.find((r: any) => r.farm_type === ft);
          if (!rec) return '';
          return `<div style="font-family:Roboto,sans-serif;font-size:12px;">
            <strong>${ft}</strong> (${formatCount(rec.farm_count)} farms)<br/>
            Net Operating Income: <strong>${formatCurrency(rec.noi)}</strong><br/>
            • Net Market Income: ${formatCurrency(rec.net_market_income)}<br/>
            • Net Program Payments: ${formatCurrency(rec.net_program_payments)}<br/>
            NOI After CCA: <strong>${formatCurrency(rec.noi_adj_cca)}</strong><br/>
            Operating Margin: <strong>${formatPercent(rec.margin_pct)}</strong>
            <div style="font-size:10px;color:#64748B;margin-top:3px">Click bar to inspect full sector income statement</div>
          </div>`;
        },
      },
      legend: { top: 0, right: 8, textStyle: { fontSize: 11, color: '#334B58' } },
      xAxis: {
        type: 'value',
        splitNumber: 4,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => formatCurrency(v) },
      },
      yAxis: {
        type: 'category',
        data: rows.map((r: any) => r.farm_type),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: '#1A242B', fontSize: 11.5 },
      },
      series: [
        {
          name: 'Net Market Income',
          type: 'bar',
          stack: 'noi',
          barMaxWidth: 22,
          data: rows.map((r: any) => ({
            value: r.net_market_income ?? 0,
            itemStyle: {
              color: r.farm_type === selectedFarmType ? OFA_COLORS.crimson : OFA_COLORS.bluewood,
            },
          })),
        },
        {
          name: 'Net Program Payments',
          type: 'bar',
          stack: 'noi',
          barMaxWidth: 22,
          itemStyle: { color: OFA_COLORS.tulip },
          data: rows.map((r: any) => r.net_program_payments ?? 0),
          label: {
            show: true,
            position: 'right',
            fontSize: 11,
            fontWeight: 600,
            color: '#1A242B',
            formatter: (p: any) => {
              const rec = rows[p.dataIndex];
              return formatCurrency(rec?.noi);
            },
          },
        },
      ],
    };
  }, [data, selectedFarmType]);

  const scaleOption = useMemo(() => {
    if (!data?.scale_curve) return {};
    const rows = data.scale_curve;
    return {
      grid: { left: 12, right: 44, top: 34, bottom: 52, containLabel: true },
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11, color: '#334B58' } },
      xAxis: {
        type: 'category',
        data: rows.map((r: any) => r.revenue_class.replace('$1,000,000 to $1,999,999', '$1M–$2M').replace('$2,000,000 and over', '$2M+').replace(' to ', '–')),
        axisLabel: { color: '#334B58', fontSize: 10, rotate: 28, interval: 0 },
      },
      yAxis: [
        {
          type: 'value',
          name: 'Avg NOI / Farm',
          nameTextStyle: { color: '#5B6B76', fontSize: 10 },
          splitNumber: 4,
          splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
          axisLabel: { color: '#5B6B76', fontSize: 10.5, formatter: (v: number) => formatCurrency(v) },
        },
        {
          type: 'value',
          name: 'Margin %',
          nameTextStyle: { color: '#5B6B76', fontSize: 10 },
          splitLine: { show: false },
          axisLabel: { color: '#D7182A', fontSize: 10.5, formatter: (v: number) => `${v}%` },
        },
      ],
      series: [
        {
          name: 'Average NOI per Farm',
          type: 'bar',
          barMaxWidth: 28,
          itemStyle: { color: OFA_COLORS.bluewood, borderRadius: [3, 3, 0, 0] },
          data: rows.map((r: any) => r.avg_noi),
        },
        {
          name: 'Operating Margin (%)',
          type: 'line',
          yAxisIndex: 1,
          smooth: 0.15,
          lineStyle: { width: 2.5, color: OFA_COLORS.crimson },
          itemStyle: { color: OFA_COLORS.crimson },
          data: rows.map((r: any) => (r.margin_pct != null ? Number(r.margin_pct.toFixed(1)) : null)),
        },
      ],
    };
  }, [data]);

  const sectorTrendOption = useMemo(() => {
    if (!data?.trend) return {};
    return {
      grid: { left: 12, right: 16, top: 34, bottom: 24, containLabel: true },
      tooltip: {
        trigger: 'axis',
        formatter: (params: any) =>
          `<strong>${params[0].axisValue}</strong><br/>` +
          params.map((p: any) => `${p.marker}${p.seriesName}: <strong>${formatCurrency(p.value)}</strong>`).join('<br/>'),
      },
      legend: { top: 0, textStyle: { fontSize: 11, color: '#334B58' } },
      xAxis: { type: 'category', data: data.trend.map((t: any) => String(t.year)), axisLabel: { color: '#5B6B76', fontSize: 11 } },
      yAxis: {
        type: 'value',
        splitNumber: 4,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => formatCurrency(v) },
      },
      series: [
        {
          name: 'Net Operating Income',
          type: 'line',
          smooth: 0.15,
          lineStyle: { width: 3, color: OFA_COLORS.crimson },
          itemStyle: { color: OFA_COLORS.crimson },
          data: data.trend.map((t: any) => t.noi),
        },
        {
          name: 'Net Market Income',
          type: 'line',
          smooth: 0.15,
          lineStyle: { width: 2, color: OFA_COLORS.bluewood, type: 'dashed' },
          itemStyle: { color: OFA_COLORS.bluewood },
          data: data.trend.map((t: any) => t.net_market_income),
        },
        {
          name: 'NOI Adjusted for CCA',
          type: 'line',
          smooth: 0.15,
          lineStyle: { width: 2, color: OFA_COLORS.tulip },
          itemStyle: { color: OFA_COLORS.tulip },
          data: data.trend.map((t: any) => t.noi_adj_cca),
        },
      ],
    };
  }, [data]);

  if (loading || !data) {
    return <div className="py-20 text-center text-sm text-[#5B6B76]">Loading ATDP farm-type & scale economics...</div>;
  }

  const expenseLines = (data.statement || [])
    .filter((s: any) => s.metric.startsWith('Expense - ') && !s.metric.includes('Total ') && s.current != null && s.current > 0)
    .sort((a: any, b: any) => (b.current || 0) - (a.current || 0));

  const revenueLines = (data.statement || [])
    .filter((s: any) => s.metric.startsWith('Revenue - ') && !s.metric.includes('Total ') && s.current != null && s.current > 0)
    .sort((a: any, b: any) => (b.current || 0) - (a.current || 0));

  const selectedRec = data.comparison.find((r: any) => r.farm_type === selectedFarmType);

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
            Farm-Level Taxation Accounts (ATDP) · Table 32-10-0136-01 (2015–2025)
          </div>
          <h2 className="mt-0.5 text-xl font-display font-extrabold text-[#1A242B]">
            {geoName} Profitability & Cost Structure by Farm Type ({clampedYear})
          </h2>
          <p className="text-xs text-[#5B6B76] mt-1">
            Unlike aggregate provincial accounts, ATDP isolates sector-specific operating expenses, margins, and Net
            Operating Income across 14 farm types and 10 revenue size tiers.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <div className="inline-flex rounded-lg border border-[#E2DBD2] overflow-hidden">
            {(['Average per farm', 'Total estimate'] as const).map((et) => (
              <button
                key={et}
                onClick={() => setEstimateType(et)}
                className={`px-3 py-1.5 font-medium ${
                  estimateType === et ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'
                }`}
              >
                {et === 'Average per farm' ? 'Per Farm Avg' : 'Sector Total'}
              </button>
            ))}
          </div>
          <select
            value={revenueClass}
            onChange={(e) => setRevenueClass(e.target.value)}
            className="px-3 py-1.5 rounded-lg border border-[#E2DBD2] bg-[#FAF8F5] font-medium text-[#1A242B]"
          >
            {REVENUE_CLASSES.map((rc) => (
              <option key={rc} value={rc}>
                {rc}
              </option>
            ))}
          </select>
          <a
            href={exportCsvUrl('farm_types', geo, clampedYear, basis)}
            className="px-3 py-1.5 rounded-lg font-medium border border-[#E2DBD2] text-[#334B58] hover:border-[#334B58] bg-white inline-flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5" /> CSV
          </a>
        </div>
      </div>

      {/* Main Comparison Chart + Farm-Type Table */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-6 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B]">
            Net Operating Income by Farm Type ({estimateType === 'Average per farm' ? 'Per Farm' : 'Total'})
          </h3>
          <p className="text-xs text-[#5B6B76] mt-0.5 mb-2">
            Market income vs. government program payments — click any bar to inspect that sector's exact cost structure
          </p>
          <EChart
            option={comparisonOption}
            height={390}
            onChartClick={(p) => {
              if (p?.name) setSelectedFarmType(p.name);
            }}
          />
        </div>

        <div className="xl:col-span-6 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B] mb-2">
            All 14 Farm Types Scorecard ({geoName}, {clampedYear})
          </h3>
          <div className="overflow-x-auto max-h-[395px] overflow-y-auto border border-[#E2DBD2] rounded-lg">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#EDE6DE] text-[#334B58] font-display text-[11px] sticky top-0">
                <tr>
                  <th className="py-2 px-3">Farm Type</th>
                  <th className="py-2 px-2 text-right">Farms</th>
                  <th className="py-2 px-2 text-right">Revenues</th>
                  <th className="py-2 px-2 text-right">NOI</th>
                  <th className="py-2 px-2 text-right">After CCA</th>
                  <th className="py-2 px-2 text-right">Margin</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EDE6DE] tabular-nums">
                {data.comparison.map((r: any) => (
                  <tr
                    key={r.farm_type}
                    onClick={() => setSelectedFarmType(r.farm_type)}
                    className={`cursor-pointer hover:bg-[#FAF8F5] ${
                      selectedFarmType === r.farm_type ? 'bg-[#D7182A]/8 font-semibold' : ''
                    }`}
                  >
                    <td className="py-2 px-3 text-[#1A242B]">{r.farm_type}</td>
                    <td className="py-2 px-2 text-right text-[#5B6B76]">{formatCount(r.farm_count)}</td>
                    <td className="py-2 px-2 text-right text-[#1A242B]">{formatCurrency(r.revenues)}</td>
                    <td className="py-2 px-2 text-right font-bold text-[#334B58]">{formatCurrency(r.noi)}</td>
                    <td className="py-2 px-2 text-right text-[#5B6B76]">{formatCurrency(r.noi_adj_cca)}</td>
                    <td className="py-2 px-2 text-right font-semibold text-[#D7182A]">
                      {formatPercent(r.margin_pct)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Selected Sector Deep Dive: Income Statement + Trend + Scale Curve */}
      <div className="bg-white rounded-xl border-2 border-[#334B58]/25 p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#EDE6DE] pb-3">
          <div>
            <span className="text-[10px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
              Selected Sector Deep Dive · {estimateType}
            </span>
            <h3 className="font-display font-extrabold text-lg text-[#1A242B]">
              {selectedFarmType} ({geoName}, {clampedYear})
            </h3>
          </div>
          {selectedRec && (
            <div className="flex flex-wrap gap-4 text-xs tabular-nums">
              <div>
                <span className="text-[#64748B]">Farms:</span>{' '}
                <strong className="text-[#1A242B]">{formatCount(selectedRec.farm_count)}</strong>
              </div>
              <div>
                <span className="text-[#64748B]">Revenues:</span>{' '}
                <strong className="text-[#1A242B]">{formatCurrency(selectedRec.revenues)}</strong>
              </div>
              <div>
                <span className="text-[#64748B]">Expenses:</span>{' '}
                <strong className="text-[#D7182A]">{formatCurrency(selectedRec.expenses)}</strong>
              </div>
              <div>
                <span className="text-[#64748B]">NOI:</span>{' '}
                <strong className="text-[#334B58]">{formatCurrency(selectedRec.noi)}</strong>
              </div>
              <div>
                <span className="text-[#64748B]">Operating Margin:</span>{' '}
                <strong className="text-[#334B58]">{formatPercent(selectedRec.margin_pct)}</strong>
              </div>
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          {/* Sector Revenue & Expense Breakdown */}
          <div className="xl:col-span-5 grid grid-cols-1 md:grid-cols-2 xl:grid-cols-1 gap-4">
            <div className="rounded-lg border border-[#E2DBD2] p-3.5 bg-[#FAF8F5]">
              <h4 className="font-display font-bold text-xs uppercase tracking-wider text-[#334B58] mb-2">
                Top Sector Operating Expenses ({selectedFarmType})
              </h4>
              <div className="space-y-1.5 max-h-[240px] overflow-y-auto pr-1">
                {expenseLines.slice(0, 14).map((e: any) => {
                  const pctExp = selectedRec?.expenses ? (e.current / selectedRec.expenses) * 100 : 0;
                  return (
                    <div key={e.metric} className="flex items-center justify-between gap-2 text-xs">
                      <span className="text-[#1A242B] truncate" title={e.metric}>
                        {e.metric.replace('Expense - ', '')}
                      </span>
                      <div className="shrink-0 tabular-nums text-right">
                        <span className="font-semibold text-[#1A242B]">{formatCurrency(e.current)}</span>
                        <span className="ml-1.5 text-[10px] text-[#64748B] w-10 inline-block">
                          {formatPercent(pctExp)}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="rounded-lg border border-[#E2DBD2] p-3.5 bg-[#FAF8F5]">
              <h4 className="font-display font-bold text-xs uppercase tracking-wider text-[#334B58] mb-2">
                Top Sector Revenue Streams ({selectedFarmType})
              </h4>
              <div className="space-y-1.5 max-h-[180px] overflow-y-auto pr-1">
                {revenueLines.slice(0, 10).map((r: any) => (
                  <div key={r.metric} className="flex items-center justify-between gap-2 text-xs">
                    <span className="text-[#1A242B] truncate">{r.metric.replace('Revenue - ', '')}</span>
                    <span className="font-semibold text-[#334B58] tabular-nums">{formatCurrency(r.current)}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* 10-Year Trend + Scale Curve */}
          <div className="xl:col-span-7 space-y-4">
            <div>
              <h4 className="font-display font-bold text-sm text-[#1A242B]">
                10-Year Profitability Trend — {selectedFarmType}
              </h4>
              <EChart option={sectorTrendOption} height={215} />
            </div>
            <div>
              <h4 className="font-display font-bold text-sm text-[#1A242B]">
                Farm-Size Scale Economics — {selectedFarmType} ({clampedYear})
              </h4>
              <p className="text-[11px] text-[#5B6B76]">
                Average Net Operating Income per farm and operating margin across all 9 farm revenue size classes
              </p>
              <EChart option={scaleOption} height={235} />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
