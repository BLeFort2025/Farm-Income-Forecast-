import React, { useEffect, useMemo, useState } from 'react';
import { Download, ArrowRight } from 'lucide-react';
import { EChart } from '../components/EChart';
import { KpiCard } from '../components/KpiCard';
import { MetricExplainer } from '../components/MetricExplainer';
import { DollarBasis, NavTab, SectorProfile } from '../types/api';
import { apiGet, exportCsvUrl } from '../utils/api';
import { formatCount, formatCurrency, formatPercent, OFA_COLORS } from '../utils/format';
import { INCOME_AND_CORE_MEASURES } from '../utils/metricDefinitions';

interface OverviewViewProps {
  geo: string;
  geoName: string;
  compareGeo: string;
  compareGeoName: string;
  year: number;
  basis: DollarBasis;
  cpiBaseYear: number;
  sector: SectorProfile;
  onNavigate: (tab: NavTab) => void;
}

export const OverviewView: React.FC<OverviewViewProps> = ({
  geo,
  geoName,
  compareGeo,
  compareGeoName,
  year,
  basis,
  cpiBaseYear,
  sector,
  onNavigate,
}) => {
  const isSectorMode = sector.id !== 'all';

  // Aggregate mode state
  const [data, setData] = useState<any>(null);
  const [trendMetric, setTrendMetric] = useState<'nci' | 'rni' | 'tni' | 'nva' | 'operating_margin'>('nci');
  const [fullHistory, setFullHistory] = useState(false);
  const [showMarketSplit, setShowMarketSplit] = useState(false);

  // Sector mode state
  const [sectorData, setSectorData] = useState<any>(null);
  const [estimateType, setEstimateType] = useState<'Average per farm' | 'Total estimate'>('Average per farm');
  const [includeLegacy, setIncludeLegacy] = useState(false);

  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    const req = !isSectorMode
      ? apiGet(
          '/api/overview',
          {
            geo,
            compare_geo: compareGeo || undefined,
            year,
            basis,
            full_history: fullHistory,
          },
          ctrl.signal
        ).then(setData)
      : apiGet(
          '/api/sector/overview',
          {
            geo,
            sector_id: sector.id,
            year,
            estimate_type: estimateType,
            basis,
            include_legacy: includeLegacy,
          },
          ctrl.signal
        ).then(setSectorData);
    req
      .catch((err) => {
        if (err?.name !== 'AbortError') console.error(err);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [isSectorMode, geo, compareGeo, year, basis, fullHistory, sector.id, estimateType, includeLegacy]);

  // --- AGGREGATE MODE CHARTS ---
  const waterfallOption = useMemo(() => {
    if (isSectorMode || !data?.accounting_waterfall) return {};
    const steps = data.accounting_waterfall;
    const labels = steps.map((s: any) => s.label);
    const baseData: number[] = [];
    const barData: any[] = [];
    let running = 0;

    for (const s of steps) {
      const v = Number(s.value || 0);
      if (s.kind === 'subtotal' || s.kind === 'total') {
        baseData.push(v >= 0 ? 0 : v);
        barData.push({
          value: Math.abs(v),
          rawValue: v,
          drill: s.drill,
          itemStyle: {
            color: s.kind === 'total' ? OFA_COLORS.crimson : OFA_COLORS.bluewood,
            borderRadius: [3, 3, 0, 0],
          },
        });
        running = v;
      } else {
        const low = Math.min(running, running + v);
        baseData.push(low);
        const fill =
          s.kind === 'program'
            ? OFA_COLORS.tulip
            : v >= 0
            ? OFA_COLORS.bluewoodLight
            : OFA_COLORS.valencia;
        barData.push({
          value: Math.abs(v),
          rawValue: v,
          drill: s.drill,
          itemStyle: { color: fill, borderRadius: [3, 3, 3, 3] },
        });
        running += v;
      }
    }

    return {
      grid: { left: 16, right: 16, top: 38, bottom: 52, containLabel: true },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (params: any) => {
          const item = params.find((p: any) => p.seriesName === 'Amount');
          if (!item) return '';
          const raw = item.data.rawValue;
          return `<div style="font-family:Roboto,sans-serif;font-size:12px;">
            <strong style="color:#1A242B">${item.name}</strong><br/>
            <span style="font-size:14px;font-weight:700;color:${raw < 0 ? '#D7182A' : '#334B58'}">
              ${formatCurrency(raw)}
            </span>
          </div>`;
        },
      },
      xAxis: {
        type: 'category',
        data: labels,
        axisLine: { lineStyle: { color: '#CBD5E1' } },
        axisTick: { show: false },
        axisLabel: { color: '#334B58', fontSize: 11, interval: 0, rotate: 22 },
      },
      yAxis: {
        type: 'value',
        splitNumber: 4,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (val: number) => formatCurrency(val) },
      },
      series: [
        { name: 'Base', type: 'bar', stack: 'wf', silent: true, itemStyle: { color: 'transparent' }, data: baseData },
        {
          name: 'Amount',
          type: 'bar',
          stack: 'wf',
          barMaxWidth: 44,
          label: {
            show: true,
            position: 'top',
            distance: 5,
            fontSize: 11,
            fontWeight: 600,
            color: '#1A242B',
            formatter: (p: any) => formatCurrency(p.data.rawValue),
          },
          data: barData,
        },
      ],
    };
  }, [isSectorMode, data]);

  const trendOption = useMemo(() => {
    if (isSectorMode || !data?.history) return {};
    const hist = data.history;
    const years = hist.map((h: any) => h.year);
    const metricLabels: Record<string, string> = {
      nci: 'Net Cash Income',
      rni: 'Realized Net Income',
      tni: 'Total Net Income',
      nva: 'Net Value Added',
      operating_margin: 'Cash Operating Margin (%)',
    };
    const isPct = trendMetric === 'operating_margin';

    const series: any[] = [];
    if (showMarketSplit && trendMetric === 'nci') {
      series.push(
        { name: 'Market Cash Income', type: 'bar', stack: 'nci_split', itemStyle: { color: OFA_COLORS.bluewood }, data: hist.map((h: any) => h.market_cash_income) },
        { name: 'Direct Program Payments', type: 'bar', stack: 'nci_split', itemStyle: { color: OFA_COLORS.tulip }, data: hist.map((h: any) => h.direct_payments) }
      );
    } else {
      series.push({
        name: `${geoName} — ${metricLabels[trendMetric]}`,
        type: 'line',
        smooth: 0.15,
        showSymbol: false,
        lineStyle: { width: 3, color: OFA_COLORS.crimson },
        itemStyle: { color: OFA_COLORS.crimson },
        areaStyle: {
          color: {
            type: 'linear', x: 0, y: 0, x2: 0, y2: 1,
            colorStops: [{ offset: 0, color: 'rgba(215, 24, 42, 0.16)' }, { offset: 1, color: 'rgba(215, 24, 42, 0.01)' }],
          },
        },
        data: hist.map((h: any) => h[trendMetric]),
      });

      if (data.compare?.history && !showMarketSplit) {
        const cmpMap = new Map(data.compare.history.map((c: any) => [c.year, c[trendMetric]]));
        series.push({
          name: `${compareGeoName} — ${metricLabels[trendMetric]}`,
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 2, color: OFA_COLORS.bluewood, type: 'dashed' },
          itemStyle: { color: OFA_COLORS.bluewood },
          data: years.map((y: number) => cmpMap.get(y) ?? null),
        });
      }
    }

    return {
      grid: { left: 16, right: 20, top: 32, bottom: 28, containLabel: true },
      tooltip: {
        trigger: 'axis',
        formatter: (params: any) =>
          `<div style="font-family:Roboto,sans-serif;"><div style="font-weight:700;margin-bottom:4px;">${params[0]?.axisValue}</div>` +
          params.map((p: any) => `<div style="display:flex;justify-content:space-between;gap:14px;font-size:12px;"><span>${p.marker}${p.seriesName}</span><strong>${isPct ? formatPercent(p.value) : formatCurrency(p.value)}</strong></div>`).join('') +
          `</div>`,
      },
      legend: { show: series.length > 1, top: 0, right: 8, textStyle: { fontSize: 11, color: '#334B58' } },
      xAxis: { type: 'category', data: years.map(String), axisLabel: { color: '#5B6B76', fontSize: 11 } },
      yAxis: {
        type: 'value',
        splitNumber: 4,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (val: number) => (isPct ? formatPercent(val, { decimals: 0 }) : formatCurrency(val)) },
      },
      series,
    };
  }, [isSectorMode, data, trendMetric, showMarketSplit, geoName, compareGeoName]);

  const vaOption = useMemo(() => {
    if (isSectorMode) return {};
    const dist = (data?.value_added?.distribution || []).filter((d: any) => d.value !== null && d.value !== undefined);
    if (!dist.length) return {};
    const sorted = [...dist].sort((a, b) => (a.value || 0) - (b.value || 0));
    return {
      grid: { left: 12, right: 64, top: 12, bottom: 16, containLabel: true },
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, formatter: (p: any) => `<strong>${p[0].name}</strong>: ${formatCurrency(p[0].value)}` },
      xAxis: { type: 'value', splitNumber: 3, splitLine: { lineStyle: { color: OFA_COLORS.gridline } }, axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => formatCurrency(v) } },
      yAxis: { type: 'category', data: sorted.map((d) => d.label), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: '#1A242B', fontSize: 11 } },
      series: [{
        type: 'bar',
        barMaxWidth: 22,
        data: sorted.map((d, i) => ({
          value: d.value,
          itemStyle: { color: i >= sorted.length - 2 ? OFA_COLORS.bluewood : d.label.includes('Interest') ? OFA_COLORS.crimson : '#94A3B8', borderRadius: [0, 3, 3, 0] },
        })),
        label: { show: true, position: 'right', fontSize: 11, fontWeight: 600, color: '#1A242B', formatter: (p: any) => formatCurrency(p.value) },
      }],
    };
  }, [isSectorMode, data]);

  // --- SECTOR MODE CHARTS ---
  const sectorWaterfallOption = useMemo(() => {
    if (!isSectorMode || !sectorData?.waterfall) return {};
    const steps = sectorData.waterfall.filter((s: any) => s.kind === 'total' || s.kind === 'subtotal' || Math.abs(s.value || 0) >= 1);
    const baseData: number[] = [];
    const barData: any[] = [];
    let running = 0;
    for (const s of steps) {
      const v = Number(s.value || 0);
      if (s.kind === 'subtotal' || s.kind === 'total') {
        baseData.push(v >= 0 ? 0 : v);
        barData.push({
          value: Math.abs(v),
          rawValue: v,
          itemStyle: { color: s.kind === 'total' ? OFA_COLORS.crimson : OFA_COLORS.bluewood, borderRadius: [3, 3, 0, 0] },
        });
        running = v;
      } else {
        baseData.push(Math.min(running, running + v));
        barData.push({
          value: Math.abs(v),
          rawValue: v,
          itemStyle: {
            color: s.kind === 'program' ? OFA_COLORS.tulip : v >= 0 ? OFA_COLORS.bluewoodLight : OFA_COLORS.valencia,
            borderRadius: [3, 3, 3, 3],
          },
        });
        running += v;
      }
    }
    return {
      grid: { left: 20, right: 16, top: 38, bottom: 56, containLabel: true },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (params: any) => {
          const item = params.find((p: any) => p.seriesName === 'Amount');
          return item ? `<strong>${item.name}</strong>: ${formatCurrency(item.data.rawValue)}` : '';
        },
      },
      xAxis: { type: 'category', data: steps.map((s: any) => s.label), axisLabel: { color: '#334B58', fontSize: 10.5, interval: 0, rotate: 24 } },
      yAxis: { type: 'value', splitNumber: 4, splitLine: { lineStyle: { color: OFA_COLORS.gridline } }, axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => formatCurrency(v) } },
      series: [
        { name: 'Base', type: 'bar', stack: 'swf', silent: true, itemStyle: { color: 'transparent' }, data: baseData },
        {
          name: 'Amount',
          type: 'bar',
          stack: 'swf',
          barMaxWidth: 42,
          label: { show: true, position: 'top', fontSize: 10.5, fontWeight: 600, color: '#1A242B', formatter: (p: any) => formatCurrency(p.data.rawValue) },
          data: barData,
        },
      ],
    };
  }, [isSectorMode, sectorData]);

  const sectorHistoryOption = useMemo(() => {
    if (!isSectorMode || !sectorData?.history) return {};
    const h = sectorData.history;
    const years = h.map((x: any) => String(x.year));
    const hasBreak = includeLegacy && years.includes('2015') && years.some((y: string) => Number(y) < 2015);
    return {
      grid: { left: 14, right: 16, top: 34, bottom: 26, containLabel: true },
      tooltip: {
        trigger: 'axis',
        formatter: (params: any) =>
          `<strong>${params[0].axisValue}</strong><br/>` +
          params.map((p: any) => `${p.marker}${p.seriesName}: <strong>${formatCurrency(p.value)}</strong>`).join('<br/>'),
      },
      legend: { top: 0, textStyle: { fontSize: 11, color: '#334B58' } },
      xAxis: { type: 'category', data: years, axisLabel: { color: '#5B6B76', fontSize: 11 } },
      yAxis: { type: 'value', splitNumber: 4, splitLine: { lineStyle: { color: OFA_COLORS.gridline } }, axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => formatCurrency(v) } },
      series: [
        {
          name: 'Operating Revenues',
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 2.2, color: OFA_COLORS.bluewood },
          itemStyle: { color: OFA_COLORS.bluewood },
          data: h.map((x: any) => x.revenues),
        },
        {
          name: 'Operating Expenses',
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 2, color: '#94A3B8', type: 'dashed' },
          itemStyle: { color: '#94A3B8' },
          data: h.map((x: any) => x.expenses),
        },
        {
          name: 'Net Operating Income',
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 3, color: OFA_COLORS.crimson },
          itemStyle: { color: OFA_COLORS.crimson },
          markLine: hasBreak
            ? {
                silent: true,
                symbol: 'none',
                lineStyle: { color: '#ECA842', type: 'dashed', width: 1.5 },
                label: { formatter: '2015 ATDP refresh', position: 'insideEndTop', fontSize: 10, color: '#8A5A0A' },
                data: [{ xAxis: '2015' }],
              }
            : undefined,
          data: h.map((x: any) => x.noi),
        },
      ],
    };
  }, [isSectorMode, sectorData, includeLegacy]);

  if (loading || (!isSectorMode && !data) || (isSectorMode && !sectorData)) {
    return <div className="py-20 text-center text-sm text-[#5B6B76]">Loading verified Statistics Canada income accounts for {geoName}...</div>;
  }

  // ==================== SECTOR / COMMODITY OVERVIEW MODE ====================
  if (isSectorMode && sectorData) {
    const k = sectorData.kpis;
    const spot = sectorData.commodity_spotlight;
    return (
      <div className="space-y-6">
        <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
              Sector & Commodity Income Lens · {sector.farm_type} ({basis === 'real' ? `Constant ${cpiBaseYear}$` : 'Nominal $'})
            </div>
            <h2 className="mt-1 text-xl md:text-2xl font-display font-extrabold text-[#1A242B] tracking-tight">
              {geoName} {sector.short_label || sector.label}: {formatCurrency(k.noi.current, { prose: true })}{' '}
              {estimateType === 'Average per farm' ? 'Avg NOI per Farm' : 'Total Sector NOI'} in {sectorData.year}
            </h2>
            <p className="mt-1 text-xs text-[#5B6B76]">
              {formatCount(k.farm_count)} {sector.farm_type} operations in {geoName} generated{' '}
              <strong>{formatCurrency(k.revenues.current)}</strong> in operating revenues against{' '}
              <strong>{formatCurrency(k.expenses.current)}</strong> in operating expenses (
              <strong>{formatPercent(k.operating_margin.current)}</strong> operating margin).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0 text-xs">
            <div className="inline-flex rounded-lg border border-[#E2DBD2] overflow-hidden">
              {(['Average per farm', 'Total estimate'] as const).map((et) => (
                <button
                  key={et}
                  onClick={() => {
                    setEstimateType(et);
                    if (et !== 'Average per farm') setIncludeLegacy(false);
                  }}
                  className={`px-3 py-1.5 font-medium ${estimateType === et ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'}`}
                >
                  {et === 'Average per farm' ? 'Per Farm Avg' : 'Sector Total'}
                </button>
              ))}
            </div>
            <button
              onClick={() => onNavigate('expenses')}
              className="px-3.5 py-2 font-display font-bold rounded-lg bg-[#D7182A] text-white hover:bg-[#DC4949] inline-flex items-center gap-1.5"
            >
              View Detailed Expenses
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Exact Commodity Spotlight Strip (e.g. Ontario Grain Corn exact Cash Receipts + 2026 YTD) */}
        {spot && (
          <div className="bg-[#EDE6DE]/70 rounded-xl border border-[#ECA842]/60 p-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div>
              <span className="inline-flex px-2 py-0.5 rounded text-[10px] font-display font-bold uppercase tracking-wider bg-[#D7182A] text-white">
                Exact Commodity Cash Receipts · StatCan 32-10-0045-01 & 32-10-0046-01
              </span>
              <h3 className="font-display font-extrabold text-base text-[#1A242B] mt-1">
                {geoName} {spot.label} Cash Receipts: {formatCurrency(spot.annual_receipts, { prose: true })} ({sectorData.year})
              </h3>
              <p className="text-xs text-[#334B58]">
                {formatPercent(spot.share_of_prov_fcr)} of all {geoName} farm cash receipts · YoY:{' '}
                <strong className={(spot.yoy_diff || 0) >= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}>
                  {formatCurrency(spot.yoy_diff, { signed: true })} ({formatPercent(spot.yoy_pct, { signed: true })})
                </strong>
              </p>
            </div>
            {spot.ytd_2026_q3 != null && (
              <div className="bg-white rounded-lg border border-[#E2DBD2] px-4 py-2.5 text-xs shrink-0 tabular-nums">
                <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
                  2026 Q1–Q3 YTD Pulse
                </div>
                <div className="text-base font-display font-extrabold text-[#1A242B]">
                  {formatCurrency(spot.ytd_2026_q3)}
                </div>
                <div className={`text-[11px] font-bold ${(spot.ytd_pct || 0) >= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}`}>
                  {formatPercent(spot.ytd_pct, { signed: true })} vs. Q1–Q3 2025
                </div>
              </div>
            )}
          </div>
        )}

        {/* Sector KPI Scorecard */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
          <KpiCard label="Net Operating Income (NOI)" value={k.noi.current} yoyDiff={k.noi.yoy_diff} yoyPct={k.noi.yoy_pct} vs5YrPct={k.noi.vs_5yr_pct} accent="crimson" />
          <KpiCard label="Net Market Income" value={k.net_market_income.current} yoyDiff={k.net_market_income.yoy_diff} yoyPct={k.net_market_income.yoy_pct} accent="bluewood" />
          <KpiCard label="NOI Adjusted for CCA" value={k.noi_adj_cca.current} yoyDiff={k.noi_adj_cca.yoy_diff} yoyPct={k.noi_adj_cca.yoy_pct} accent="tulip" />
          <KpiCard label="Operating Revenues" value={k.revenues.current} yoyDiff={k.revenues.yoy_diff} yoyPct={k.revenues.yoy_pct} accent="neutral" />
          <KpiCard
            label="Operating Margin"
            value={k.operating_margin.current}
            unit="percent"
            yoyDiff={k.operating_margin.yoy_diff}
            subtitle={`Expense ratio: ${formatPercent(k.operating_margin.expense_ratio)}`}
            accent="neutral"
          />
        </div>

        <MetricExplainer definition={INCOME_AND_CORE_MEASURES.noi} compact />

        {/* Sector Waterfall */}
        <div className="bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B]">
            {geoName} {sector.farm_type} Income Statement Bridge ({sectorData.year} · {estimateType})
          </h3>
          <p className="text-xs text-[#5B6B76] mt-0.5 mb-2">
            Reconciles sector revenues, the 4 major operating cost pillars, Net Operating Income, and Capital Cost Allowance
          </p>
          <EChart option={sectorWaterfallOption} height={330} />
        </div>

        {/* Multi-Year Trend + Sector Crop/Livestock Revenue Mix */}
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          <div className="xl:col-span-7 bg-white rounded-xl border border-[#E2DBD2] p-5">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <div>
                <h3 className="font-display font-bold text-base text-[#1A242B]">
                  {geoName} {sector.farm_type} Trajectory ({includeLegacy ? '1993' : '2015'}–{sectorData.year})
                </h3>
                <p className="text-xs text-[#5B6B76]">
                  {estimateType} · Table 32-10-0136-01{includeLegacy ? ' + Historical 32-10-0078-01' : ''}
                </p>
              </div>
              {estimateType === 'Average per farm' && (
                <button
                  onClick={() => setIncludeLegacy((v) => !v)}
                  className={`px-2.5 py-1 text-[11px] font-medium rounded border transition-colors ${
                    includeLegacy ? 'bg-[#334B58] text-white border-[#334B58]' : 'border-[#E2DBD2] text-[#334B58] hover:border-[#334B58]'
                  }`}
                >
                  {includeLegacy ? 'Showing 1993–2025 (33 Yrs)' : 'Extend Back to 1993'}
                </button>
              )}
            </div>
            <EChart option={sectorHistoryOption} height={300} />
          </div>

          <div className="xl:col-span-5 bg-white rounded-xl border border-[#E2DBD2] p-5">
            <h3 className="font-display font-bold text-base text-[#1A242B]">
              Revenue Composition Inside {geoName} {sector.farm_type} ({sectorData.year})
            </h3>
            <p className="text-xs text-[#5B6B76] mt-0.5 mb-3">
              Exact revenue sources reported on tax returns by farms in this sector
            </p>
            <div className="space-y-2.5">
              {sectorData.revenue_mix.slice(0, 10).map((rm: any) => (
                <div key={rm.metric} className="flex items-center gap-2 text-xs">
                  <span className={`w-40 truncate ${rm.is_focus ? 'font-display font-extrabold text-[#D7182A]' : 'font-medium text-[#1A242B]'}`}>
                    {rm.label}
                  </span>
                  <div className="flex-1 h-2.5 bg-[#EDE6DE] rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${Math.max(2, rm.share_pct || 0)}%`,
                        backgroundColor: rm.is_focus ? OFA_COLORS.crimson : OFA_COLORS.bluewood,
                      }}
                    />
                  </div>
                  <span className="w-20 text-right font-bold tabular-nums text-[#1A242B]">{formatCurrency(rm.value)}</span>
                  <span className="w-12 text-right tabular-nums text-[#5B6B76]">{formatPercent(rm.share_pct)}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    );
  }

  // ==================== ALL AGRICULTURE AGGREGATE MODE ====================
  const k = data.kpis;
  const nciYoY = k.nci.yoy_pct;
  const headlineClaim =
    nciYoY !== null && nciYoY !== undefined
      ? `${geoName} Net Cash Income ${nciYoY >= 0 ? 'rose' : 'fell'} ${formatPercent(Math.abs(nciYoY))} to ${formatCurrency(
          k.nci.current,
          { prose: true }
        )} in ${year}`
      : `${geoName} Farm Income Overview (${year})`;

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
            Aggregate Sectoral Income Accounts · {basis === 'real' ? `Constant ${cpiBaseYear} Dollars` : 'Nominal Dollars'}
          </div>
          <h2 className="mt-1 text-xl md:text-2xl font-display font-extrabold text-[#1A242B] tracking-tight">
            {headlineClaim}
          </h2>
          <p className="mt-1 text-sm text-[#5B6B76]">
            {formatCurrency(k.fcr.current, { prose: true })} in farm cash receipts minus{' '}
            {formatCurrency(k.opex.current, { prose: true })} in operating expenses left a{' '}
            <strong className="text-[#334B58]">{formatPercent(k.operating_margin.current)}</strong> cash operating
            margin; direct program payments{' '}
            {k.nci.current != null && k.nci.current > 0 && k.direct_payments.current != null ? (
              <>
                represented{' '}
                <strong className="text-[#334B58]">
                  {formatPercent((k.direct_payments.current / k.nci.current) * 100)}
                </strong>{' '}
                of Net Cash Income.
              </>
            ) : (
              <>
                totalled{' '}
                <strong className="text-[#334B58]">
                  {formatCurrency(k.direct_payments.current, { prose: true })}
                </strong>{' '}
                (Net Cash Income was negative or zero).
              </>
            )}
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <button
            onClick={() => onNavigate('drivers')}
            className="px-3.5 py-2 text-xs font-display font-bold rounded-lg bg-[#D7182A] text-white hover:bg-[#DC4949] transition-colors inline-flex items-center gap-1.5"
          >
            See What Drove {year} Change
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
          <a
            href={exportCsvUrl('net_farm_income', geo, year, basis)}
            className="px-3 py-2 text-xs font-medium rounded-lg border border-[#E2DBD2] text-[#334B58] hover:border-[#334B58] bg-[#FAF8F5] inline-flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            CSV
          </a>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
        <KpiCard label="Net Cash Income (NCI)" value={k.nci.current} yoyDiff={k.nci.yoy_diff} yoyPct={k.nci.yoy_pct} vs5YrPct={k.nci.vs_5yr_pct} accent="crimson" active={trendMetric === 'nci'} onClick={() => setTrendMetric('nci')} />
        <KpiCard label="Realized Net Income (RNI)" value={k.rni.current} yoyDiff={k.rni.yoy_diff} yoyPct={k.rni.yoy_pct} vs5YrPct={k.rni.vs_5yr_pct} accent="bluewood" active={trendMetric === 'rni'} onClick={() => setTrendMetric('rni')} />
        <KpiCard label="Total Net Income (TNI)" value={k.tni.current} yoyDiff={k.tni.yoy_diff} yoyPct={k.tni.yoy_pct} vs5YrPct={k.tni.vs_5yr_pct} accent="bluewood" active={trendMetric === 'tni'} onClick={() => setTrendMetric('tni')} />
        <KpiCard label="Net Value Added (NVA)" value={k.nva.current} yoyDiff={k.nva.yoy_diff} yoyPct={k.nva.yoy_pct} vs5YrPct={k.nva.vs_5yr_pct} accent="tulip" active={trendMetric === 'nva'} onClick={() => setTrendMetric('nva')} />
        <KpiCard label="Cash Operating Margin" value={k.operating_margin.current} unit="percent" yoyDiff={k.operating_margin.yoy_diff} subtitle={`OpEx ratio: ${formatPercent(k.expense_ratio.current)}`} accent="neutral" active={trendMetric === 'operating_margin'} onClick={() => setTrendMetric('operating_margin')} />
      </div>

      <MetricExplainer
        definition={INCOME_AND_CORE_MEASURES[trendMetric]}
        showIncomeComparison
        activeIncomeKey={trendMetric}
        onSelectIncomeKey={(mk) => setTrendMetric(mk)}
      />

      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2">
          <div>
            <h3 className="font-display font-bold text-base text-[#1A242B]">
              From Gross Cash Receipts to Total Net Income ({geoName}, {year})
            </h3>
            <p className="text-xs text-[#5B6B76] mt-0.5">
              100% accounting reconciliation across preferred Statistics Canada measures. Click any bar to drill into the underlying breakdown.
            </p>
          </div>
        </div>
        <EChart
          option={waterfallOption}
          height={340}
          onChartClick={(p) => {
            const drill = p?.data?.drill as NavTab | undefined;
            if (drill && drill !== 'overview') onNavigate(drill);
          }}
        />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-7 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="font-display font-bold text-base text-[#1A242B]">
                Historical Trajectory ({fullHistory ? '1926' : '1971'}–
                {data.history?.length ? data.history[data.history.length - 1].year : year})
              </h3>
              <p className="text-xs text-[#5B6B76]">
                Click any KPI card above to switch series{compareGeo ? ` · Dashed line shows ${compareGeoName}` : ''}
              </p>
            </div>
            <div className="flex items-center gap-2">
              {trendMetric === 'nci' && (
                <button
                  onClick={() => setShowMarketSplit((s) => !s)}
                  className={`px-2.5 py-1 text-[11px] font-medium rounded border transition-colors ${
                    showMarketSplit ? 'bg-[#334B58] text-white border-[#334B58]' : 'border-[#E2DBD2] text-[#334B58] hover:border-[#334B58]'
                  }`}
                >
                  {showMarketSplit ? 'Showing Market vs. Programs' : 'Split Market vs. Programs'}
                </button>
              )}
              <button
                onClick={() => setFullHistory((f) => !f)}
                className="px-2.5 py-1 text-[11px] font-medium rounded border border-[#E2DBD2] text-[#334B58] hover:border-[#334B58]"
              >
                {fullHistory ? '1971–Present' : 'Full 1926–Present'}
              </button>
            </div>
          </div>
          <EChart option={trendOption} height={310} />
        </div>

        <div className="xl:col-span-5 space-y-5">
          {data.ytd_pulse && (
            <div className="bg-white rounded-xl border border-[#E2DBD2] p-5">
              <div className="flex items-center justify-between mb-3">
                <div>
                  <span className="inline-flex px-2 py-0.5 rounded text-[10px] font-display font-bold uppercase tracking-wider bg-[#ECA842]/20 text-[#8A5A0A]">
                    In-Year Pulse · Quarterly Receipts
                  </span>
                  <h3 className="font-display font-bold text-sm text-[#1A242B] mt-1">
                    {geoName} {data.ytd_pulse.period_label}
                  </h3>
                </div>
                <span className="text-[11px] text-[#64748B]">Table 32-10-0046-01</span>
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                {data.ytd_pulse.items.map((it: any) => (
                  <div key={it.label} className="rounded-lg bg-[#FAF8F5] border border-[#EDE6DE] p-3">
                    <div className="text-[11px] text-[#5B6B76] font-medium">{it.label}</div>
                    <div className="text-base font-display font-extrabold text-[#1A242B] tabular-nums mt-0.5">
                      {formatCurrency(it.current)}
                    </div>
                    <div className={`text-[11px] font-semibold tabular-nums mt-0.5 ${(it.diff || 0) >= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}`}>
                      {formatCurrency(it.diff, { signed: true })} ({formatPercent(it.pct, { signed: true })})
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="bg-white rounded-xl border border-[#E2DBD2] p-5">
            <div className="flex items-baseline justify-between mb-1">
              <h3 className="font-display font-bold text-sm text-[#1A242B]">Where Net Value Added Goes ({year})</h3>
              <span className="text-xs font-display font-bold text-[#334B58] tabular-nums">
                NVA: {formatCurrency(data.value_added?.net_value_added)}
              </span>
            </div>
            <p className="text-[11px] text-[#5B6B76] mb-2">
              Distribution of sector wealth across operators, corporations, labour, lenders, and landlords
            </p>
            <EChart option={vaOption} height={210} />
          </div>
        </div>
      </div>
    </div>
  );
};
