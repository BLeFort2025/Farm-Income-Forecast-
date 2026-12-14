import React, { useEffect, useMemo, useState } from 'react';
import { Download, Sprout } from 'lucide-react';
import { EChart } from '../components/EChart';
import { KpiCard } from '../components/KpiCard';
import { MetricExplainer } from '../components/MetricExplainer';
import { ExpenseDeepDivePanel } from '../components/ExpenseDeepDivePanel';
import { OmafaSubCommodityPanel } from '../components/OmafaSubCommodityPanel';
import { DollarBasis, SectorProfile } from '../types/api';
import { apiGet, exportCsvUrl } from '../utils/api';
import { formatCount, formatCurrency, formatPercent, OFA_COLORS } from '../utils/format';
import { INCOME_AND_CORE_MEASURES } from '../utils/metricDefinitions';

interface ExpensesViewProps {
  geo: string;
  geoName: string;
  year: number;
  basis: DollarBasis;
  sector: SectorProfile;
}

const AGG_PILLAR_COLORS: Record<string, string> = {
  'Crop Inputs': '#334B58',
  'Livestock & Feed': '#D7182A',
  'Energy & Machinery': '#587281',
  'Financing & Land': '#ECA842',
  Labour: '#DC4949',
  'Overhead & Insurance': '#94A3B8',
};

const SECTOR_PILLAR_COLORS: Record<string, string> = {
  'Crop Inputs': '#334B58',
  'Livestock & Feed': '#D7182A',
  'Machinery & Fuel': '#ECA842',
  'General & Overhead': '#587281',
};

export const ExpensesView: React.FC<ExpensesViewProps> = ({ geo, geoName, year, basis, sector }) => {
  const isSectorMode = sector.id !== 'all';

  const [data, setData] = useState<any>(null);
  const [sectorData, setSectorData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [metricView, setMetricView] = useState<'dollars' | 'pct_rev'>('dollars');
  const [selectedPillar, setSelectedPillar] = useState<string>('All');
  const [estimateType, setEstimateType] = useState<'Average per farm' | 'Total estimate'>('Average per farm');
  const [includeLegacy, setIncludeLegacy] = useState<boolean>(false);
  const [selectedExpenseLine, setSelectedExpenseLine] = useState<string>('Fertilizers & Lime');
  const [selectedAggExpense, setSelectedAggExpense] = useState<string>('Fertilizer & Lime');

  useEffect(() => {
    setSelectedPillar('All');
  }, [sector.id]);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    const req = !isSectorMode
      ? apiGet('/api/expenses', { geo, year, basis }, ctrl.signal).then((res: any) => {
          setData(res);
          if (res?.items?.length && !res.line_history?.[selectedAggExpense]) {
            setSelectedAggExpense(res.items[0].item);
          }
        })
      : apiGet(
          '/api/sector/expenses',
          {
            geo,
            sector_id: sector.id,
            year,
            estimate_type: estimateType,
            basis,
            include_legacy: includeLegacy,
          },
          ctrl.signal
        ).then((res: any) => {
          setSectorData(res);
          if (res?.items?.length) {
            const exists = res.items.some((i: any) => i.item === selectedExpenseLine && (i.current || 0) > 0);
            if (!exists) setSelectedExpenseLine(res.items[0].item);
          }
        });
    req
      .catch((err) => {
        if (err?.name !== 'AbortError') console.error(err);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [isSectorMode, geo, sector.id, year, basis, estimateType, includeLegacy]);

  // --- AGGREGATE CHARTS ---
  const aggItemsBarOption = useMemo(() => {
    if (isSectorMode || !data?.items) return {};
    const filtered = data.items.filter((i: any) => selectedPillar === 'All' || i.pillar === selectedPillar);
    const top = filtered.slice(0, 14).reverse();
    return {
      grid: { left: 12, right: 72, top: 10, bottom: 20, containLabel: true },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (p: any) => {
          const d = p[0].data;
          return `<div style="font-family:Roboto,sans-serif;font-size:12px;">
            <div style="font-size:10px;color:#64748B;">${d.pillar}</div>
            <strong>${p[0].name}</strong><br/>
            ${year}: <strong>${formatCurrency(d.dollars)}</strong> (${formatPercent(d.pct_fcr)} of FCR)<br/>
            YoY: <span style="color:${(d.diff || 0) <= 0 ? '#334B58' : '#D7182A'};font-weight:700">${formatCurrency(d.diff, { signed: true })} (${formatPercent(d.pct_change, { signed: true })})</span>
            <div style="font-size:10px;color:#64748B;margin-top:3px">Click bar to analyze in $, %, & Indexed terms above</div>
          </div>`;
        },
      },
      xAxis: {
        type: 'value',
        splitNumber: 4,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => (metricView === 'dollars' ? formatCurrency(v) : `${v}%`) },
      },
      yAxis: { type: 'category', data: top.map((i: any) => i.item), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: '#1A242B', fontSize: 11.5 } },
      series: [{
        type: 'bar',
        barMaxWidth: 22,
        data: top.map((i: any) => ({
          value: metricView === 'dollars' ? i.current : i.pct_of_fcr,
          dollars: i.current,
          pct_fcr: i.pct_of_fcr,
          diff: i.diff,
          pct_change: i.pct_change,
          pillar: i.pillar,
          itemName: i.item,
          itemStyle: {
            color: i.item === selectedAggExpense ? OFA_COLORS.crimson : AGG_PILLAR_COLORS[i.pillar] || OFA_COLORS.bluewood,
            borderRadius: [0, 3, 3, 0],
          },
        })),
        label: { show: true, position: 'right', fontSize: 11, fontWeight: 600, color: '#1A242B', formatter: (p: any) => (metricView === 'dollars' ? formatCurrency(p.value) : formatPercent(p.value)) },
      }],
    };
  }, [isSectorMode, data, metricView, selectedPillar, selectedAggExpense, year]);

  const aggPillarHistoryOption = useMemo(() => {
    if (isSectorMode || !data?.pillar_history) return {};
    const years = Array.from(new Set(data.pillar_history.map((r: any) => r.year))).sort() as number[];
    const pillars = Object.keys(AGG_PILLAR_COLORS);
    const map = new Map<string, number>();
    for (const r of data.pillar_history) map.set(`${r.year}|${r.pillar}`, r.val);
    return {
      grid: { left: 12, right: 16, top: 36, bottom: 24, containLabel: true },
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      legend: { top: 0, textStyle: { fontSize: 10.5, color: '#334B58' } },
      xAxis: { type: 'category', data: years.map(String), axisLabel: { color: '#5B6B76', fontSize: 11 } },
      yAxis: { type: 'value', splitNumber: 4, splitLine: { lineStyle: { color: OFA_COLORS.gridline } }, axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => formatCurrency(v) } },
      series: pillars.map((p) => ({ name: p, type: 'bar', stack: 'pillars', itemStyle: { color: AGG_PILLAR_COLORS[p] }, data: years.map((y) => map.get(`${y}|${p}`) || 0) })),
    };
  }, [isSectorMode, data]);

  // --- SECTOR MODE CHARTS ---
  const sectorItemsBarOption = useMemo(() => {
    if (!isSectorMode || !sectorData?.items) return {};
    const filtered = sectorData.items
      .filter((i: any) => (selectedPillar === 'All' || i.pillar === selectedPillar) && (i.current || 0) > 0)
      .slice(0, 15)
      .reverse();
    return {
      grid: { left: 12, right: 72, top: 10, bottom: 20, containLabel: true },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (p: any) => {
          const d = p[0].data;
          return `<div style="font-family:Roboto,sans-serif;font-size:12px;">
            <div style="font-size:10px;color:#64748B;">${d.pillar}</div>
            <strong>${p[0].name}</strong><br/>
            ${sectorData.year}: <strong>${formatCurrency(d.dollars)}</strong> (${formatPercent(d.pct_rev)} of revenues)<br/>
            YoY: <span style="color:${(d.diff || 0) <= 0 ? '#334B58' : '#D7182A'};font-weight:700">${formatCurrency(d.diff, { signed: true })} (${formatPercent(d.pct_change, { signed: true })})</span>
            <div style="font-size:10px;color:#64748B;margin-top:3px">Click bar to analyze in $, %, & Indexed terms above</div>
          </div>`;
        },
      },
      xAxis: {
        type: 'value',
        splitNumber: 4,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => (metricView === 'dollars' ? formatCurrency(v) : `${v}%`) },
      },
      yAxis: { type: 'category', data: filtered.map((i: any) => i.item), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: '#1A242B', fontSize: 11.5 } },
      series: [{
        type: 'bar',
        barMaxWidth: 22,
        data: filtered.map((i: any) => ({
          value: metricView === 'dollars' ? i.current : i.pct_of_rev,
          dollars: i.current,
          pct_rev: i.pct_of_rev,
          diff: i.diff,
          pct_change: i.pct_change,
          pillar: i.pillar,
          itemName: i.item,
          itemStyle: {
            color: i.item === selectedExpenseLine ? OFA_COLORS.crimson : SECTOR_PILLAR_COLORS[i.pillar] || OFA_COLORS.bluewood,
            borderRadius: [0, 3, 3, 0],
          },
        })),
        label: { show: true, position: 'right', fontSize: 11, fontWeight: 600, color: '#1A242B', formatter: (p: any) => (metricView === 'dollars' ? formatCurrency(p.value) : formatPercent(p.value)) },
      }],
    };
  }, [isSectorMode, sectorData, metricView, selectedPillar, selectedExpenseLine]);

  const sectorPillarHistoryOption = useMemo(() => {
    if (!isSectorMode || !sectorData?.pillar_history) return {};
    const rows = sectorData.pillar_history.filter(
      (r: any) =>
        (r['Crop Inputs'] || 0) +
          (r['Livestock & Feed'] || 0) +
          (r['Machinery & Fuel'] || 0) +
          (r['General & Overhead'] || 0) >
        0
    );
    const years = rows.map((r: any) => String(r.year));
    const pillars = Object.keys(SECTOR_PILLAR_COLORS);
    return {
      grid: { left: 12, right: 16, top: 34, bottom: 24, containLabel: true },
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      legend: { top: 0, textStyle: { fontSize: 10.5, color: '#334B58' } },
      xAxis: { type: 'category', data: years, axisLabel: { color: '#5B6B76', fontSize: 10.5 } },
      yAxis: { type: 'value', splitNumber: 4, splitLine: { lineStyle: { color: OFA_COLORS.gridline } }, axisLabel: { color: '#5B6B76', fontSize: 10.5, formatter: (v: number) => formatCurrency(v) } },
      series: pillars.map((p) => ({
        name: p,
        type: 'bar',
        stack: 'sp',
        itemStyle: { color: SECTOR_PILLAR_COLORS[p] },
        data: rows.map((r: any) => r[p] || 0),
      })),
    };
  }, [isSectorMode, sectorData]);

  if (loading || (!isSectorMode && !data) || (isSectorMode && !sectorData)) {
    return <div className="py-20 text-center text-sm text-[#5B6B76]">Loading detailed operating expense profile...</div>;
  }

  // ==================== SECTOR / COMMODITY EXPENSE PROFILE MODE ====================
  if (isSectorMode && sectorData) {
    const s = sectorData.summary;
    const corn = sectorData.omafa_corn_budget;
    const cornAssumptions = corn?.rows.filter((r: any) => r.section === 'Assumptions') || [];
    const cornVar = corn?.rows.filter((r: any) => r.section === 'Variable Costs') || [];
    const cornFixed = corn?.rows.filter((r: any) => r.section === 'Fixed Costs') || [];
    const cornSummary = corn?.rows.filter((r: any) => r.section === 'Summary') || [];

    return (
      <div className="space-y-6">
        <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
              Sector Expense Profile (In-Year &amp; Over Time) · StatCan 32-10-0136-01{includeLegacy ? ' + 32-10-0078-01' : ''}
            </div>
            <h2 className="mt-0.5 text-xl font-display font-extrabold text-[#1A242B]">
              {geoName} {sector.farm_type} Operating Expenses Consumed {formatPercent(s.expense_ratio_pct)} of Revenues ({sectorData.year})
            </h2>
            <p className="text-xs text-[#5B6B76] mt-1">
              {formatCount(sectorData.farm_count)} operations ({estimateType}). Select any individual expense below to inspect it in Dollar ($), % of Revenue, % of OpEx, and Indexed (=100) terms with matched FIPI price overlays.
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
                  className={`px-2.5 py-1.5 font-medium ${estimateType === et ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'}`}
                >
                  {et === 'Average per farm' ? 'Per Farm Avg' : 'Sector Total'}
                </button>
              ))}
            </div>
            <div className="inline-flex rounded-lg border border-[#E2DBD2] overflow-hidden">
              <button onClick={() => setMetricView('dollars')} className={`px-2.5 py-1.5 font-medium ${metricView === 'dollars' ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'}`}>
                $ Cost
              </button>
              <button onClick={() => setMetricView('pct_rev')} className={`px-2.5 py-1.5 font-medium ${metricView === 'pct_rev' ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'}`}>
                % of Rev
              </button>
            </div>
            {estimateType === 'Average per farm' && (
              <button
                onClick={() => setIncludeLegacy((v) => !v)}
                className={`px-2.5 py-1.5 font-medium rounded-lg border transition-colors ${
                  includeLegacy ? 'bg-[#D7182A] text-white border-[#D7182A]' : 'border-[#E2DBD2] text-[#334B58] bg-[#FAF8F5] hover:border-[#334B58]'
                }`}
              >
                {includeLegacy ? 'Extended History (2001–2025)' : 'Extend Back to 1993/2001'}
              </button>
            )}
          </div>
        </div>

        {/* Sector Expense KPIs */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
          <KpiCard
            label={`Total Operating Expenses (${estimateType === 'Average per farm' ? 'Per Farm' : 'Total'})`}
            value={s.total_expenses}
            yoyDiff={s.total_expenses != null && s.total_expenses_prior != null ? s.total_expenses - s.total_expenses_prior : null}
            yoyPct={s.total_expenses != null && s.total_expenses_prior ? ((s.total_expenses - s.total_expenses_prior) / Math.abs(s.total_expenses_prior)) * 100 : null}
            invertColors
            accent="crimson"
          />
          <KpiCard label="Operating Expense Ratio" value={s.expense_ratio_pct} unit="percent" subtitle="Cents spent per $1 of revenue" accent="bluewood" />
          <KpiCard label="Capital Cost Allowance (CCA)" value={s.cca} subtitle="Tax depreciation allowance" accent="tulip" />
          <KpiCard label="Net Operating Income (NOI)" value={s.noi} subtitle={`On ${formatCurrency(s.revenues)} revenues`} accent="neutral" />
        </div>

        {/* FEATURED: Individual Expense Deep-Dive Analyzer ($, %, Indexed=100 + Compare + Revenue & FIPI Overlays) */}
        <ExpenseDeepDivePanel
          titleContext={`${geoName} · ${sector.farm_type} (${estimateType})`}
          selectedExpense={selectedExpenseLine}
          onSelectExpense={setSelectedExpenseLine}
          lineHistory={sectorData.line_history || {}}
          revenueHistory={sectorData.revenue_history || []}
          fipiAnnual={sectorData.fipi_annual || {}}
          fipiMap={sectorData.fipi_map || {}}
          focusYear={sectorData.year}
          revenueLabel="Operating Revenues"
          showLegacyBreak={includeLegacy}
        />

        {/* 4 ATDP Cost Pillars Filter Strip */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          {sectorData.pillars.map((p: any) => (
            <button
              key={p.pillar}
              onClick={() => setSelectedPillar((cur) => (cur === p.pillar ? 'All' : p.pillar))}
              className={`text-left rounded-lg border p-3.5 transition-all ${
                selectedPillar === p.pillar ? 'bg-[#334B58] text-white border-[#334B58]' : 'bg-white border-[#E2DBD2] hover:border-[#334B58]'
              }`}
            >
              <div className="flex items-center gap-1.5 text-xs font-display font-bold">
                <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: SECTOR_PILLAR_COLORS[p.pillar] || '#334B58' }} />
                {p.pillar}
              </div>
              <div className="text-lg font-display font-extrabold tabular-nums mt-1">{formatCurrency(p.current)}</div>
              <div className={`text-[11px] tabular-nums mt-0.5 ${selectedPillar === p.pillar ? 'text-white/80' : 'text-[#5B6B76]'}`}>
                {formatPercent(p.share_of_opex)} of OpEx · {formatPercent(p.pct_of_rev)} of Rev · {formatPercent(p.pct_change, { signed: true })} YoY
              </div>
            </button>
          ))}
        </div>

        {/* Ranked Breakdown + Total Pillar Composition Over Time */}
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          <div className="xl:col-span-6 bg-white rounded-xl border border-[#E2DBD2] p-5">
            <div className="flex items-center justify-between mb-1">
              <h3 className="font-display font-bold text-base text-[#1A242B]">
                Ranked Expense Breakdown ({sectorData.year})
              </h3>
              {selectedPillar !== 'All' && (
                <button onClick={() => setSelectedPillar('All')} className="text-xs text-[#D7182A] font-medium hover:underline">
                  Show All Pillars
                </button>
              )}
            </div>
            <p className="text-xs text-[#5B6B76] mb-1">
              Click any bar to load that line into the Time-Series Analyzer above
            </p>
            <EChart
              option={sectorItemsBarOption}
              height={390}
              onChartClick={(p) => {
                if (p?.data?.itemName) setSelectedExpenseLine(p.data.itemName);
              }}
            />
          </div>

          <div className="xl:col-span-6 bg-white rounded-xl border border-[#E2DBD2] p-5">
            <h3 className="font-display font-bold text-base text-[#1A242B]">
              Total Expense Pillars Over Time ({geoName} {sector.farm_type})
            </h3>
            <p className="text-xs text-[#5B6B76] mt-0.5 mb-2">
              Cumulative shift across Crop Inputs, Livestock &amp; Feed, Machinery &amp; Fuel, and General Overhead
            </p>
            <EChart option={sectorPillarHistoryOption} height={375} />
          </div>
        </div>

        {/* Official OMAFA Per-Acre Grain Corn Cost of Production Card */}
        {corn && (
          <div className="bg-white rounded-xl border-2 border-[#ECA842] p-5 space-y-4">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-[#EDE6DE] pb-3">
              <div>
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-display font-bold uppercase tracking-wider bg-[#ECA842]/25 text-[#7A4B00]">
                  <Sprout className="w-3 h-3" /> Crop-Specific Cost of Production · {corn.revision}
                </span>
                <h3 className="font-display font-extrabold text-lg text-[#1A242B] mt-1">
                  OMAFA Official Ontario Grain Corn Per-Acre Expense Budget
                </h3>
                <p className="text-xs text-[#5B6B76]">
                  Complements StatCan's multi-year rotated Oilseed &amp; Grain tax accounts with exact corn-only per-acre input costs (Source: {corn.source})
                </p>
              </div>
              <div className="flex flex-wrap gap-2.5 text-xs tabular-nums">
                {cornAssumptions.map((a: any) => (
                  <div key={a.item} className="rounded-lg bg-[#FAF8F5] border border-[#E2DBD2] px-3 py-2">
                    <div className="text-[10px] text-[#5B6B76]">{a.item}</div>
                    <div className="font-display font-extrabold text-sm text-[#334B58]">
                      {a.item.includes('$') ? `$${a.cost_per_acre.toFixed(2)}` : `${a.cost_per_acre}`}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 text-xs">
              <div className="lg:col-span-7">
                <h4 className="font-display font-bold text-xs uppercase text-[#334B58] mb-2">
                  Variable Costs per Acre (Total: ${cornSummary.find((r: any) => r.item === 'Total Variable Costs')?.cost_per_acre.toFixed(2)}/ac)
                </h4>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-1.5 border border-[#EDE6DE] rounded-lg p-3 bg-[#FAF8F5]">
                  {cornVar.map((v: any) => (
                    <div key={v.item} className="flex items-center justify-between gap-2 py-0.5 border-b border-[#EDE6DE]/60 last:border-0">
                      <span className="text-[#1A242B] truncate" title={v.detail}>{v.item}</span>
                      <span className="font-bold tabular-nums text-[#334B58] shrink-0">${v.cost_per_acre.toFixed(2)}/ac</span>
                    </div>
                  ))}
                </div>
              </div>
              <div className="lg:col-span-5 space-y-3">
                <div>
                  <h4 className="font-display font-bold text-xs uppercase text-[#334B58] mb-2">
                    Fixed Costs per Acre (Excl. Cash Land Rent)
                  </h4>
                  <div className="border border-[#EDE6DE] rounded-lg p-3 bg-[#FAF8F5] space-y-1.5">
                    {cornFixed.map((f: any) => (
                      <div key={f.item} className="flex items-center justify-between gap-2">
                        <span className="text-[#1A242B]">{f.item}</span>
                        <span className="font-bold tabular-nums text-[#334B58]">${f.cost_per_acre.toFixed(2)}/ac</span>
                      </div>
                    ))}
                  </div>
                </div>
                <div className="rounded-lg bg-[#334B58] text-white p-3.5 space-y-1.5 tabular-nums">
                  {cornSummary.map((sm: any) => (
                    <div key={sm.item} className="flex items-center justify-between text-xs">
                      <span className={sm.item.includes('Net Revenue') ? 'font-display font-bold text-[#ECA842]' : 'text-white/85'}>{sm.item}</span>
                      <span className="font-display font-extrabold">${sm.cost_per_acre.toFixed(2)}/ac</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* OMAFA 15 Sub-Commodity Benchmarks (Ontario only) */}
        <OmafaSubCommodityPanel data={sectorData.omafa_brm} />

        {/* Complete 20-Line Clickable Ledger */}
        <div className="bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B] mb-3">
            Complete {geoName} {sector.farm_type} Operating Expense Ledger ({sectorData.year} · {estimateType})
          </h3>
          <div className="overflow-x-auto border border-[#E2DBD2] rounded-lg">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#EDE6DE] text-[#334B58] font-display text-[11px]">
                <tr>
                  <th className="py-2.5 px-3">Expense Line Item (Click to Analyze Over Time)</th>
                  <th className="py-2.5 px-2">Pillar</th>
                  <th className="py-2.5 px-3 text-right">{sectorData.year - 1}</th>
                  <th className="py-2.5 px-3 text-right">{sectorData.year}</th>
                  <th className="py-2.5 px-3 text-right">YoY $</th>
                  <th className="py-2.5 px-3 text-right">YoY %</th>
                  <th className="py-2.5 px-3 text-right">% of OpEx</th>
                  <th className="py-2.5 px-3 text-right">% of Rev</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EDE6DE] tabular-nums">
                {sectorData.items.map((it: any) => (
                  <tr
                    key={it.raw_item}
                    onClick={() => setSelectedExpenseLine(it.item)}
                    className={`cursor-pointer hover:bg-[#FAF8F5] ${selectedExpenseLine === it.item ? 'bg-[#D7182A]/8 font-semibold' : ''}`}
                  >
                    <td className="py-2 px-3 font-medium text-[#1A242B]">{it.item}</td>
                    <td className="py-2 px-2 text-[#5B6B76]">{it.pillar}</td>
                    <td className="py-2 px-3 text-right text-[#5B6B76]">{formatCurrency(it.prior)}</td>
                    <td className="py-2 px-3 text-right font-semibold text-[#1A242B]">{formatCurrency(it.current)}</td>
                    <td className={`py-2 px-3 text-right font-semibold ${(it.diff || 0) <= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}`}>{formatCurrency(it.diff, { signed: true })}</td>
                    <td className="py-2 px-3 text-right text-[#5B6B76]">{formatPercent(it.pct_change, { signed: true })}</td>
                    <td className="py-2 px-3 text-right text-[#5B6B76]">{formatPercent(it.share_of_opex)}</td>
                    <td className="py-2 px-3 text-right font-medium text-[#334B58]">{formatPercent(it.pct_of_rev)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    );
  }

  // ==================== ALL AGRICULTURE AGGREGATE EXPENSE MODE (1971-2025) ====================
  const s = data.summary || {};
  const grossOpex = s['Total gross operating expenses'];
  const rebates = s['Total rebates'];
  const netOpex = s['Total operating expenses after rebates'];
  const dep = s['Total depreciation'];
  const centsPerDollar = data.fcr_current ? ((netOpex?.current || 0) / data.fcr_current) * 100 : null;

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
            Operating Costs, Rebates &amp; Depreciation · Tables 32-10-0049-01 &amp; 18-10-0258-01 (1971–2025)
          </div>
          <h2 className="mt-0.5 text-xl font-display font-extrabold text-[#1A242B]">
            {geoName} Operating Expenses Consumed {formatPercent(centsPerDollar)} of Farm Cash Receipts in {year}
          </h2>
          <p className="text-xs text-[#5B6B76] mt-1">
            Analyze any of 30 individual expense lines over 55 years in Dollar ($), % of Cash Receipts, % of OpEx, or Indexed (=100) terms—or select a specific <strong>Commodity</strong> in the top bar for sector-specific cost profiles.
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <div className="inline-flex rounded-lg border border-[#E2DBD2] overflow-hidden text-xs">
            <button onClick={() => setMetricView('dollars')} className={`px-3 py-1.5 font-medium ${metricView === 'dollars' ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'}`}>
              Dollar Cost ($)
            </button>
            <button onClick={() => setMetricView('pct_rev')} className={`px-3 py-1.5 font-medium ${metricView === 'pct_rev' ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'}`}>
              % of Cash Receipts
            </button>
          </div>
          <a href={exportCsvUrl('expenses', geo, year, basis)} className="px-3 py-1.5 rounded-lg text-xs font-medium border border-[#E2DBD2] text-[#334B58] hover:border-[#334B58] bg-white inline-flex items-center gap-1">
            <Download className="w-3.5 h-3.5" /> CSV
          </a>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
        <KpiCard label="Operating Expenses (After Rebates)" value={netOpex?.current} yoyDiff={netOpex?.current != null && netOpex?.prior != null ? netOpex.current - netOpex.prior : null} yoyPct={netOpex?.current != null && netOpex?.prior ? ((netOpex.current - netOpex.prior) / Math.abs(netOpex.prior)) * 100 : null} invertColors accent="crimson" />
        <KpiCard label="Gross Expenses (Before Rebates)" value={grossOpex?.current} subtitle={`Rebate offset: ${formatCurrency(rebates?.current)}`} accent="bluewood" />
        <KpiCard label="Depreciation (Buildings & Machinery)" value={dep?.current} yoyDiff={dep?.current != null && dep?.prior != null ? dep.current - dep.prior : null} subtitle={`Machinery: ${formatCurrency(s['Depreciation on machinery']?.current)}`} invertColors accent="tulip" />
        <KpiCard label="Expense Burden (% of Cash Receipts)" value={centsPerDollar} unit="percent" subtitle="Cents spent per $1 of FCR" accent="neutral" />
      </div>

      <MetricExplainer definition={INCOME_AND_CORE_MEASURES.opex} compact />

      {/* FEATURED: 55-Year Individual Expense Time-Series Analyzer for All Agriculture! */}
      <ExpenseDeepDivePanel
        titleContext={`${geoName} · All Agriculture (1971–2025)`}
        selectedExpense={selectedAggExpense}
        onSelectExpense={setSelectedAggExpense}
        lineHistory={data.line_history || {}}
        revenueHistory={data.revenue_history || []}
        fipiAnnual={data.fipi_annual || {}}
        fipiMap={data.fipi_map || {}}
        focusYear={year}
        revenueLabel="Farm Cash Receipts"
      />

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
        {data.pillars.map((p: any) => (
          <button
            key={p.pillar}
            onClick={() => setSelectedPillar((cur) => (cur === p.pillar ? 'All' : p.pillar))}
            className={`text-left rounded-lg border p-3 transition-all ${selectedPillar === p.pillar ? 'bg-[#334B58] text-white border-[#334B58]' : 'bg-white border-[#E2DBD2] hover:border-[#334B58]'}`}
          >
            <div className="flex items-center gap-1.5 text-[11px] font-display font-bold">
              <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: AGG_PILLAR_COLORS[p.pillar] || '#334B58' }} />
              <span className="truncate">{p.pillar}</span>
            </div>
            <div className="text-base font-display font-extrabold tabular-nums mt-1">{formatCurrency(p.current)}</div>
            <div className={`text-[10.5px] tabular-nums mt-0.5 ${selectedPillar === p.pillar ? 'text-white/80' : 'text-[#5B6B76]'}`}>
              {formatPercent(p.share_of_opex)} of OpEx · {formatPercent(p.pct_change, { signed: true })} YoY
            </div>
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-6 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <div className="flex items-center justify-between mb-1">
            <h3 className="font-display font-bold text-base text-[#1A242B]">
              Largest Expense Line Items {selectedPillar !== 'All' ? `(${selectedPillar})` : ''}
            </h3>
            {selectedPillar !== 'All' && (
              <button onClick={() => setSelectedPillar('All')} className="text-xs text-[#D7182A] font-medium hover:underline">Show All Pillars</button>
            )}
          </div>
          <p className="text-xs text-[#5B6B76] mb-1">Click any bar to load it into the 55-year Time-Series Analyzer above</p>
          <EChart
            option={aggItemsBarOption}
            height={410}
            onChartClick={(p) => {
              if (p?.data?.itemName) setSelectedAggExpense(p.data.itemName);
            }}
          />
        </div>

        <div className="xl:col-span-6 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B]">15-Year Operating Cost Composition ({geoName})</h3>
          <EChart option={aggPillarHistoryOption} height={415} />
        </div>
      </div>

      {/* OMAFA 15 Sub-Commodity Benchmarks (Ontario only) */}
      <OmafaSubCommodityPanel data={data.omafa_brm} />

      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5">
        <h3 className="font-display font-bold text-base text-[#1A242B] mb-3">Complete Reconciled Expense Ledger ({geoName}, {year})</h3>
        <div className="overflow-x-auto border border-[#E2DBD2] rounded-lg">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#EDE6DE] text-[#334B58] font-display text-[11px]">
              <tr>
                <th className="py-2.5 px-3">Expense Line Item (Click to Analyze Over Time)</th>
                <th className="py-2.5 px-2">Cost Pillar</th>
                <th className="py-2.5 px-3 text-right">{year - 1}</th>
                <th className="py-2.5 px-3 text-right">{year}</th>
                <th className="py-2.5 px-3 text-right">YoY $</th>
                <th className="py-2.5 px-3 text-right">YoY %</th>
                <th className="py-2.5 px-3 text-right">% of OpEx</th>
                <th className="py-2.5 px-3 text-right">% of FCR</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EDE6DE] tabular-nums">
              {data.items.map((it: any) => (
                <tr
                  key={it.raw_item}
                  onClick={() => setSelectedAggExpense(it.item)}
                  className={`cursor-pointer hover:bg-[#FAF8F5] ${selectedAggExpense === it.item ? 'bg-[#D7182A]/8 font-semibold' : ''}`}
                >
                  <td className="py-2 px-3 font-medium text-[#1A242B]">{it.item}</td>
                  <td className="py-2 px-2 text-[#5B6B76]">{it.pillar}</td>
                  <td className="py-2 px-3 text-right text-[#5B6B76]">{formatCurrency(it.prior)}</td>
                  <td className="py-2 px-3 text-right font-semibold text-[#1A242B]">{formatCurrency(it.current)}</td>
                  <td className={`py-2 px-3 text-right font-semibold ${(it.diff || 0) <= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}`}>{formatCurrency(it.diff, { signed: true })}</td>
                  <td className="py-2 px-3 text-right text-[#5B6B76]">{formatPercent(it.pct_change, { signed: true })}</td>
                  <td className="py-2 px-3 text-right text-[#5B6B76]">{formatPercent(it.share_of_opex)}</td>
                  <td className="py-2 px-3 text-right font-medium text-[#334B58]">{formatPercent(it.pct_of_fcr)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
