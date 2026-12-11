import React, { useEffect, useMemo, useState } from 'react';
import { SlidersHorizontal, Table as TableIcon } from 'lucide-react';
import { EChart } from './EChart';
import { MetricExplainer } from './MetricExplainer';
import { formatCurrency, formatPercent, OFA_COLORS } from '../utils/format';
import { getExpenseDefinition } from '../utils/metricDefinitions';

export interface ExpenseYearPoint {
  year: number;
  value: number | null;
  pct_of_rev: number | null;
  pct_of_opex: number | null;
}

interface ExpenseDeepDivePanelProps {
  titleContext: string;
  selectedExpense: string;
  onSelectExpense: (name: string) => void;
  lineHistory: Record<string, ExpenseYearPoint[]>;
  revenueHistory: Array<{ year: number; revenues: number | null; total_opex: number | null }>;
  fipiAnnual: Record<string, Array<{ year: number; index_value: number }>>;
  fipiMap: Record<string, string>;
  focusYear: number;
  revenueLabel?: string;
  showLegacyBreak?: boolean;
}

type ViewMode = 'dollars' | 'pct_rev' | 'pct_opex' | 'indexed';

export const ExpenseDeepDivePanel: React.FC<ExpenseDeepDivePanelProps> = ({
  titleContext,
  selectedExpense,
  onSelectExpense,
  lineHistory,
  revenueHistory,
  fipiAnnual,
  fipiMap,
  focusYear,
  revenueLabel = 'Operating Revenues',
  showLegacyBreak = false,
}) => {
  const expenseNames = useMemo(
    () =>
      Object.keys(lineHistory).filter((k) =>
        (lineHistory[k] || []).some((p) => p.value !== null && p.value > 0)
      ),
    [lineHistory]
  );

  const [viewMode, setViewMode] = useState<ViewMode>('indexed');
  const [baseYear, setBaseYear] = useState<number>(2015);
  const [compareExpense, setCompareExpense] = useState<string>('');
  const [showRevOverlay, setShowRevOverlay] = useState<boolean>(true);
  const [showFipiOverlay, setShowFipiOverlay] = useState<boolean>(true);
  const [showTable, setShowTable] = useState<boolean>(false);

  const validPoints = useMemo(() => {
    const pts = (lineHistory[selectedExpense] || []).filter((p) => p.value !== null);
    return pts.sort((a, b) => a.year - b.year);
  }, [lineHistory, selectedExpense]);

  const availableYears = useMemo(() => validPoints.map((p) => p.year), [validPoints]);

  // Keep baseYear valid whenever switching sector / legacy toggle / expense
  useEffect(() => {
    if (!availableYears.length) return;
    if (!availableYears.includes(baseYear)) {
      if (availableYears.includes(2015)) setBaseYear(2015);
      else if (availableYears.includes(2019)) setBaseYear(2019);
      else setBaseYear(availableYears[0]);
    }
  }, [availableYears, baseYear]);

  // Clear compareExpense if identical to primary
  useEffect(() => {
    if (compareExpense === selectedExpense) setCompareExpense('');
  }, [selectedExpense, compareExpense]);

  const fipiGroupName = fipiMap[selectedExpense] || 'Farm input total';

  const computed = useMemo(() => {
    const revByYr = new Map(revenueHistory.map((r) => [r.year, r.revenues]));
    const cmpByYr = new Map(
      ((compareExpense && lineHistory[compareExpense]) || []).map((p) => [p.year, p.value])
    );
    const fipiByYr = new Map(
      (fipiAnnual[fipiGroupName] || []).map((f) => [f.year, f.index_value])
    );

    const basePt = validPoints.find((p) => p.year === baseYear) || validPoints[0];
    const baseVal = basePt?.value || null;
    const baseRev = basePt ? revByYr.get(basePt.year) ?? null : null;
    const baseCmp = basePt ? cmpByYr.get(basePt.year) ?? null : null;
    const baseFipi = basePt ? fipiByYr.get(basePt.year) ?? null : null;

    const rows = validPoints.map((p, idx) => {
      const prev = idx > 0 ? validPoints[idx - 1] : null;
      const yoyPct =
        prev && prev.value && Math.abs(prev.value) > 1 && p.value !== null
          ? ((p.value - prev.value) / Math.abs(prev.value)) * 100
          : null;
      const idxVal = baseVal && baseVal > 0 && p.value !== null ? (p.value / baseVal) * 100 : null;
      const rv = revByYr.get(p.year) ?? null;
      const revIdx = baseRev && baseRev > 0 && rv !== null ? (rv / baseRev) * 100 : null;
      const cv = cmpByYr.get(p.year) ?? null;
      const cmpIdx = baseCmp && baseCmp > 0 && cv !== null ? (cv / baseCmp) * 100 : null;
      const fv = fipiByYr.get(p.year) ?? null;
      const fipiIdx = baseFipi && baseFipi > 0 && fv !== null ? (fv / baseFipi) * 100 : null;

      return {
        ...p,
        yoy_pct: yoyPct,
        index_val: idxVal,
        rev_index: revIdx,
        cmp_index: cmpIdx,
        cmp_val: cv,
        fipi_index: fipiIdx,
      };
    });

    const latest = rows.find((r) => r.year === focusYear) || rows[rows.length - 1];
    const peak = rows.reduce(
      (best, r) => ((r.value ?? -Infinity) > (best?.value ?? -Infinity) ? r : best),
      rows[0]
    );
    const spanYears = latest && basePt ? latest.year - basePt.year : 0;
    const cagr =
      spanYears > 0 && latest?.value && baseVal && baseVal > 0 && latest.value > 0
        ? (Math.pow(latest.value / baseVal, 1 / spanYears) - 1) * 100
        : null;
    const ppRevChange =
      latest?.pct_of_rev != null && basePt?.pct_of_rev != null
        ? latest.pct_of_rev - basePt.pct_of_rev
        : null;

    return { rows, latest, peak, cagr, ppRevChange, baseYearActual: basePt?.year ?? baseYear };
  }, [validPoints, revenueHistory, compareExpense, lineHistory, fipiAnnual, fipiGroupName, baseYear, focusYear]);

  const chartOption = useMemo(() => {
    const rows = computed.rows;
    if (!rows.length) return {};
    const years = rows.map((r) => String(r.year));
    const hasBreak = showLegacyBreak && years.includes('2015') && rows.some((r) => r.year < 2015);

    const markLineData: any[] = [];
    if (viewMode === 'indexed') {
      markLineData.push({
        yAxis: 100,
        lineStyle: { color: '#94A3B8', type: 'dotted', width: 1.5 },
        label: { formatter: `${computed.baseYearActual} = 100`, position: 'insideEndTop', fontSize: 10, color: '#5B6B76' },
      });
    }
    if (hasBreak) {
      markLineData.push({
        xAxis: '2015',
        lineStyle: { color: '#ECA842', type: 'dashed', width: 1.5 },
        label: { formatter: '2015 refresh', position: 'end', distance: 6, fontSize: 10, color: '#8A5A0A' },
      });
    }

    const formatY = (v: number) => {
      if (viewMode === 'dollars') return formatCurrency(v);
      if (viewMode === 'pct_rev' || viewMode === 'pct_opex') return formatPercent(v, { decimals: 1 });
      return `${Math.round(v)}`;
    };

    const formatTipVal = (v: number | null | undefined) => {
      if (v === null || v === undefined) return '—';
      if (viewMode === 'dollars') return formatCurrency(v);
      if (viewMode === 'pct_rev' || viewMode === 'pct_opex') return formatPercent(v);
      const diff = v - 100;
      return `${v.toFixed(1).replace(/\.0$/, '')} (${diff >= 0 ? '+' : ''}${diff.toFixed(1).replace(/\.0$/, '')}%)`;
    };

    const series: any[] = [];

    if (viewMode === 'dollars') {
      series.push({
        name: selectedExpense,
        type: 'bar',
        barMaxWidth: 24,
        itemStyle: { color: OFA_COLORS.crimson, borderRadius: [3, 3, 0, 0] },
        markLine: markLineData.length ? { silent: true, symbol: 'none', data: markLineData } : undefined,
        data: rows.map((r) => r.value),
      });
      if (compareExpense) {
        series.push({
          name: compareExpense,
          type: 'line',
          smooth: 0.15,
          lineStyle: { width: 2.5, color: OFA_COLORS.bluewood },
          itemStyle: { color: OFA_COLORS.bluewood },
          data: rows.map((r) => r.cmp_val),
        });
      }
    } else if (viewMode === 'pct_rev' || viewMode === 'pct_opex') {
      const field = viewMode === 'pct_rev' ? 'pct_of_rev' : 'pct_of_opex';
      const lbl = viewMode === 'pct_rev' ? `% of ${revenueLabel}` : '% of Total Operating Expenses';
      series.push({
        name: `${selectedExpense} (${lbl})`,
        type: 'line',
        smooth: 0.15,
        symbolSize: 5,
        lineStyle: { width: 3, color: OFA_COLORS.crimson },
        itemStyle: { color: OFA_COLORS.crimson },
        areaStyle: { color: 'rgba(215, 24, 42, 0.10)' },
        markLine: markLineData.length ? { silent: true, symbol: 'none', data: markLineData } : undefined,
        data: rows.map((r) => (r[field] != null ? Number(r[field]!.toFixed(2)) : null)),
      });
    } else {
      // Indexed (Base Year = 100)
      series.push({
        name: `${selectedExpense} (${computed.baseYearActual}=100)`,
        type: 'line',
        smooth: 0.15,
        symbolSize: 5,
        lineStyle: { width: 3.2, color: OFA_COLORS.crimson },
        itemStyle: { color: OFA_COLORS.crimson },
        markLine: markLineData.length ? { silent: true, symbol: 'none', data: markLineData } : undefined,
        data: rows.map((r) => (r.index_val != null ? Number(r.index_val.toFixed(1)) : null)),
      });
      if (compareExpense) {
        series.push({
          name: `${compareExpense} (${computed.baseYearActual}=100)`,
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 2.4, color: '#22343E' },
          itemStyle: { color: '#22343E' },
          data: rows.map((r) => (r.cmp_index != null ? Number(r.cmp_index.toFixed(1)) : null)),
        });
      }
      if (showRevOverlay) {
        series.push({
          name: `${revenueLabel} (${computed.baseYearActual}=100)`,
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 2, color: OFA_COLORS.bluewood, type: 'dashed' },
          itemStyle: { color: OFA_COLORS.bluewood },
          data: rows.map((r) => (r.rev_index != null ? Number(r.rev_index.toFixed(1)) : null)),
        });
      }
      if (showFipiOverlay && rows.some((r) => r.fipi_index != null)) {
        series.push({
          name: `FIPI Price: ${fipiGroupName} (${computed.baseYearActual}=100)`,
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 2.2, color: OFA_COLORS.tulip },
          itemStyle: { color: OFA_COLORS.tulip },
          data: rows.map((r) => (r.fipi_index != null ? Number(r.fipi_index.toFixed(1)) : null)),
        });
      }
    }

    return {
      grid: { left: 16, right: 20, top: 38, bottom: 26, containLabel: true },
      tooltip: {
        trigger: 'axis',
        formatter: (params: any) => {
          const yr = params[0]?.axisValue;
          const row = rows.find((r) => String(r.year) === yr);
          const lines = params
            .map(
              (p: any) =>
                `<div style="display:flex;justify-content:space-between;gap:14px;font-size:12px;">
                  <span>${p.marker}${p.seriesName}</span>
                  <strong>${formatTipVal(p.value)}</strong>
                </div>`
            )
            .join('');
          const extra =
            row && viewMode === 'indexed'
              ? `<div style="margin-top:4px;padding-top:4px;border-top:1px solid #EDE6DE;font-size:11px;color:#5B6B76;">
                   Actual ${selectedExpense}: <strong>${formatCurrency(row.value)}</strong> · ${formatPercent(row.pct_of_rev)} of Rev · ${formatPercent(row.pct_of_opex)} of OpEx
                 </div>`
              : '';
          return `<div style="font-family:Roboto,sans-serif;"><div style="font-weight:700;margin-bottom:4px;">${yr}</div>${lines}${extra}</div>`;
        },
      },
      legend: { top: 0, textStyle: { fontSize: 11, color: '#334B58', fontFamily: 'Roboto, sans-serif' } },
      xAxis: { type: 'category', data: years, axisLabel: { color: '#5B6B76', fontSize: 11 } },
      yAxis: {
        type: 'value',
        scale: viewMode === 'indexed',
        splitNumber: 4,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: formatY },
      },
      series,
    };
  }, [computed, viewMode, selectedExpense, compareExpense, showRevOverlay, showFipiOverlay, revenueLabel, fipiGroupName, showLegacyBreak]);

  if (!validPoints.length) return null;

  const latest = computed.latest;
  const idxChange = latest?.index_val != null ? latest.index_val - 100 : null;

  return (
    <div className="bg-white rounded-xl border-2 border-[#334B58]/30 p-5 space-y-4">
      {/* Header & Selector Row */}
      <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-3 pb-3 border-b border-[#EDE6DE]">
        <div>
          <div className="flex items-center gap-1.5 text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
            <SlidersHorizontal className="w-3.5 h-3.5" />
            Individual Expense Time-Series Analyzer · {titleContext}
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <select
              aria-label="Select Individual Expense"
              value={selectedExpense}
              onChange={(e) => onSelectExpense(e.target.value)}
              className="px-3 py-1.5 rounded-lg border-2 border-[#334B58]/40 bg-[#FAF8F5] font-display font-extrabold text-sm text-[#1A242B] focus:outline-none focus:border-[#D7182A]"
            >
              {expenseNames.map((nm) => (
                <option key={nm} value={nm}>
                  {nm}
                </option>
              ))}
            </select>
            <span className="text-xs text-[#5B6B76]">
              ({availableYears[0]}–{availableYears[availableYears.length - 1]})
            </span>
          </div>
        </div>

        {/* Mode Switcher Pills: Dollar / % Rev / % OpEx / Indexed */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <div className="inline-flex rounded-lg border border-[#E2DBD2] overflow-hidden bg-[#FAF8F5]">
            {(
              [
                ['dollars', 'Dollar ($)'],
                ['pct_rev', '% of Revenue'],
                ['pct_opex', '% of OpEx'],
                ['indexed', 'Indexed (=100)'],
              ] as Array<[ViewMode, string]>
            ).map(([m, lbl]) => (
              <button
                key={m}
                onClick={() => setViewMode(m)}
                className={`px-3 py-1.5 font-display font-bold transition-colors ${
                  viewMode === m ? 'bg-[#D7182A] text-white' : 'text-[#334B58] hover:bg-[#EDE6DE]/70'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <button
            onClick={() => setShowTable((t) => !t)}
            className={`px-2.5 py-1.5 rounded-lg border font-medium inline-flex items-center gap-1 transition-colors ${
              showTable ? 'bg-[#334B58] text-white border-[#334B58]' : 'border-[#E2DBD2] text-[#334B58] bg-white hover:border-[#334B58]'
            }`}
          >
            <TableIcon className="w-3.5 h-3.5" />
            {showTable ? 'Hide Table' : 'Annual Table'}
          </button>
        </div>
      </div>

      {/* Live Contextual Definition of Selected Individual Expense */}
      <MetricExplainer definition={getExpenseDefinition(selectedExpense)} compact />

      {/* Indexed Mode Controls (Base Year + Compare 2nd Expense + Revenue & FIPI Price Overlays) */}
      {(viewMode === 'indexed' || viewMode === 'dollars') && (
        <div className="flex flex-wrap items-center gap-3 text-xs bg-[#FAF8F5] rounded-lg px-3.5 py-2.5 border border-[#EDE6DE]">
          {viewMode === 'indexed' && (
            <div className="flex items-center gap-1.5">
              <span className="font-display font-bold text-[11px] uppercase text-[#5B6B76]">Base Year (=100):</span>
              <select
                aria-label="Index Base Year"
                value={computed.baseYearActual}
                onChange={(e) => setBaseYear(Number(e.target.value))}
                className="px-2 py-1 rounded border border-[#E2DBD2] bg-white font-display font-bold text-[#1A242B] tabular-nums"
              >
                {availableYears.map((y) => (
                  <option key={y} value={y}>
                    {y}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="flex items-center gap-1.5">
            <span className="font-display font-bold text-[11px] uppercase text-[#5B6B76]">Compare Expense:</span>
            <select
              aria-label="Compare Second Expense"
              value={compareExpense}
              onChange={(e) => setCompareExpense(e.target.value)}
              className="px-2 py-1 rounded border border-[#E2DBD2] bg-white font-medium text-[#334B58] max-w-[200px]"
            >
              <option value="">None</option>
              {expenseNames
                .filter((n) => n !== selectedExpense)
                .map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
            </select>
          </div>

          {viewMode === 'indexed' && (
            <div className="flex flex-wrap items-center gap-3 ml-auto">
              <label className="inline-flex items-center gap-1.5 cursor-pointer text-[#334B58] font-medium">
                <input
                  type="checkbox"
                  checked={showRevOverlay}
                  onChange={(e) => setShowRevOverlay(e.target.checked)}
                  className="accent-[#334B58]"
                />
                {revenueLabel} (=100)
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer text-[#334B58] font-medium">
                <input
                  type="checkbox"
                  checked={showFipiOverlay}
                  onChange={(e) => setShowFipiOverlay(e.target.checked)}
                  className="accent-[#ECA842]"
                />
                Matched FIPI Price ({fipiGroupName})
              </label>
            </div>
          )}
        </div>
      )}

      {/* 5-Metric Summary Strip for This Individual Expense */}
      {latest && (
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5 text-xs tabular-nums">
          <div className="rounded-lg bg-[#FAF8F5] border border-[#EDE6DE] p-3">
            <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
              {latest.year} Spend
            </div>
            <div className="text-base font-display font-extrabold text-[#1A242B] mt-0.5">
              {formatCurrency(latest.value)}
            </div>
            <div className={`text-[10.5px] font-semibold ${(latest.yoy_pct ?? 0) <= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}`}>
              {formatPercent(latest.yoy_pct, { signed: true })} YoY
            </div>
          </div>
          <div className="rounded-lg bg-[#FAF8F5] border border-[#EDE6DE] p-3">
            <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
              % of {revenueLabel.includes('Cash') ? 'FCR' : 'Revenue'}
            </div>
            <div className="text-base font-display font-extrabold text-[#334B58] mt-0.5">
              {formatPercent(latest.pct_of_rev)}
            </div>
            <div className="text-[10.5px] text-[#5B6B76]">
              {computed.ppRevChange != null
                ? `${computed.ppRevChange >= 0 ? '+' : ''}${computed.ppRevChange.toFixed(1).replace(/\.0$/, '')} pp vs ${computed.baseYearActual}`
                : '—'}
            </div>
          </div>
          <div className="rounded-lg bg-[#FAF8F5] border border-[#EDE6DE] p-3">
            <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
              % of Total OpEx
            </div>
            <div className="text-base font-display font-extrabold text-[#334B58] mt-0.5">
              {formatPercent(latest.pct_of_opex)}
            </div>
            <div className="text-[10.5px] text-[#5B6B76]">Cost weight</div>
          </div>
          <div className="rounded-lg bg-[#D7182A]/5 border border-[#D7182A]/25 p-3">
            <div className="text-[10px] font-display font-bold uppercase text-[#D7182A]">
              Index ({computed.baseYearActual} = 100)
            </div>
            <div className="text-base font-display font-extrabold text-[#1A242B] mt-0.5">
              {latest.index_val != null ? latest.index_val.toFixed(1).replace(/\.0$/, '') : '—'}
            </div>
            <div className={`text-[10.5px] font-bold ${(idxChange ?? 0) <= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}`}>
              {idxChange != null ? `${formatPercent(idxChange, { signed: true })} cumulative` : '—'}
            </div>
          </div>
          <div className="rounded-lg bg-[#FAF8F5] border border-[#EDE6DE] p-3">
            <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
              CAGR &amp; Peak Year
            </div>
            <div className="text-base font-display font-extrabold text-[#1A242B] mt-0.5">
              {computed.cagr != null ? `${formatPercent(computed.cagr, { signed: true })}/yr` : '—'}
            </div>
            <div className="text-[10.5px] text-[#5B6B76]">
              Peak: {computed.peak?.year} ({formatCurrency(computed.peak?.value)})
            </div>
          </div>
        </div>
      )}

      {/* Main Chart */}
      <EChart option={chartOption} height={310} />

      {/* Optional Expandable Annual Data Table */}
      {showTable && (
        <div className="overflow-x-auto max-h-[280px] overflow-y-auto border border-[#E2DBD2] rounded-lg">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#EDE6DE] text-[#334B58] font-display text-[11px] sticky top-0">
              <tr>
                <th className="py-2 px-3">Year</th>
                <th className="py-2 px-3 text-right">Dollar ($)</th>
                <th className="py-2 px-3 text-right">YoY %</th>
                <th className="py-2 px-3 text-right">% of Revenue</th>
                <th className="py-2 px-3 text-right">% of OpEx</th>
                <th className="py-2 px-3 text-right">Index ({computed.baseYearActual}=100)</th>
                <th className="py-2 px-3 text-right">FIPI ({computed.baseYearActual}=100)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EDE6DE] tabular-nums">
              {[...computed.rows].reverse().map((r) => (
                <tr key={r.year} className={`hover:bg-[#FAF8F5] ${r.year === focusYear ? 'bg-[#D7182A]/5 font-semibold' : ''}`}>
                  <td className="py-1.5 px-3 font-medium text-[#1A242B]">{r.year}</td>
                  <td className="py-1.5 px-3 text-right text-[#1A242B]">{formatCurrency(r.value)}</td>
                  <td className={`py-1.5 px-3 text-right font-semibold ${(r.yoy_pct ?? 0) <= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}`}>
                    {formatPercent(r.yoy_pct, { signed: true })}
                  </td>
                  <td className="py-1.5 px-3 text-right text-[#334B58]">{formatPercent(r.pct_of_rev)}</td>
                  <td className="py-1.5 px-3 text-right text-[#5B6B76]">{formatPercent(r.pct_of_opex)}</td>
                  <td className="py-1.5 px-3 text-right font-bold text-[#D7182A]">
                    {r.index_val != null ? r.index_val.toFixed(1).replace(/\.0$/, '') : '—'}
                  </td>
                  <td className="py-1.5 px-3 text-right text-[#5B6B76]">
                    {r.fipi_index != null ? r.fipi_index.toFixed(1).replace(/\.0$/, '') : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
