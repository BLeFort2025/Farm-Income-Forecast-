import React, { useEffect, useMemo, useState } from 'react';
import { Download, Search, X, TrendingUp } from 'lucide-react';
import { EChart } from '../components/EChart';
import { MetricExplainer } from '../components/MetricExplainer';
import { DollarBasis, SectorProfile } from '../types/api';
import { apiGet, exportCsvUrl } from '../utils/api';
import { formatCurrency, formatPercent, OFA_COLORS, statcanStatusLabel } from '../utils/format';
import { REVENUE_CATEGORY_DEFS } from '../utils/metricDefinitions';

interface CommoditiesViewProps {
  geo: string;
  geoName: string;
  year: number;
  basis: DollarBasis;
  sector: SectorProfile;
}

export const CommoditiesView: React.FC<CommoditiesViewProps> = ({ geo, geoName, year, basis, sector }) => {
  const [category, setCategory] = useState<'all' | 'Crops' | 'Livestock' | 'Direct Payments'>(
    sector.receipt_category || 'all'
  );
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [selectedRaw, setSelectedRaw] = useState<string | null>(null);
  const [detail, setDetail] = useState<any>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  useEffect(() => {
    setCategory(sector.receipt_category || 'all');
  }, [sector.id, sector.receipt_category]);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    apiGet('/api/commodities', { geo, year, basis, category }, ctrl.signal)
      .then(setData)
      .catch((err) => {
        if (err?.name !== 'AbortError') console.error(err);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [geo, year, basis, category]);

  useEffect(() => {
    if (!selectedRaw) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setSelectedRaw(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [selectedRaw]);

  useEffect(() => {
    if (!selectedRaw) {
      setDetail(null);
      return;
    }
    const ctrl = new AbortController();
    setDetailLoading(true);
    apiGet('/api/commodities/detail', { raw_commodity: selectedRaw, geo, basis }, ctrl.signal)
      .then(setDetail)
      .catch((err) => {
        if (err?.name !== 'AbortError') console.error(err);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setDetailLoading(false);
      });
    return () => ctrl.abort();
  }, [selectedRaw, geo, basis]);

  const rankedOption = useMemo(() => {
    if (!data?.ranked_leaves) return {};
    const leaves = data.ranked_leaves.filter((x: any) => (x.current || 0) > 0);
    const top12 = leaves.slice(0, 12);
    const rest = leaves.slice(12);
    const otherVal = rest.reduce((acc: number, x: any) => acc + (x.current || 0), 0);

    const chartRows = [...top12];
    if (otherVal > 0 && rest.length > 0) {
      chartRows.push({
        commodity: `Other (${rest.length} items)`,
        raw_commodity: null,
        category: 'Other',
        current: otherVal,
        diff: rest.reduce((acc: number, x: any) => acc + (x.diff || 0), 0),
      });
    }
    const ordered = [...chartRows].reverse();

    return {
      grid: { left: 12, right: 72, top: 10, bottom: 20, containLabel: true },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (params: any) => {
          const d = params[0].data;
          return `<div style="font-family:Roboto,sans-serif;font-size:12px;">
            <strong style="color:#1A242B">${params[0].name}</strong><br/>
            ${year}: <strong>${formatCurrency(d.value)}</strong><br/>
            YoY: <span style="color:${(d.diff || 0) >= 0 ? '#334B58' : '#D7182A'};font-weight:700">${formatCurrency(
            d.diff,
            { signed: true }
          )}</span>
            ${d.raw ? '<div style="font-size:10px;color:#64748B;margin-top:3px">Click to open 25-year & quarterly drawer</div>' : ''}
          </div>`;
        },
      },
      xAxis: {
        type: 'value',
        splitNumber: 4,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => formatCurrency(v) },
      },
      yAxis: {
        type: 'category',
        data: ordered.map((r: any) => r.commodity),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: '#1A242B', fontSize: 11.5, fontFamily: 'Roboto, sans-serif' },
      },
      series: [
        {
          type: 'bar',
          barMaxWidth: 24,
          data: ordered.map((r: any) => ({
            value: r.current,
            diff: r.diff,
            raw: r.raw_commodity,
            itemStyle: {
              color:
                r.category === 'Crops'
                  ? OFA_COLORS.bluewood
                  : r.category === 'Livestock'
                  ? OFA_COLORS.crimson
                  : r.category === 'Direct Payments'
                  ? OFA_COLORS.tulip
                  : '#94A3B8',
              borderRadius: [0, 3, 3, 0],
            },
          })),
          label: {
            show: true,
            position: 'right',
            fontSize: 11,
            fontWeight: 600,
            color: '#1A242B',
            formatter: (p: any) => formatCurrency(p.value),
          },
        },
      ],
    };
  }, [data, year]);

  const provMixOption = useMemo(() => {
    if (!data?.provincial_mix) return {};
    const rows = [...data.provincial_mix].reverse();
    return {
      grid: { left: 12, right: 20, top: 32, bottom: 20, containLabel: true },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (params: any) => {
          const prov = params[0].name;
          const lines = params
            .map(
              (p: any) =>
                `<div style="display:flex;justify-content:space-between;gap:12px;font-size:12px;">
                  <span>${p.marker}${p.seriesName}</span>
                  <strong>${formatPercent(p.value)}</strong>
                </div>`
            )
            .join('');
          return `<div style="font-family:Roboto,sans-serif;"><strong>${prov}</strong>${lines}</div>`;
        },
      },
      legend: { top: 0, right: 8, textStyle: { fontSize: 11, color: '#334B58' } },
      xAxis: {
        type: 'value',
        max: 100,
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => `${v}%` },
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
      },
      yAxis: {
        type: 'category',
        data: rows.map((r: any) => r.geo_name),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: '#1A242B', fontSize: 11 },
      },
      series: [
        {
          name: 'Crops',
          type: 'bar',
          stack: 'mix',
          barMaxWidth: 20,
          itemStyle: { color: OFA_COLORS.bluewood },
          data: rows.map((r: any) => (r.total_fcr ? (r.crops / r.total_fcr) * 100 : 0)),
        },
        {
          name: 'Livestock',
          type: 'bar',
          stack: 'mix',
          barMaxWidth: 20,
          itemStyle: { color: OFA_COLORS.crimson },
          data: rows.map((r: any) => (r.total_fcr ? (r.livestock / r.total_fcr) * 100 : 0)),
        },
        {
          name: 'Direct Payments',
          type: 'bar',
          stack: 'mix',
          barMaxWidth: 20,
          itemStyle: { color: OFA_COLORS.tulip },
          data: rows.map((r: any) => (r.total_fcr ? (r.direct_payments / r.total_fcr) * 100 : 0)),
        },
      ],
    };
  }, [data]);

  const detailTrendOption = useMemo(() => {
    if (!detail?.history) return {};
    return {
      grid: { left: 10, right: 16, top: 20, bottom: 24, containLabel: true },
      tooltip: {
        trigger: 'axis',
        formatter: (p: any) => `<strong>${p[0].axisValue}</strong>: ${formatCurrency(p[0].value)}`,
      },
      xAxis: {
        type: 'category',
        data: detail.history.map((h: any) => String(h.year)),
        axisLabel: { color: '#5B6B76', fontSize: 10 },
      },
      yAxis: {
        type: 'value',
        splitNumber: 3,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 10, formatter: (v: number) => formatCurrency(v) },
      },
      series: [
        {
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 2.5, color: OFA_COLORS.crimson },
          areaStyle: { color: 'rgba(215, 24, 42, 0.1)' },
          data: detail.history.map((h: any) => h.val),
        },
      ],
    };
  }, [detail]);

  const fppiOption = useMemo(() => {
    if (!detail?.fppi?.length) return {};
    return {
      grid: { left: 10, right: 16, top: 18, bottom: 24, containLabel: true },
      tooltip: {
        trigger: 'axis',
        formatter: (p: any) => `<strong>${p[0].axisValue}</strong>: ${p[0].value?.toFixed(1)} (2007=100)`,
      },
      xAxis: {
        type: 'category',
        data: detail.fppi.map((f: any) => f.ref_date.slice(0, 7)),
        axisLabel: { color: '#5B6B76', fontSize: 10 },
      },
      yAxis: {
        type: 'value',
        scale: true,
        splitNumber: 3,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 10 },
      },
      series: [
        {
          type: 'line',
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { width: 2, color: OFA_COLORS.bluewood },
          data: detail.fppi.map((f: any) => f.index_value),
        },
      ],
    };
  }, [detail]);

  const filteredTable = useMemo(() => {
    if (!data?.all_items) return [];
    return data.all_items.filter((x: any) => {
      if (search && !x.commodity.toLowerCase().includes(search.toLowerCase()) && !x.subgroup.toLowerCase().includes(search.toLowerCase())) {
        return false;
      }
      return x.current !== null || x.prior !== null || x.status === 'x';
    });
  }, [data, search]);

  if (loading || !data) {
    return <div className="py-20 text-center text-sm text-[#5B6B76]">Loading 86-line commodity cash receipts...</div>;
  }

  const tot = data.totals || {};

  return (
    <div className="space-y-6">
      {/* Header & Category Tabs */}
      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
            Farm Cash Receipts · Tables 32-10-0045-01, 32-10-0046-01 & 32-10-0106-01
          </div>
          <h2 className="mt-0.5 text-xl font-display font-extrabold text-[#1A242B]">
            {geoName} Commodity & Program Revenues ({year}): {formatCurrency(tot.total_fcr, { prose: true })}
          </h2>
          <p className="text-xs text-[#5B6B76] mt-1">
            Crops: <strong>{formatCurrency(tot.total_crops)}</strong> · Livestock:{' '}
            <strong>{formatCurrency(tot.total_livestock)}</strong> · Direct Payments:{' '}
            <strong>{formatCurrency(tot.total_direct)}</strong>. Click any commodity bar or row for 25-year history,
            2026 quarterly YTD momentum, and FPPI output prices.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {sector.cash_receipt_commodity && (
            <button
              onClick={() => setSelectedRaw(sector.cash_receipt_commodity)}
              className="px-3 py-1.5 rounded-lg text-xs font-display font-bold bg-[#334B58] text-white hover:bg-[#22343E]"
            >
              Open {sector.short_label || sector.label} 25-Yr &amp; YTD Drawer
            </button>
          )}
          {(['all', 'Crops', 'Livestock', 'Direct Payments'] as const).map((cat) => (
            <button
              key={cat}
              onClick={() => setCategory(cat)}
              className={`px-3 py-1.5 rounded-lg text-xs font-display font-bold transition-colors ${
                category === cat
                  ? 'bg-[#D7182A] text-white'
                  : 'bg-[#FAF8F5] text-[#334B58] border border-[#E2DBD2] hover:border-[#334B58]'
              }`}
            >
              {cat === 'all' ? 'All Receipts' : cat}
            </button>
          ))}
          <a
            href={exportCsvUrl('commodities', geo, year, basis)}
            className="px-3 py-1.5 rounded-lg text-xs font-medium border border-[#E2DBD2] text-[#334B58] hover:border-[#334B58] bg-white inline-flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5" /> CSV
          </a>
        </div>
      </div>

      <MetricExplainer definition={REVENUE_CATEGORY_DEFS[category] || REVENUE_CATEGORY_DEFS.all} compact />

      {/* Charts Row: Top Ranked Commodities + Provincial Mix */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-7 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <div className="flex items-baseline justify-between mb-1">
            <h3 className="font-display font-bold text-base text-[#1A242B]">
              Top Revenue-Generating Commodities ({geoName}, {year})
            </h3>
            <div className="flex items-center gap-3 text-[11px] text-[#5B6B76]">
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#334B58]" /> Crops
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#D7182A]" /> Livestock
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#ECA842]" /> Direct Payments
              </span>
            </div>
          </div>
          <EChart
            option={rankedOption}
            height={400}
            onChartClick={(p) => {
              if (p?.data?.raw) setSelectedRaw(p.data.raw);
            }}
          />
        </div>

        <div className="xl:col-span-5 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B]">
            Regional Commodity Specialization ({year})
          </h3>
          <p className="text-xs text-[#5B6B76] mt-0.5 mb-2">
            Revenue composition across provinces explains why crop vs. livestock cycles diverge regionally
          </p>
          <EChart option={provMixOption} height={385} />
        </div>
      </div>

      {/* Subgroup Summary Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
        {data.subgroups.slice(0, 10).map((sg: any) => (
          <div key={sg.subgroup} className="bg-white rounded-lg border border-[#E2DBD2] p-3.5">
            <div className="text-[11px] font-display font-bold text-[#334B58] truncate">{sg.subgroup}</div>
            <div className="text-lg font-display font-extrabold text-[#1A242B] tabular-nums mt-1">
              {formatCurrency(sg.current)}
            </div>
            <div className="mt-1 flex items-center justify-between text-[11px] tabular-nums">
              <span className={(sg.diff || 0) >= 0 ? 'text-[#334B58] font-semibold' : 'text-[#D7182A] font-semibold'}>
                {formatPercent(sg.pct_change, { signed: true })}
              </span>
              <span className="text-[#64748B]">{formatPercent(sg.share_of_fcr)} of FCR</span>
            </div>
          </div>
        ))}
      </div>

      {/* Full Commodity & Direct Program Payments Tables */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-8 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="font-display font-bold text-base text-[#1A242B]">
                Detailed Commodity Receipts Ledger ({filteredTable.length} Lines)
              </h3>
              <p className="text-xs text-[#5B6B76]">Click any row to inspect 25-year history, provincial shares & 2026 YTD</p>
            </div>
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-2.5 top-2" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search commodities..."
                className="pl-8 pr-3 py-1.5 text-xs rounded-lg border border-[#E2DBD2] bg-white w-48 focus:outline-none focus:border-[#334B58]"
              />
            </div>
          </div>

          <div className="overflow-x-auto max-h-[440px] overflow-y-auto border border-[#E2DBD2] rounded-lg">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#EDE6DE] text-[#334B58] font-display text-[11px] sticky top-0">
                <tr>
                  <th className="py-2.5 px-3">Commodity</th>
                  <th className="py-2.5 px-2">Group</th>
                  <th className="py-2.5 px-3 text-right">{year - 1}</th>
                  <th className="py-2.5 px-3 text-right">{year}</th>
                  <th className="py-2.5 px-3 text-right">YoY $</th>
                  <th className="py-2.5 px-3 text-right">YoY %</th>
                  <th className="py-2.5 px-3 text-right">Share</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EDE6DE] tabular-nums">
                {filteredTable.map((r: any) => (
                  <tr
                    key={r.raw_commodity}
                    onClick={() => setSelectedRaw(r.raw_commodity)}
                    className={`cursor-pointer hover:bg-[#FAF8F5] ${
                      !r.is_leaf ? 'bg-[#FAF8F5]/80 font-semibold' : ''
                    } ${selectedRaw === r.raw_commodity ? 'bg-[#D7182A]/5' : ''}`}
                  >
                    <td className="py-2 px-3 text-[#1A242B]">
                      <span className={r.depth >= 3 ? 'pl-3 text-[#5B6B76]' : ''}>{r.commodity}</span>
                    </td>
                    <td className="py-2 px-2 text-[#5B6B76]">{r.subgroup}</td>
                    <td className="py-2 px-3 text-right text-[#5B6B76]">{formatCurrency(r.prior)}</td>
                    <td className="py-2 px-3 text-right font-medium text-[#1A242B]">
                      {r.current !== null ? (
                        formatCurrency(r.current)
                      ) : (
                        <span title={statcanStatusLabel(r.status)} className="text-[#94A3B8] text-[11px]">
                          {r.status === 'x' ? 'Suppressed' : '—'}
                        </span>
                      )}
                    </td>
                    <td
                      className={`py-2 px-3 text-right font-semibold ${
                        (r.diff || 0) >= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'
                      }`}
                    >
                      {formatCurrency(r.diff, { signed: true })}
                    </td>
                    <td className="py-2 px-3 text-right text-[#5B6B76]">
                      {formatPercent(r.pct_change, { signed: true })}
                    </td>
                    <td className="py-2 px-3 text-right text-[#5B6B76]">{formatPercent(r.share_of_fcr)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Program-level Direct Payments Panel (32-10-0106-01) */}
        <div className="xl:col-span-4 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B]">
            Direct Government Payments Breakdown ({year})
          </h3>
          <p className="text-xs text-[#5B6B76] mt-0.5 mb-3">
            Granular federal & provincial BRM programs (Table 32-10-0106-01)
          </p>
          <div className="max-h-[440px] overflow-y-auto divide-y divide-[#EDE6DE] border border-[#E2DBD2] rounded-lg">
            {data.direct_payments_detail.slice(0, 35).map((dp: any) => (
              <div
                key={dp.program_name}
                className={`px-3 py-2 flex items-center justify-between gap-2 text-xs ${
                  !dp.is_leaf ? 'bg-[#EDE6DE]/40 font-semibold' : ''
                }`}
              >
                <span className="text-[#1A242B] truncate" title={dp.program_name}>
                  {dp.program_name}
                </span>
                <div className="text-right shrink-0 tabular-nums">
                  <div className="font-bold text-[#334B58]">{formatCurrency(dp.current)}</div>
                  {dp.prior !== null && dp.current !== null && (
                    <div
                      className={`text-[10px] ${
                        dp.current - dp.prior >= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'
                      }`}
                    >
                      {formatCurrency(dp.current - dp.prior, { signed: true })}
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Commodity Detail Slide-Over Drawer */}
      {selectedRaw && (
        <div className="fixed inset-0 z-50 flex justify-end bg-black/40 backdrop-blur-[1px]">
          <div className="w-full max-w-2xl bg-white h-full shadow-2xl flex flex-col">
            <div className="px-6 py-4 bg-[#334B58] text-white flex items-center justify-between">
              <div>
                <div className="text-[10px] uppercase tracking-wider text-[#ECA842] font-display font-bold">
                  Commodity Deep Dive · {geoName}
                </div>
                <h3 className="font-display font-bold text-lg">
                  {data.all_items.find((x: any) => x.raw_commodity === selectedRaw)?.commodity || selectedRaw}
                </h3>
              </div>
              <button
                onClick={() => setSelectedRaw(null)}
                aria-label="Close commodity drawer"
                className="p-1.5 rounded hover:bg-white/10"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-6 space-y-6">
              {detailLoading || !detail ? (
                <div className="py-16 text-center text-sm text-[#5B6B76]">Loading commodity details...</div>
              ) : (
                <>
                  <div>
                    <h4 className="font-display font-bold text-sm text-[#1A242B] mb-1">
                      Annual Cash Receipts Trajectory (2000–{detail.latest_year})
                    </h4>
                    <EChart option={detailTrendOption} height={210} />
                  </div>

                  {/* Quarterly 2026 YTD Momentum */}
                  {detail.quarterly?.length > 0 && (
                    <div className="rounded-lg border border-[#E2DBD2] bg-[#FAF8F5] p-4">
                      <div className="flex items-center justify-between mb-2">
                        <h4 className="font-display font-bold text-xs uppercase tracking-wider text-[#334B58] flex items-center gap-1.5">
                          <TrendingUp className="w-3.5 h-3.5 text-[#D7182A]" />
                          Recent Quarterly Cash Receipts (Through 2026 Q3)
                        </h4>
                        <span className="text-[10px] text-[#64748B]">Nominal CAD</span>
                      </div>
                      <div className="grid grid-cols-4 gap-2 text-xs tabular-nums">
                        {detail.quarterly.slice(-8).map((q: any) => (
                          <div key={q.ref_date} className="bg-white rounded p-2 border border-[#EDE6DE]">
                            <div className="text-[10px] text-[#64748B]">
                              {q.year} Q{q.quarter}
                            </div>
                            <div className="font-bold text-[#1A242B] mt-0.5">{formatCurrency(q.val)}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* FPPI Output Price Context */}
                  {detail.fppi?.length > 0 && (
                    <div>
                      <div className="flex items-baseline justify-between mb-1">
                        <h4 className="font-display font-bold text-sm text-[#1A242B]">
                          Farm Product Price Index — {detail.fppi_group}
                        </h4>
                        <span className="text-[11px] text-[#64748B]">Monthly (2007 = 100)</span>
                      </div>
                      <EChart option={fppiOption} height={190} />
                    </div>
                  )}

                  {/* Provincial Shares */}
                  <div>
                    <h4 className="font-display font-bold text-sm text-[#1A242B] mb-2">
                      Provincial Production Shares ({detail.latest_year})
                    </h4>
                    <div className="space-y-1.5">
                      {(() => {
                        const totProv = detail.provincial_shares.reduce((a: number, b: any) => a + (b.val || 0), 0);
                        return detail.provincial_shares
                          .filter((p: any) => (p.val || 0) > 0)
                          .map((p: any) => {
                            const pct = totProv > 0 ? (p.val / totProv) * 100 : 0;
                            return (
                              <div key={p.geo_code} className="flex items-center gap-2 text-xs">
                                <span className="w-36 truncate font-medium text-[#1A242B]">{p.geo_name}</span>
                                <div className="flex-1 h-2 bg-[#EDE6DE] rounded-full overflow-hidden">
                                  <div
                                    className="h-full rounded-full"
                                    style={{
                                      width: `${Math.max(2, pct)}%`,
                                      backgroundColor: p.geo_code === geo ? OFA_COLORS.crimson : OFA_COLORS.bluewood,
                                    }}
                                  />
                                </div>
                                <span className="w-20 text-right tabular-nums font-semibold text-[#1A242B]">
                                  {formatCurrency(p.val)}
                                </span>
                                <span className="w-12 text-right tabular-nums text-[#64748B]">{formatPercent(pct)}</span>
                              </div>
                            );
                          });
                      })()}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
