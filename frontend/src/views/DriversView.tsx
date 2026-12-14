import React, { useEffect, useMemo, useState } from 'react';
import { Search } from 'lucide-react';
import { EChart } from '../components/EChart';
import { MetricExplainer } from '../components/MetricExplainer';
import { DollarBasis, SectorProfile } from '../types/api';
import { apiGet } from '../utils/api';
import { formatCurrency, formatPercent, OFA_COLORS } from '../utils/format';
import { INCOME_AND_CORE_MEASURES } from '../utils/metricDefinitions';

interface DriversViewProps {
  geo: string;
  geoName: string;
  year: number;
  basis: DollarBasis;
  sector: SectorProfile;
}

export const DriversView: React.FC<DriversViewProps> = ({ geo, geoName, year, basis, sector }) => {
  const isSectorMode = sector.id !== 'all';
  const [measure, setMeasure] = useState<'nci' | 'rni' | 'tni'>('nci');
  const [estimateType, setEstimateType] = useState<'Average per farm' | 'Total estimate'>('Average per farm');
  const [compareTo, setCompareTo] = useState<string>('prior');
  const [topN, setTopN] = useState<number>(5);
  const [bucketFilter, setBucketFilter] = useState<string>('All');
  const [search, setSearch] = useState('');
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setBucketFilter('All');
  }, [sector.id]);

  // Prevent nonsensical backwards baseline comparisons (e.g., 2019 vs 2020)
  useEffect(() => {
    if ((compareTo === '2020' && year <= 2020) || (compareTo === '2019' && year <= 2019)) {
      setCompareTo('prior');
    }
  }, [year, compareTo]);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    const req = !isSectorMode
      ? apiGet('/api/drivers', { geo, year, compare_to: compareTo, measure, basis, top_n: topN }, ctrl.signal)
      : apiGet(
          '/api/sector/drivers',
          {
            geo,
            sector_id: sector.id,
            year,
            compare_to: compareTo,
            estimate_type: estimateType,
            basis,
            top_n: topN,
          },
          ctrl.signal
        );
    req
      .then(setData)
      .catch((err) => {
        if (err?.name !== 'AbortError') console.error(err);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [isSectorMode, geo, sector.id, year, compareTo, measure, estimateType, basis, topN]);

  const waterfallOption = useMemo(() => {
    if (!data?.waterfall_steps) return {};
    const steps = data.waterfall_steps;
    const labels = steps.map((s: any) =>
      String(s.label)
        .replace('Net Cash Income', 'NCI')
        .replace('Realized Net Income', 'RNI')
        .replace('Total Net Income', 'TNI')
    );
    const baseData: number[] = [];
    const barData: any[] = [];
    let running = 0;

    for (const s of steps) {
      const v = Number(s.impact || 0);
      if (s.kind === 'start' || s.kind === 'end') {
        baseData.push(v >= 0 ? 0 : v);
        barData.push({
          value: Math.abs(v),
          rawValue: v,
          bucket: s.bucket,
          isAnchor: true,
          itemStyle: {
            color: s.kind === 'end' ? OFA_COLORS.crimson : OFA_COLORS.bluewood,
            borderRadius: [3, 3, 0, 0],
          },
        });
        running = v;
      } else {
        baseData.push(Math.min(running, running + v));
        barData.push({
          value: Math.abs(v),
          rawValue: v,
          bucket: s.bucket,
          isAnchor: false,
          itemStyle: {
            color:
              s.bucket === 'Direct Payments' || s.bucket === 'Program Payments'
                ? OFA_COLORS.tulip
                : v >= 0
                ? '#334B58'
                : '#DC4949',
            borderRadius: [3, 3, 3, 3],
          },
        });
        running += v;
      }
    }

    return {
      grid: { left: 54, right: 20, top: 44, bottom: 76, containLabel: true },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (params: any) => {
          const item = params.find((p: any) => p.seriesName === 'Impact');
          if (!item) return '';
          const d = item.data;
          return `<div style="font-family:Roboto,sans-serif;font-size:12px;">
            <div style="font-size:10px;text-transform:uppercase;color:#64748B;">${d.bucket}</div>
            <strong style="color:#1A242B">${item.name}</strong><br/>
            <span style="font-size:14px;font-weight:700;color:${d.rawValue < 0 ? '#D7182A' : '#334B58'}">
              ${formatCurrency(d.rawValue, { signed: !d.isAnchor })}
            </span>
          </div>`;
        },
      },
      xAxis: {
        type: 'category',
        data: labels,
        axisLine: { lineStyle: { color: '#CBD5E1' } },
        axisTick: { show: false },
        axisLabel: { color: '#1A242B', fontSize: 10.5, interval: 0, rotate: 30 },
      },
      yAxis: {
        type: 'value',
        splitNumber: 4,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => formatCurrency(v) },
      },
      series: [
        { name: 'Base', type: 'bar', stack: 'drv', silent: true, itemStyle: { color: 'transparent' }, data: baseData },
        {
          name: 'Impact',
          type: 'bar',
          stack: 'drv',
          barMaxWidth: 40,
          label: {
            show: true,
            position: 'top',
            distance: 4,
            fontSize: 10.5,
            fontWeight: 600,
            color: '#1A242B',
            formatter: (p: any) => formatCurrency(p.data.rawValue, { signed: !p.data.isAnchor }),
          },
          data: barData,
        },
      ],
    };
  }, [data]);

  const bucketOptions = useMemo(() => {
    if (!isSectorMode) return ['All', 'Crops', 'Livestock', 'Direct Payments', 'Operating Expenses'];
    return ['All', 'Operating Revenues', 'Program Payments', 'Operating Expenses'];
  }, [isSectorMode]);

  const filteredItems = useMemo(() => {
    if (!data?.full_line_items) return [];
    return data.full_line_items.filter((x: any) => {
      if (bucketFilter !== 'All' && x.bucket !== bucketFilter) return false;
      if (search && !x.name.toLowerCase().includes(search.toLowerCase()) && !x.subgroup.toLowerCase().includes(search.toLowerCase())) {
        return false;
      }
      return Math.abs(x.income_impact || 0) >= 50 || Math.abs(x.current || 0) >= 50;
    });
  }, [data, bucketFilter, search]);

  if (loading || !data) {
    return <div className="py-20 text-center text-sm text-[#5B6B76]">Computing 100% reconciled driver waterfall...</div>;
  }

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div>
            <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
              Exact Variance Attribution · 100% Reconciled {isSectorMode ? `· ${sector.farm_type} (ATDP)` : ''}
            </div>
            <h2 className="mt-0.5 text-xl font-display font-extrabold text-[#1A242B]">
              What Drove {geoName} {data.measure_label}: {data.compare_label} → {data.year}
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            {!isSectorMode ? (
              <select
                value={measure}
                onChange={(e) => setMeasure(e.target.value as any)}
                className="px-3 py-1.5 rounded-lg border border-[#E2DBD2] bg-[#FAF8F5] font-medium text-[#1A242B]"
              >
                <option value="nci">Net Cash Income (NCI)</option>
                <option value="rni">Realized Net Income (RNI)</option>
                <option value="tni">Total Net Income (TNI)</option>
              </select>
            ) : (
              <div className="inline-flex rounded-lg border border-[#E2DBD2] overflow-hidden">
                {(['Average per farm', 'Total estimate'] as const).map((et) => (
                  <button
                    key={et}
                    onClick={() => setEstimateType(et)}
                    className={`px-3 py-1.5 font-medium ${estimateType === et ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'}`}
                  >
                    {et === 'Average per farm' ? 'Per Farm Avg' : 'Sector Total'}
                  </button>
                ))}
              </div>
            )}
            <select
              value={compareTo}
              onChange={(e) => setCompareTo(e.target.value)}
              className="px-3 py-1.5 rounded-lg border border-[#E2DBD2] bg-[#FAF8F5] font-medium text-[#1A242B]"
            >
              <option value="prior">vs. Prior Year ({data.year - 1})</option>
              <option value="5yr_avg">vs. 5-Year Average</option>
              {data.year > 2020 && <option value="2020">vs. 2020 Baseline</option>}
              {data.year > 2019 && <option value="2019">vs. 2019 Pre-Pandemic</option>}
            </select>
            <select
              value={topN}
              onChange={(e) => setTopN(Number(e.target.value))}
              className="px-3 py-1.5 rounded-lg border border-[#E2DBD2] bg-[#FAF8F5] font-medium text-[#1A242B]"
            >
              <option value={4}>Top 4 Movers</option>
              <option value={5}>Top 5 Movers</option>
              <option value={8}>Top 8 Movers</option>
            </select>
          </div>
        </div>

        <MetricExplainer
          definition={isSectorMode ? INCOME_AND_CORE_MEASURES.noi : INCOME_AND_CORE_MEASURES[measure]}
          showIncomeComparison={!isSectorMode}
          activeIncomeKey={measure}
          onSelectIncomeKey={!isSectorMode ? (k) => setMeasure(k) : undefined}
        />

        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 pt-2 border-t border-[#EDE6DE]">
          <div className="rounded-lg bg-[#FAF8F5] p-3.5 border border-[#EDE6DE]">
            <div className="text-[11px] font-semibold uppercase text-[#5B6B76]">{data.compare_label} Baseline</div>
            <div className="text-xl font-display font-extrabold text-[#334B58] tabular-nums mt-0.5">
              {formatCurrency(data.start_value)}
            </div>
          </div>
          <div className="rounded-lg bg-[#334B58]/5 p-3.5 border border-[#334B58]/20">
            <div className="text-[11px] font-semibold uppercase text-[#334B58]">Total Positive Lifts</div>
            <div className="text-xl font-display font-extrabold text-[#334B58] tabular-nums mt-0.5">
              {formatCurrency(data.total_positive_drivers, { signed: true })}
            </div>
          </div>
          <div className="rounded-lg bg-[#D7182A]/5 p-3.5 border border-[#D7182A]/20">
            <div className="text-[11px] font-semibold uppercase text-[#D7182A]">Total Negative Drags</div>
            <div className="text-xl font-display font-extrabold text-[#D7182A] tabular-nums mt-0.5">
              {formatCurrency(data.total_negative_drags, { signed: true })}
            </div>
          </div>
          <div className="rounded-lg bg-[#EDE6DE]/70 p-3.5 border border-[#D7182A]/40">
            <div className="text-[11px] font-display font-bold uppercase text-[#1A242B]">
              Net Change → {data.year} ({formatCurrency(data.end_value)})
            </div>
            <div className={`text-xl font-display font-extrabold tabular-nums mt-0.5 ${data.net_change >= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}`}>
              {formatCurrency(data.net_change, { signed: true })}{' '}
              <span className="text-sm font-bold">({formatPercent(data.net_change_pct, { signed: true })})</span>
            </div>
          </div>
        </div>
      </div>

      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <p className="text-xs text-[#5B6B76]">
            Operating expense changes are shown as <strong>income impacts</strong>: higher input costs pull net income down (crimson), while lower costs lift income (slate blue).
          </p>
          <span className="text-[11px] px-2 py-0.5 rounded bg-[#EDE6DE] text-[#334B58] font-medium">
            Reconciliation Gap: {formatCurrency(data.reconciliation_check)}
          </span>
        </div>
        <EChart option={waterfallOption} height={400} />

        <div className="mt-4 pt-4 border-t border-[#EDE6DE] grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-5 gap-2.5">
          {data.pillar_summary.map((p: any) => (
            <div key={p.label} className="rounded-lg bg-[#FAF8F5] px-3 py-2 border border-[#EDE6DE]">
              <div className="text-[10px] font-semibold uppercase text-[#5B6B76] truncate">{p.label}</div>
              <div className={`text-sm font-display font-bold tabular-nums mt-0.5 ${p.impact >= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}`}>
                {formatCurrency(p.impact, { signed: true })}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="font-display font-bold text-base text-[#1A242B]">Complete Revenue & Expense Driver Ledger</h3>
            <p className="text-xs text-[#5B6B76]">Every individual line item ranked by exact impact on net income</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {bucketOptions.map((b) => (
              <button
                key={b}
                onClick={() => setBucketFilter(b)}
                className={`px-2.5 py-1 rounded text-xs font-medium transition-colors ${
                  bucketFilter === b ? 'bg-[#334B58] text-white' : 'bg-[#FAF8F5] text-[#334B58] border border-[#E2DBD2] hover:border-[#334B58]'
                }`}
              >
                {b}
              </button>
            ))}
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-2.5 top-2" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter item..."
                className="pl-8 pr-3 py-1 text-xs rounded border border-[#E2DBD2] bg-white w-40 focus:outline-none focus:border-[#334B58]"
              />
            </div>
          </div>
        </div>

        <div className="overflow-x-auto max-h-[420px] overflow-y-auto border border-[#E2DBD2] rounded-lg">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#EDE6DE] text-[#334B58] font-display text-[11px] sticky top-0">
              <tr>
                <th className="py-2.5 px-3">Line Item</th>
                <th className="py-2.5 px-2">Category</th>
                <th className="py-2.5 px-3 text-right">{data.compare_label}</th>
                <th className="py-2.5 px-3 text-right">{data.year}</th>
                <th className="py-2.5 px-3 text-right">Raw Change</th>
                <th className="py-2.5 px-3 text-right">Income Impact</th>
                <th className="py-2.5 px-3 text-right">% Change</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EDE6DE] tabular-nums">
              {filteredItems.map((it: any) => (
                <tr key={`${it.bucket}-${it.raw_name}`} className="hover:bg-[#FAF8F5]">
                  <td className="py-2 px-3 font-medium text-[#1A242B]">
                    {it.name}
                    <span className="ml-1.5 text-[10px] text-[#64748B] font-normal">{it.subgroup}</span>
                  </td>
                  <td className="py-2 px-2">
                    <span className="inline-flex px-2 py-0.5 rounded-full text-[10px] font-medium bg-[#FAF8F5] border border-[#E2DBD2] text-[#334B58]">
                      {it.bucket}
                    </span>
                  </td>
                  <td className="py-2 px-3 text-right text-[#5B6B76]">{formatCurrency(it.base)}</td>
                  <td className="py-2 px-3 text-right text-[#1A242B] font-medium">{formatCurrency(it.current)}</td>
                  <td className="py-2 px-3 text-right text-[#5B6B76]">{formatCurrency(it.raw_diff, { signed: true })}</td>
                  <td className={`py-2 px-3 text-right font-bold ${it.income_impact >= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}`}>
                    {formatCurrency(it.income_impact, { signed: true })}
                  </td>
                  <td className="py-2 px-3 text-right text-[#5B6B76]">{formatPercent(it.pct_change, { signed: true })}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
