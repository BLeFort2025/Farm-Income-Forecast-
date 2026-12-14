import React, { useEffect, useMemo, useState } from 'react';
import { Download } from 'lucide-react';
import { EChart } from '../components/EChart';
import { KpiCard } from '../components/KpiCard';
import { DollarBasis, SectorProfile } from '../types/api';
import { apiGet, exportCsvUrl } from '../utils/api';
import { formatCount, formatCurrency, formatPercent, OFA_COLORS } from '../utils/format';

interface FarmFamiliesViewProps {
  geo: string;
  geoName: string;
  year: number;
  basis: DollarBasis;
  sector: SectorProfile;
}

export const FarmFamiliesView: React.FC<FarmFamiliesViewProps> = ({ geo, geoName, year, basis, sector: globalSector }) => {
  const [sector, setSector] = useState<'Total, all sectors' | 'Unincorporated' | 'Incorporated'>('Total, all sectors');
  const [estimateType, setEstimateType] = useState<'Average per farm family' | 'Total estimate'>(
    'Average per farm family'
  );
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    apiGet(
      '/api/farm-families',
      {
        geo,
        year,
        sector,
        farm_type: globalSector.farm_type,
        estimate_type: estimateType,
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
  }, [geo, year, sector, globalSector.farm_type, estimateType, basis]);

  const byFarmTypeOption = useMemo(() => {
    if (!data?.by_farm_type) return {};
    const rows = data.by_farm_type
      .filter((r: any) => !['All Farm Types', 'All Crop Farms', 'All Livestock Farms'].includes(r.farm_type))
      .filter((r: any) => r.total_income != null)
      .sort((a: any, b: any) => (a.total_income || 0) - (b.total_income || 0));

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
            <strong>${ft}</strong> (${formatCount(rec.family_count)} families)<br/>
            Total Family Income: <strong>${formatCurrency(rec.total_income)}</strong><br/>
            • Farm Net Operating Income: <strong style="color:#D7182A">${formatCurrency(rec.farm_noi)}</strong> (${formatPercent(rec.farm_share_pct)})<br/>
            • Off-Farm Income: <strong style="color:#334B58">${formatCurrency(rec.off_farm_income)}</strong> (${formatPercent(rec.off_farm_share_pct)})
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
          name: 'Farm Net Operating Income',
          type: 'bar',
          stack: 'fam',
          barMaxWidth: 22,
          itemStyle: { color: OFA_COLORS.crimson },
          data: rows.map((r: any) => r.farm_noi ?? 0),
        },
        {
          name: 'Off-Farm Income',
          type: 'bar',
          stack: 'fam',
          barMaxWidth: 22,
          itemStyle: { color: OFA_COLORS.bluewood },
          data: rows.map((r: any) => r.off_farm_income ?? 0),
          label: {
            show: true,
            position: 'right',
            fontSize: 11,
            fontWeight: 600,
            color: '#1A242B',
            formatter: (p: any) => formatCurrency(rows[p.dataIndex]?.total_income),
          },
        },
      ],
    };
  }, [data]);

  const bySizeOption = useMemo(() => {
    if (!data?.by_revenue_class) return {};
    const rows = data.by_revenue_class;
    const maxShare = Math.max(100, ...rows.map((r: any) => Number(r.off_farm_share_pct || 0)));
    const yPctMax = Math.ceil(maxShare / 20) * 20;
    return {
      grid: { left: 12, right: 48, top: 34, bottom: 52, containLabel: true },
      tooltip: {
        trigger: 'axis',
        formatter: (items: any[]) => {
          if (!items?.length) return '';
          const hdr = items[0].axisValue;
          const lines = items.map((it) => {
            const isPct = String(it.seriesName).includes('%');
            const fmt = isPct ? formatPercent(it.value) : formatCurrency(it.value);
            return `${it.marker}${it.seriesName}: <strong>${fmt}</strong>`;
          });
          return `<strong>${hdr}</strong><br/>${lines.join('<br/>')}`;
        },
      },
      legend: { top: 0, textStyle: { fontSize: 11, color: '#334B58' } },
      xAxis: {
        type: 'category',
        data: rows.map((r: any) =>
          r.revenue_class.replace('$1,000,000 to $1,999,999', '$1M–$2M').replace('$2,000,000 and over', '$2M+').replace(' to ', '–')
        ),
        axisLabel: { color: '#334B58', fontSize: 10, rotate: 28, interval: 0 },
      },
      yAxis: [
        {
          type: 'value',
          splitNumber: 4,
          splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
          axisLabel: { color: '#5B6B76', fontSize: 10.5, formatter: (v: number) => formatCurrency(v) },
        },
        {
          type: 'value',
          max: yPctMax,
          splitLine: { show: false },
          axisLabel: { color: '#ECA842', fontSize: 10.5, formatter: (v: number) => `${v}%` },
        },
      ],
      series: [
        {
          name: 'Farm NOI',
          type: 'bar',
          stack: 'sz',
          barMaxWidth: 24,
          itemStyle: { color: OFA_COLORS.crimson },
          data: rows.map((r: any) => r.farm_noi),
        },
        {
          name: 'Off-Farm Income',
          type: 'bar',
          stack: 'sz',
          barMaxWidth: 24,
          itemStyle: { color: OFA_COLORS.bluewood },
          data: rows.map((r: any) => r.off_farm_income),
        },
        {
          name: 'Off-Farm Share (%)',
          type: 'line',
          yAxisIndex: 1,
          smooth: 0.15,
          lineStyle: { width: 2.5, color: OFA_COLORS.tulip },
          itemStyle: { color: OFA_COLORS.tulip },
          data: rows.map((r: any) => (r.off_farm_share_pct != null ? Number(r.off_farm_share_pct.toFixed(1)) : null)),
        },
      ],
    };
  }, [data]);

  const trendOption = useMemo(() => {
    if (!data?.trend) return {};
    return {
      grid: { left: 12, right: 16, top: 32, bottom: 24, containLabel: true },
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
          name: 'Off-Farm Income',
          type: 'bar',
          stack: 'tr',
          barMaxWidth: 28,
          itemStyle: { color: OFA_COLORS.bluewood },
          data: data.trend.map((t: any) => t.off_farm_income),
        },
        {
          name: 'Farm Net Operating Income',
          type: 'bar',
          stack: 'tr',
          barMaxWidth: 28,
          itemStyle: { color: OFA_COLORS.crimson },
          data: data.trend.map((t: any) => t.farm_noi),
        },
      ],
    };
  }, [data]);

  if (loading || !data) {
    return <div className="py-20 text-center text-sm text-[#5B6B76]">Loading farm family income accounts...</div>;
  }

  const allRow =
    data.by_farm_type.find((r: any) => r.farm_type === globalSector.farm_type) ||
    data.by_farm_type.find((r: any) => r.farm_type === 'All Farm Types') ||
    {};

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
            Farm Household Economics · {globalSector.farm_type} · Table 32-10-0213-01 (Latest Available: {data.year})
          </div>
          <h2 className="mt-0.5 text-xl font-display font-extrabold text-[#1A242B]">
            Off-Farm Earnings Supplied {formatPercent(allRow.off_farm_share_pct)} of {geoName}{' '}
            {globalSector.id !== 'all' ? `${globalSector.farm_type} ` : ''}Farm Family Income in {data.year}
          </h2>
          <p className="text-xs text-[#5B6B76] mt-1">
            Distinguishes household financial reality from farm-business profitability across unincorporated and
            incorporated operations, farm types, and revenue classes.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select
            value={sector}
            onChange={(e) => setSector(e.target.value as any)}
            className="px-3 py-1.5 rounded-lg border border-[#E2DBD2] bg-[#FAF8F5] font-medium"
          >
            <option value="Total, all sectors">All Sectors (Inc. & Uninc.)</option>
            <option value="Unincorporated">Unincorporated Farms</option>
            <option value="Incorporated">Incorporated Farms</option>
          </select>
          <div className="inline-flex rounded-lg border border-[#E2DBD2] overflow-hidden">
            {(['Average per farm family', 'Total estimate'] as const).map((et) => (
              <button
                key={et}
                onClick={() => setEstimateType(et)}
                className={`px-3 py-1.5 font-medium ${
                  estimateType === et ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'
                }`}
              >
                {et === 'Average per farm family' ? 'Per Family Avg' : 'All Families Total'}
              </button>
            ))}
          </div>
          <a
            href={exportCsvUrl('farm_families', geo, data.year, basis, {
              sector,
              estimate_type: estimateType,
              farm_type: globalSector.id !== 'all' ? globalSector.farm_type : undefined,
            })}
            className="px-3 py-1.5 rounded-lg font-medium border border-[#E2DBD2] text-[#334B58] hover:border-[#334B58] bg-white inline-flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5" /> CSV
          </a>
        </div>
      </div>

      {/* Headline KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
        <KpiCard
          label="Total Farm Family Income"
          value={allRow.total_income}
          subtitle={`${formatCount(allRow.family_count)} farm families`}
          accent="bluewood"
        />
        <KpiCard
          label="Off-Farm Income"
          value={allRow.off_farm_income}
          subtitle={`${formatPercent(allRow.off_farm_share_pct)} of total income`}
          accent="bluewood"
        />
        <KpiCard
          label="Farm Net Operating Income"
          value={allRow.farm_noi}
          subtitle={`${formatPercent(allRow.farm_share_pct)} of total income`}
          accent="crimson"
        />
        <KpiCard
          label="Total Income (CCA-Adjusted)"
          value={allRow.total_income_cca}
          subtitle={`Farm NOI after CCA: ${formatCurrency(allRow.farm_noi_cca)}`}
          accent="tulip"
        />
        <KpiCard
          label="Off-Farm Income Share"
          value={allRow.off_farm_share_pct}
          unit="percent"
          subtitle="Household diversification"
          accent="neutral"
        />
      </div>

      {/* Farm Type Split + Income Sources Breakdown */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-7 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B]">
            Farm vs. Off-Farm Income by Farm Type ({geoName}, {data.year})
          </h3>
          <EChart option={byFarmTypeOption} height={390} />
        </div>

        <div className="xl:col-span-5 bg-white rounded-xl border border-[#E2DBD2] p-5 space-y-5">
          <div>
            <h3 className="font-display font-bold text-base text-[#1A242B] mb-2">
              Exact Household Income Sources ({data.year})
            </h3>
            <div className="space-y-2">
              {data.income_sources.map((s: any) => {
                const share = allRow.total_income && s.value ? (s.value / allRow.total_income) * 100 : 0;
                return (
                  <div key={s.metric} className="flex items-center gap-2 text-xs">
                    <span className="w-44 truncate font-medium text-[#1A242B]">{s.label}</span>
                    <div className="flex-1 h-2 bg-[#EDE6DE] rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${Math.max(1.5, Math.abs(share))}%`,
                          backgroundColor: s.group === 'Farm' ? OFA_COLORS.crimson : OFA_COLORS.bluewood,
                        }}
                      />
                    </div>
                    <span className="w-20 text-right font-bold tabular-nums text-[#1A242B]">
                      {formatCurrency(s.value)}
                    </span>
                    <span className="w-12 text-right tabular-nums text-[#64748B]">{formatPercent(share)}</span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="pt-3 border-t border-[#EDE6DE]">
            <h4 className="font-display font-bold text-sm text-[#1A242B] mb-1">
              Farm vs. Off-Farm Trajectory (2015–{data.year})
            </h4>
            <EChart option={trendOption} height={185} />
          </div>
        </div>
      </div>

      {/* Off-Farm Dependence Across Revenue Classes */}
      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5">
        <h3 className="font-display font-bold text-base text-[#1A242B]">
          How Off-Farm Income Dependence Shifts Across Farm Revenue Sizes ({geoName}, {data.year})
        </h3>
        <p className="text-xs text-[#5B6B76] mt-0.5 mb-2">
          Small operations rely heavily on off-farm wages, whereas commercial farms ($500K+) generate the majority of
          family earnings from agricultural operations
        </p>
        <EChart option={bySizeOption} height={290} />
      </div>
    </div>
  );
};
