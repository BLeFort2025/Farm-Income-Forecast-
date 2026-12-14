import React, { useEffect, useMemo, useState } from 'react';
import { echarts } from '../utils/echartsSetup';
import { Download, MapPin } from 'lucide-react';
import { EChart } from '../components/EChart';
import { DollarBasis, SectorProfile } from '../types/api';
import { apiGet, exportCsvUrl } from '../utils/api';
import { formatCount, formatCurrency, formatPercent, OFA_COLORS } from '../utils/format';

interface GeographyViewProps {
  geo: string;
  year: number;
  basis: DollarBasis;
  sector: SectorProfile;
  onSelectGeo: (geoCode: string) => void;
}

type GeoMode = 'provinces' | 'census' | 'ontario_omafa';

const registeredMaps = new Set<string>();
let cachedOntarioGeoFeatures: any[] = [];

function normalizeCountyKey(name: string): string {
  return name
    .toLowerCase()
    .replace(/\s*\/\s*.+$/, '')
    .replace(
      /\b(county|counties|regional municipality|district municipality|united counties|division|district|municipality|city of)\b/g,
      ''
    )
    .replace(/[^a-z]/g, '')
    .trim();
}

export const GeographyView: React.FC<GeographyViewProps> = ({ geo, year, basis, sector, onSelectGeo }) => {
  const [mode, setMode] = useState<GeoMode>(geo === 'ON' ? 'ontario_omafa' : 'provinces');
  const [provMetric, setProvMetric] = useState<'nci' | 'margin_pct' | 'yoy_nci_pct' | 'avg_noi_per_farm' | 'fcr'>('nci');
  const [provData, setProvData] = useState<any>(null);

  // Census sub-provincial state
  const [censusLevel, setCensusLevel] = useState<'CAR' | 'CD'>('CD');
  const [censusProv, setCensusProv] = useState<string>(geo === 'CA' ? 'ON' : geo);
  const [censusMetric, setCensusMetric] = useState<'operating_revenues' | 'implied_noi' | 'margin_pct' | 'avg_noi_per_farm'>('operating_revenues');
  const [censusData, setCensusData] = useState<any>(null);
  const [selectedCensusUid, setSelectedCensusUid] = useState<string | null>(null);
  const [censusDetail, setCensusDetail] = useState<any>(null);

  // OMAFA Ontario county state
  const [omafaCommodity, setOmafaCommodity] = useState<string>(
    sector.omafa_commodity || 'Total Farm Cash Receipts'
  );
  const [omafaCounty, setOmafaCounty] = useState<string | null>(null);
  const [omafaData, setOmafaData] = useState<any>(null);

  useEffect(() => {
    if (sector.omafa_commodity) {
      setOmafaCommodity(sector.omafa_commodity);
    }
  }, [sector.id, sector.omafa_commodity]);

  // Loaded GeoJSON readiness flags
  const [mapReady, setMapReady] = useState<Record<string, boolean>>({});
  const [ontarioGeoFeatures, setOntarioGeoFeatures] = useState<any[]>(() => cachedOntarioGeoFeatures);

  const ensureMap = async (layer: 'provinces' | 'car' | 'cd' | 'ontario_cd', filterPrUid?: string) => {
    const regKey = filterPrUid ? `${layer}_${filterPrUid}` : layer;
    if (registeredMaps.has(regKey)) {
      if (layer === 'ontario_cd' && cachedOntarioGeoFeatures.length > 0 && ontarioGeoFeatures.length === 0) {
        setOntarioGeoFeatures(cachedOntarioGeoFeatures);
      }
      setMapReady((m) => ({ ...m, [regKey]: true }));
      return;
    }
    const gj = await apiGet<any>(`/api/geo/${layer}`);
    if (layer === 'ontario_cd') {
      cachedOntarioGeoFeatures = gj.features || [];
      setOntarioGeoFeatures(cachedOntarioGeoFeatures);
    }
    const filtered = filterPrUid
      ? {
          type: 'FeatureCollection',
          features: (gj.features || []).filter((f: any) => String(f.properties?.PRUID) === filterPrUid),
        }
      : gj;
    // Key ECharts region name by code for CAR/CD (avoids duplicate names across provinces) and by name for provinces
    const patched = {
      type: 'FeatureCollection',
      features: filtered.features.map((f: any) => ({
        ...f,
        properties: {
          ...f.properties,
          name: layer === 'provinces' ? f.properties.PRENAME : String(f.properties.code),
          displayName: f.properties.name,
        },
      })),
    };
    echarts.registerMap(regKey, patched as any);
    registeredMaps.add(regKey);
    setMapReady((m) => ({ ...m, [regKey]: true }));
  };

  useEffect(() => {
    if (mode !== 'provinces') return;
    const ctrl = new AbortController();
    ensureMap('provinces').catch(() => {});
    apiGet('/api/geography/provinces', { year, basis }, ctrl.signal)
      .then(setProvData)
      .catch((err) => {
        if (err?.name !== 'AbortError') console.error(err);
      });
    return () => ctrl.abort();
  }, [mode, year, basis]);

  const PROV_TO_UID: Record<string, string> = {
    NL: '10', PE: '11', NS: '12', NB: '13', QC: '24', ON: '35', MB: '46', SK: '47', AB: '48', BC: '59',
  };

  useEffect(() => {
    if (mode !== 'census') return;
    const ctrl = new AbortController();
    const layer = censusLevel === 'CAR' ? 'car' : 'cd';
    const prUid = censusProv !== 'CA' ? PROV_TO_UID[censusProv] : undefined;
    ensureMap(layer, prUid).catch(() => {});
    apiGet('/api/geography/subprovincial', { level: censusLevel, prov: censusProv }, ctrl.signal)
      .then((res: any) => {
        setCensusData(res);
        if (res?.regions?.length) {
          setSelectedCensusUid(res.regions[0].boundary_uid);
        }
      })
      .catch((err) => {
        if (err?.name !== 'AbortError') console.error(err);
      });
    return () => ctrl.abort();
  }, [mode, censusLevel, censusProv]);

  useEffect(() => {
    if (mode !== 'census' || !selectedCensusUid) return;
    const ctrl = new AbortController();
    apiGet('/api/geography/subprovincial/detail', { level: censusLevel, boundary_uid: selectedCensusUid }, ctrl.signal)
      .then(setCensusDetail)
      .catch((err) => {
        if (err?.name !== 'AbortError') console.error(err);
      });
    return () => ctrl.abort();
  }, [mode, censusLevel, selectedCensusUid]);

  useEffect(() => {
    if (mode !== 'ontario_omafa') return;
    const ctrl = new AbortController();
    ensureMap('ontario_cd').catch(() => {});
    apiGet(
      '/api/geography/ontario-counties',
      {
        year: Math.min(2025, Math.max(2011, year)),
        commodity: omafaCommodity,
        county: omafaCounty || undefined,
        basis,
      },
      ctrl.signal
    )
      .then((res: any) => {
        setOmafaData(res);
        if (!omafaCounty && res?.selected_county) setOmafaCounty(res.selected_county);
      })
      .catch((err) => {
        if (err?.name !== 'AbortError') console.error(err);
      });
    return () => ctrl.abort();
  }, [mode, year, omafaCommodity, omafaCounty, basis]);

  // 1. Provinces Choropleth Option
  const provMapOption = useMemo(() => {
    if (!mapReady['provinces'] || !provData?.provinces) return {};
    const rows = provData.provinces;
    const vals = rows.map((r: any) => r[provMetric]).filter((v: any) => v != null) as number[];
    const minV = Math.min(...vals, 0);
    const maxV = Math.max(...vals, 1);
    const isPct = provMetric === 'margin_pct' || provMetric === 'yoy_nci_pct';

    return {
      tooltip: {
        trigger: 'item',
        formatter: (p: any) => {
          const r = p.data?.meta;
          if (!r) return p.name;
          return `<div style="font-family:Roboto,sans-serif;font-size:12px;">
            <strong>${r.short_name}</strong> (${year})<br/>
            Net Cash Income: <strong>${formatCurrency(r.nci)}</strong> (${formatPercent(r.yoy_nci_pct, { signed: true })} YoY)<br/>
            Cash Receipts: ${formatCurrency(r.fcr)} · Margin: <strong>${formatPercent(r.margin_pct)}</strong><br/>
            Avg NOI / Farm: ${formatCurrency(r.avg_noi_per_farm)}<br/>
            Top Commodity: <strong>${r.top_commodity || '—'}</strong>
            <div style="font-size:10px;color:#64748B;margin-top:3px">Click province to set global focus</div>
          </div>`;
        },
      },
      visualMap: {
        min: minV,
        max: maxV,
        left: 14,
        bottom: 14,
        orient: 'horizontal',
        itemWidth: 12,
        itemHeight: 110,
        text: [isPct ? formatPercent(maxV) : formatCurrency(maxV), isPct ? formatPercent(minV) : formatCurrency(minV)],
        textStyle: { fontSize: 10.5, color: '#334B58' },
        inRange: { color: ['#EDE6DE', '#ECA842', '#DC4949', '#D7182A', '#334B58'] },
      },
      series: [
        {
          name: 'Provinces',
          type: 'map',
          map: 'provinces',
          roam: true,
          zoom: 1.15,
          aspectScale: 0.72,
          emphasis: {
            label: { show: true, color: '#1A242B', fontWeight: 'bold', fontSize: 11 },
            itemStyle: { areaColor: '#ECA842', borderColor: '#1A242B', borderWidth: 1.5 },
          },
          itemStyle: { borderColor: '#FFFFFF', borderWidth: 1, areaColor: '#EDE6DE' },
          data: rows.map((r: any) => ({
            name: r.statcan_name,
            value: r[provMetric],
            meta: r,
          })),
        },
      ],
    };
  }, [mapReady, provData, provMetric, year]);

  // 2. Census Sub-Provincial Choropleth Option
  const censusMapKey = `${censusLevel === 'CAR' ? 'car' : 'cd'}${censusProv !== 'CA' ? `_${PROV_TO_UID[censusProv]}` : ''}`;
  const censusMapOption = useMemo(() => {
    if (!mapReady[censusMapKey] || !censusData?.regions) return {};
    const rows = censusData.regions;
    const vals = rows.map((r: any) => r[censusMetric]).filter((v: any) => v != null) as number[];
    const minV = vals.length ? Math.min(...vals) : 0;
    const maxV = vals.length ? Math.max(...vals) : 1;
    const isPct = censusMetric === 'margin_pct';

    return {
      tooltip: {
        trigger: 'item',
        formatter: (p: any) => {
          const r = p.data?.meta;
          if (!r) return p.name;
          return `<div style="font-family:Roboto,sans-serif;font-size:12px;">
            <strong>${r.region_name}</strong> (${r.prov_code})<br/>
            Farms: ${formatCount(r.farms_reporting)}<br/>
            Operating Revenues: <strong>${formatCurrency(r.operating_revenues)}</strong><br/>
            Operating Expenses: ${formatCurrency(r.operating_expenses)}<br/>
            Implied NOI: <strong>${formatCurrency(r.implied_noi)}</strong> (${formatPercent(r.margin_pct)} margin)<br/>
            Dominant Type: <strong>${r.dominant_farm_type || '—'}</strong>
            <div style="font-size:10px;color:#64748B;margin-top:3px">Click region for township & farm-type breakdown</div>
          </div>`;
        },
      },
      visualMap: {
        min: minV,
        max: maxV,
        left: 14,
        bottom: 14,
        orient: 'horizontal',
        itemWidth: 12,
        itemHeight: 110,
        text: [isPct ? formatPercent(maxV) : formatCurrency(maxV), isPct ? formatPercent(minV) : formatCurrency(minV)],
        textStyle: { fontSize: 10.5, color: '#334B58' },
        inRange: { color: ['#F4EFE9', '#ECA842', '#DC4949', '#334B58'] },
      },
      series: [
        {
          name: 'Census Regions',
          type: 'map',
          map: censusMapKey,
          roam: true,
          zoom: 1.1,
          aspectScale: 0.78,
          emphasis: {
            label: { show: false },
            itemStyle: { areaColor: '#ECA842', borderColor: '#1A242B', borderWidth: 1.5 },
          },
          itemStyle: { borderColor: '#FFFFFF', borderWidth: 0.8, areaColor: '#EDE6DE' },
          data: rows.map((r: any) => ({
            name: String(r.boundary_uid),
            value: r[censusMetric],
            meta: r,
          })),
        },
      ],
    };
  }, [mapReady, censusMapKey, censusData, censusMetric]);

  // 3. OMAFA Ontario County Choropleth Option
  const omafaMapOption = useMemo(() => {
    if (!mapReady['ontario_cd'] || !omafaData?.counties || !ontarioGeoFeatures.length) return {};

    // Map OMAFA county rows to StatCan Ontario CDUIDs (handles Haldimand-Norfolk combined row gracefully)
    const omafaByKey = new Map<string, any>();
    for (const c of omafaData.counties) {
      const k = normalizeCountyKey(c.county);
      omafaByKey.set(k, c);
      if (k === 'haldimandnorfolk') {
        omafaByKey.set('haldimand', c);
        omafaByKey.set('norfolk', c);
      }
      if (k === 'stormontdundasandglengarry') omafaByKey.set('stormontdundasandglengarry', c);
    }

    const mapData = ontarioGeoFeatures.map((f: any) => {
      const uid = String(f.properties.code);
      const cdName = String(f.properties.CDNAME || f.properties.name || '');
      const k = normalizeCountyKey(cdName);
      let rec = omafaByKey.get(k);
      if (!rec) {
        for (const [ok, ov] of omafaByKey.entries()) {
          if (ok && (ok.includes(k) || k.includes(ok))) {
            rec = ov;
            break;
          }
        }
      }
      return {
        name: uid,
        value: rec?.current ?? null,
        meta: rec,
        cdName,
      };
    });

    const vals = mapData.map((d) => d.value).filter((v): v is number => v != null && v > 0);
    const maxV = vals.length ? Math.max(...vals) : 1;

    return {
      tooltip: {
        trigger: 'item',
        formatter: (p: any) => {
          const d = p.data;
          const r = d?.meta;
          if (!r) return `<strong>${d?.cdName || p.name}</strong>: No OMAFA estimate`;
          return `<div style="font-family:Roboto,sans-serif;font-size:12px;">
            <strong>${r.county}</strong> (${r.region} Ontario)<br/>
            ${omafaCommodity} (${omafaData.year}): <strong>${formatCurrency(r.current)}</strong><br/>
            Share of Ontario: ${formatPercent(r.share_pct)} · YoY: <strong style="color:${
            (r.diff || 0) >= 0 ? '#334B58' : '#D7182A'
          }">${formatPercent(r.pct_change, { signed: true })}</strong>
            <div style="font-size:10px;color:#64748B;margin-top:3px">Click county to inspect full commodity mix</div>
          </div>`;
        },
      },
      visualMap: {
        min: 0,
        max: maxV,
        left: 14,
        bottom: 14,
        orient: 'horizontal',
        itemWidth: 12,
        itemHeight: 110,
        text: [formatCurrency(maxV), '$0'],
        textStyle: { fontSize: 10.5, color: '#334B58' },
        inRange: { color: ['#F4EFE9', '#ECA842', '#DC4949', '#D7182A', '#334B58'] },
      },
      series: [
        {
          name: 'Ontario Counties',
          type: 'map',
          map: 'ontario_cd',
          roam: true,
          zoom: 1.55,
          center: [-81.0, 44.3],
          aspectScale: 0.78,
          emphasis: {
            label: { show: false },
            itemStyle: { areaColor: '#ECA842', borderColor: '#1A242B', borderWidth: 1.5 },
          },
          itemStyle: { borderColor: '#FFFFFF', borderWidth: 0.9, areaColor: '#EDE6DE' },
          data: mapData,
        },
      ],
    };
  }, [mapReady, omafaData, ontarioGeoFeatures, omafaCommodity]);

  const countyTrendOption = useMemo(() => {
    if (!omafaData?.county_history?.length) return {};
    return {
      grid: { left: 10, right: 16, top: 18, bottom: 24, containLabel: true },
      tooltip: {
        trigger: 'axis',
        formatter: (p: any) => `<strong>${p[0].axisValue}</strong>: ${formatCurrency(p[0].value)}`,
      },
      xAxis: { type: 'category', data: omafaData.county_history.map((h: any) => String(h.year)), axisLabel: { fontSize: 10, color: '#5B6B76' } },
      yAxis: {
        type: 'value',
        splitNumber: 3,
        splitLine: { lineStyle: { color: OFA_COLORS.gridline } },
        axisLabel: { fontSize: 10, color: '#5B6B76', formatter: (v: number) => formatCurrency(v) },
      },
      series: [
        {
          type: 'line',
          smooth: 0.15,
          lineStyle: { width: 2.5, color: OFA_COLORS.crimson },
          itemStyle: { color: OFA_COLORS.crimson },
          areaStyle: { color: 'rgba(215, 24, 42, 0.1)' },
          data: omafaData.county_history.map((h: any) => h.val),
        },
      ],
    };
  }, [omafaData]);

  return (
    <div className="space-y-6">
      {/* Mode Selector Bar */}
      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
            Spatial Farm Income Explorer · Official StatCan 2021 Cartographic Boundaries
          </div>
          <h2 className="mt-0.5 text-xl font-display font-extrabold text-[#1A242B]">
            National, Sub-Provincial Census & Ontario County Breakdowns
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          {[
            { id: 'provinces', label: 'All Provinces (Annual)' },
            { id: 'census', label: 'Sub-Provincial Census (CAR / CD / Townships)' },
            { id: 'ontario_omafa', label: 'Ontario Counties × Commodity (OMAFA)' },
          ].map((m) => (
            <button
              key={m.id}
              onClick={() => setMode(m.id as GeoMode)}
              className={`px-3.5 py-2 rounded-lg font-display font-bold transition-colors ${
                mode === m.id
                  ? 'bg-[#D7182A] text-white'
                  : 'bg-[#FAF8F5] text-[#334B58] border border-[#E2DBD2] hover:border-[#334B58]'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      {/* MODE 1: PROVINCES */}
      {mode === 'provinces' && provData && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
            <div className="xl:col-span-7 bg-white rounded-xl border border-[#E2DBD2] p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                <h3 className="font-display font-bold text-base text-[#1A242B]">
                  Canada Provincial Map ({year})
                </h3>
                <select
                  value={provMetric}
                  onChange={(e) => setProvMetric(e.target.value as any)}
                  className="px-2.5 py-1 text-xs rounded border border-[#E2DBD2] bg-[#FAF8F5] font-medium"
                >
                  <option value="nci">Net Cash Income</option>
                  <option value="fcr">Total Farm Cash Receipts</option>
                  <option value="margin_pct">Cash Operating Margin (%)</option>
                  <option value="yoy_nci_pct">YoY NCI Growth (%)</option>
                  <option value="avg_noi_per_farm">Average NOI per Farm (ATDP)</option>
                </select>
              </div>
              <EChart
                option={provMapOption}
                height={420}
                onChartClick={(p) => {
                  const code = p?.data?.meta?.geo_code;
                  if (code) onSelectGeo(code);
                }}
              />
            </div>

            <div className="xl:col-span-5 bg-white rounded-xl border border-[#E2DBD2] p-5">
              <h3 className="font-display font-bold text-base text-[#1A242B] mb-2">
                Provincial Leaderboard ({year})
              </h3>
              <p className="text-xs text-[#5B6B76] mb-3">
                Click any province to focus the entire dashboard on that province
              </p>
              <div className="overflow-x-auto border border-[#E2DBD2] rounded-lg">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#EDE6DE] text-[#334B58] font-display text-[11px]">
                    <tr>
                      <th className="py-2 px-2.5">Province</th>
                      <th className="py-2 px-2 text-right">NCI</th>
                      <th className="py-2 px-2 text-right">YoY %</th>
                      <th className="py-2 px-2 text-right">Margin</th>
                      <th className="py-2 px-2.5">Top Commodity</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EDE6DE] tabular-nums">
                    {provData.provinces.map((p: any) => (
                      <tr
                        key={p.geo_code}
                        onClick={() => onSelectGeo(p.geo_code)}
                        className={`cursor-pointer hover:bg-[#FAF8F5] ${
                          p.geo_code === geo ? 'bg-[#D7182A]/8 font-semibold' : ''
                        }`}
                      >
                        <td className="py-2 px-2.5 text-[#1A242B]">
                          {p.short_name}
                          <span className="ml-1 text-[10px] text-[#64748B]">
                            ({formatPercent(p.share_of_national_nci, { decimals: 0 })})
                          </span>
                        </td>
                        <td className="py-2 px-2 text-right font-bold text-[#334B58]">{formatCurrency(p.nci)}</td>
                        <td
                          className={`py-2 px-2 text-right font-semibold ${
                            (p.yoy_nci_pct || 0) >= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'
                          }`}
                        >
                          {formatPercent(p.yoy_nci_pct, { signed: true })}
                        </td>
                        <td className="py-2 px-2 text-right text-[#1A242B]">{formatPercent(p.margin_pct)}</td>
                        <td className="py-2 px-2.5 text-[#5B6B76] truncate max-w-[120px]">{p.top_commodity}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* MODE 2: CENSUS SUB-PROVINCIAL */}
      {mode === 'census' && (
        <div className="space-y-5">
          <div className="bg-white rounded-xl border border-[#E2DBD2] p-4 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-display font-bold text-[#334B58]">2021 Census of Agriculture:</span>
              <select
                value={censusProv}
                onChange={(e) => setCensusProv(e.target.value)}
                className="px-2.5 py-1.5 rounded border border-[#E2DBD2] bg-[#FAF8F5] font-medium"
              >
                <option value="CA">All Canada</option>
                <option value="ON">Ontario</option>
                <option value="QC">Quebec</option>
                <option value="AB">Alberta</option>
                <option value="SK">Saskatchewan</option>
                <option value="MB">Manitoba</option>
                <option value="BC">British Columbia</option>
                <option value="NB">New Brunswick</option>
                <option value="NS">Nova Scotia</option>
                <option value="PE">Prince Edward Island</option>
                <option value="NL">Newfoundland & Labrador</option>
              </select>
              <div className="inline-flex rounded border border-[#E2DBD2] overflow-hidden">
                <button
                  onClick={() => setCensusLevel('CAR')}
                  className={`px-3 py-1.5 font-medium ${
                    censusLevel === 'CAR' ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'
                  }`}
                >
                  Agricultural Regions (CAR)
                </button>
                <button
                  onClick={() => setCensusLevel('CD')}
                  className={`px-3 py-1.5 font-medium ${
                    censusLevel === 'CD' ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'
                  }`}
                >
                  Counties / Census Divisions (CD)
                </button>
              </div>
            </div>
            <select
              value={censusMetric}
              onChange={(e) => setCensusMetric(e.target.value as any)}
              className="px-2.5 py-1.5 rounded border border-[#E2DBD2] bg-[#FAF8F5] font-medium"
            >
              <option value="operating_revenues">Gross Operating Revenues</option>
              <option value="implied_noi">Implied Net Operating Income</option>
              <option value="margin_pct">Operating Margin (%)</option>
              <option value="avg_noi_per_farm">Average NOI per Farm</option>
            </select>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
            <div className="xl:col-span-7 bg-white rounded-xl border border-[#E2DBD2] p-5">
              <div className="flex items-baseline justify-between mb-1">
                <h3 className="font-display font-bold text-base text-[#1A242B]">
                  {censusLevel === 'CAR' ? 'Census Agricultural Regions' : 'Counties & Census Divisions'} —{' '}
                  {censusProv === 'CA' ? 'All Canada' : censusProv} (2021 Census)
                </h3>
                <span className="text-[11px] text-[#64748B]">
                  {censusData?.count || 0} regions · Scroll to zoom, drag to pan
                </span>
              </div>
              <EChart
                option={censusMapOption}
                height={430}
                onChartClick={(p) => {
                  const uid = p?.data?.meta?.boundary_uid;
                  if (uid) setSelectedCensusUid(uid);
                }}
              />
            </div>

            <div className="xl:col-span-5 bg-white rounded-xl border border-[#E2DBD2] p-5 flex flex-col">
              {censusDetail?.summary ? (
                <>
                  <div className="flex items-center gap-2 text-[#D7182A] text-[11px] font-display font-bold uppercase">
                    <MapPin className="w-3.5 h-3.5" /> Selected {censusLevel === 'CAR' ? 'Agricultural Region' : 'County / Division'}
                  </div>
                  <h3 className="font-display font-extrabold text-lg text-[#1A242B] mt-0.5">
                    {censusDetail.summary.full_name}
                  </h3>
                  <div className="grid grid-cols-2 gap-2.5 my-3 text-xs tabular-nums">
                    <div className="rounded bg-[#FAF8F5] p-2.5 border border-[#EDE6DE]">
                      <div className="text-[10px] text-[#64748B]">Operating Revenues</div>
                      <div className="font-display font-bold text-sm text-[#1A242B]">
                        {formatCurrency(censusDetail.summary.operating_revenues)}
                      </div>
                    </div>
                    <div className="rounded bg-[#FAF8F5] p-2.5 border border-[#EDE6DE]">
                      <div className="text-[10px] text-[#64748B]">Implied Net Operating Income</div>
                      <div className="font-display font-bold text-sm text-[#334B58]">
                        {formatCurrency(censusDetail.summary.implied_noi)} ({formatPercent(censusDetail.summary.margin_pct)})
                      </div>
                    </div>
                    <div className="rounded bg-[#FAF8F5] p-2.5 border border-[#EDE6DE]">
                      <div className="text-[10px] text-[#64748B]">Farms Reporting</div>
                      <div className="font-display font-bold text-sm text-[#1A242B]">
                        {formatCount(censusDetail.summary.farms_reporting)}
                      </div>
                    </div>
                    <div className="rounded bg-[#FAF8F5] p-2.5 border border-[#EDE6DE]">
                      <div className="text-[10px] text-[#64748B]">Avg NOI per Farm</div>
                      <div className="font-display font-bold text-sm text-[#334B58]">
                        {formatCurrency(censusDetail.summary.avg_noi_per_farm)}
                      </div>
                    </div>
                  </div>

                  {/* Dominant Farm Types */}
                  <div className="mt-1">
                    <h4 className="font-display font-bold text-xs uppercase text-[#334B58] mb-1.5">
                      Top Farm Types in Region (2021)
                    </h4>
                    <div className="space-y-1 max-h-[130px] overflow-y-auto pr-1 text-xs">
                      {censusDetail.farm_types.slice(0, 8).map((ft: any) => (
                        <div key={ft.farm_type} className="flex justify-between gap-2">
                          <span className="text-[#1A242B] truncate">{ft.farm_type}</span>
                          <span className="font-semibold tabular-nums text-[#334B58] shrink-0">
                            {formatCount(ft.farm_count)} farms
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Township / Municipality Drill-Down (CCS) */}
                  {censusDetail.municipalities?.length > 0 && (
                    <div className="mt-4 pt-3 border-t border-[#EDE6DE] flex-1">
                      <h4 className="font-display font-bold text-xs uppercase text-[#D7182A] mb-1.5">
                        Municipality / Township Breakdown ({censusDetail.municipalities.length} CCS Subdivisions)
                      </h4>
                      <div className="max-h-[160px] overflow-y-auto border border-[#E2DBD2] rounded">
                        <table className="w-full text-left text-[11px]">
                          <thead className="bg-[#EDE6DE] text-[#334B58] sticky top-0">
                            <tr>
                              <th className="py-1.5 px-2">Township / Municipality</th>
                              <th className="py-1.5 px-2 text-right">Revenues</th>
                              <th className="py-1.5 px-2 text-right">NOI</th>
                              <th className="py-1.5 px-2 text-right">Margin</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#EDE6DE] tabular-nums">
                            {censusDetail.municipalities.map((m: any) => (
                              <tr key={m.boundary_uid}>
                                <td className="py-1.5 px-2 font-medium text-[#1A242B]">{m.region_name}</td>
                                <td className="py-1.5 px-2 text-right">{formatCurrency(m.operating_revenues)}</td>
                                <td className="py-1.5 px-2 text-right font-semibold text-[#334B58]">
                                  {formatCurrency(m.implied_noi)}
                                </td>
                                <td className="py-1.5 px-2 text-right text-[#5B6B76]">{formatPercent(m.margin_pct)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <div className="py-12 text-center text-xs text-[#5B6B76]">Click any region on the map to inspect details</div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* MODE 3: OMAFA ONTARIO COUNTY × COMMODITY */}
      {mode === 'ontario_omafa' && omafaData && (
        <div className="space-y-5">
          <div className="bg-white rounded-xl border border-[#E2DBD2] p-4 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div>
              <span className="font-display font-bold text-[#334B58]">
                Ontario County × Commodity Cash Receipts (OMAFA · {omafaData.year})
              </span>
              <span className="ml-2 text-[#64748B]">
                48 Ontario counties & districts · June 2026 OMAFA vintage (adapted from StatCan)
              </span>
            </div>
            <div className="flex items-center gap-2">
              <select
                value={omafaCommodity}
                onChange={(e) => setOmafaCommodity(e.target.value)}
                className="px-3 py-1.5 rounded-lg border border-[#E2DBD2] bg-[#FAF8F5] font-medium text-[#1A242B]"
              >
                {omafaData.commodities.map((c: string) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
              <a
                href={exportCsvUrl('ontario_counties', 'ON', omafaData.year, basis)}
                className="px-3 py-1.5 rounded-lg font-medium border border-[#E2DBD2] text-[#334B58] hover:border-[#334B58] bg-white inline-flex items-center gap-1"
              >
                <Download className="w-3.5 h-3.5" /> CSV
              </a>
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
            <div className="xl:col-span-7 bg-white rounded-xl border border-[#E2DBD2] p-5">
              <h3 className="font-display font-bold text-base text-[#1A242B] mb-1">
                Ontario County Map — {omafaCommodity} ({omafaData.year})
              </h3>
              <p className="text-xs text-[#5B6B76] mb-2">
                Click any county to inspect its commodity portfolio and 15-year cash receipt trend
              </p>
              <EChart
                option={omafaMapOption}
                height={420}
                onChartClick={(p) => {
                  const cname = p?.data?.meta?.county;
                  if (cname) setOmafaCounty(cname);
                }}
              />
            </div>

            <div className="xl:col-span-5 bg-white rounded-xl border border-[#E2DBD2] p-5 space-y-4">
              <div>
                <div className="text-[10px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
                  Selected Ontario County
                </div>
                <h3 className="font-display font-extrabold text-lg text-[#1A242B]">
                  {omafaData.selected_county} ({omafaData.year})
                </h3>
              </div>

              <div>
                <h4 className="font-display font-bold text-xs uppercase text-[#334B58] mb-1">
                  15-Year Trend — {omafaCommodity}
                </h4>
                <EChart option={countyTrendOption} height={155} />
              </div>

              <div>
                <h4 className="font-display font-bold text-xs uppercase text-[#334B58] mb-1.5">
                  Top Commodities in {omafaData.selected_county} ({omafaData.year})
                </h4>
                <div className="max-h-[205px] overflow-y-auto border border-[#E2DBD2] rounded-lg divide-y divide-[#EDE6DE]">
                  {omafaData.county_breakdown.slice(0, 15).map((cb: any) => (
                    <div key={cb.commodity} className="px-3 py-1.5 flex items-center justify-between text-xs">
                      <span className="text-[#1A242B] font-medium truncate">{cb.commodity}</span>
                      <span className="font-bold tabular-nums text-[#334B58]">{formatCurrency(cb.current)}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Ranked Ontario Counties Table */}
          <div className="bg-white rounded-xl border border-[#E2DBD2] p-5">
            <h3 className="font-display font-bold text-base text-[#1A242B] mb-3">
              All Ontario Counties Ranked — {omafaCommodity} ({omafaData.year})
            </h3>
            <div className="overflow-x-auto max-h-[340px] overflow-y-auto border border-[#E2DBD2] rounded-lg">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#EDE6DE] text-[#334B58] font-display text-[11px] sticky top-0">
                  <tr>
                    <th className="py-2 px-3">County / District</th>
                    <th className="py-2 px-2">Region</th>
                    <th className="py-2 px-3 text-right">{omafaData.year - 1}</th>
                    <th className="py-2 px-3 text-right">{omafaData.year}</th>
                    <th className="py-2 px-3 text-right">YoY %</th>
                    <th className="py-2 px-3 text-right">Ontario Share</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EDE6DE] tabular-nums">
                  {omafaData.counties.map((c: any) => (
                    <tr
                      key={c.county}
                      onClick={() => setOmafaCounty(c.county)}
                      className={`cursor-pointer hover:bg-[#FAF8F5] ${
                        omafaData.selected_county === c.county ? 'bg-[#D7182A]/8 font-semibold' : ''
                      }`}
                    >
                      <td className="py-2 px-3 text-[#1A242B]">{c.county}</td>
                      <td className="py-2 px-2 text-[#5B6B76]">{c.region}</td>
                      <td className="py-2 px-3 text-right text-[#5B6B76]">{formatCurrency(c.prior)}</td>
                      <td className="py-2 px-3 text-right font-bold text-[#334B58]">{formatCurrency(c.current)}</td>
                      <td
                        className={`py-2 px-3 text-right font-semibold ${
                          (c.diff || 0) >= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'
                        }`}
                      >
                        {formatPercent(c.pct_change, { signed: true })}
                      </td>
                      <td className="py-2 px-3 text-right text-[#5B6B76]">{formatPercent(c.share_pct)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
