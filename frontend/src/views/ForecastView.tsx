import React, { useEffect, useMemo, useState } from 'react';
import * as echarts from 'echarts';
import {
  TrendingUp,
  SlidersHorizontal,
  Download,
  RotateCcw,
  ShieldCheck,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Activity,
  Globe2,
  Landmark,
  Flame,
  Info,
} from 'lucide-react';
import { DollarBasis } from '../types/api';
import { apiGet, apiPostJson } from '../utils/api';
import { EChart } from '../components/EChart';
import { KpiCard } from '../components/KpiCard';
import { MetricExplainer } from '../components/MetricExplainer';
import { OntarioEnterpriseStressPanel } from '../components/OntarioEnterpriseStressPanel';
import { formatCurrency, formatPercent, OFA_COLORS } from '../utils/format';
import { INCOME_AND_CORE_MEASURES } from '../utils/metricDefinitions';

interface Props {
  geo: string;
  geoName: string;
  basis: DollarBasis;
}

type MeasureKey = 'nci' | 'rni' | 'tni' | 'fcr' | 'opex';
type SliderGroup = 'rates_fx' | 'inputs' | 'prices_trade' | 'toggles';
type DrillTab = 'farm_types' | 'provinces' | 'counties';

interface ShockParamsState {
  horizon: 5 | 10;
  anchor_mode: 'prospective_2026' | 'historical_2025_counterfactual';
  shock_start_offset: 0 | 1;
  interest_rate_bps: number;
  bond_5y_bps: number | null;
  fertilizer_pct: number;
  fuel_pct: number;
  heating_fuel_pct: number;
  feed_pct: number;
  labour_pct: number;
  seed_pesticides_pct: number;
  repairs_custom_pct: number;
  grains_oilseeds_pct: number;
  cattle_pct: number;
  hogs_pct: number;
  horticulture_greenhouse_pct: number;
  dairy_pct: number;
  poultry_eggs_pct: number;
  us_export_tariff_pct: number;
  china_export_tariff_pct: number;
  canada_counter_tariff_pct: number;
  counter_tariff_remission_active: boolean;
  rate_path_mode: 'neutral_tp_blend' | 'spot_hold';
  targeted_section338_active: boolean;
  fx_usdcad_pct: number;
  enable_brm_stabilizers: boolean;
  enable_supply_managed_cop: boolean;
  enable_hotelling_response: boolean;
  enable_jorgenson_capex: boolean;
  agristability_trigger_pct: number;
  agristability_comp_rate_pct: number;
  agristability_cap_cad: number;
  agristability_fee_scales_with_trigger: boolean;
  agristability_reenrollment_mode: 'static' | 'short_run' | 'structural_upper';
  app_baseline_regime: 'ampa_statutory_100k' | 'temp_250k_2026';
  app_interest_free_limit_cad: number;
  app_canola_500k_carveout: boolean;
  policy_start_offset: 0 | 1;
}

const DEFAULT_SHOCKS: ShockParamsState = {
  horizon: 5,
  anchor_mode: 'prospective_2026',
  shock_start_offset: 1,
  interest_rate_bps: 0,
  bond_5y_bps: null,
  fertilizer_pct: 0,
  fuel_pct: 0,
  heating_fuel_pct: 0,
  feed_pct: 0,
  labour_pct: 0,
  seed_pesticides_pct: 0,
  repairs_custom_pct: 0,
  grains_oilseeds_pct: 0,
  cattle_pct: 0,
  hogs_pct: 0,
  horticulture_greenhouse_pct: 0,
  dairy_pct: 0,
  poultry_eggs_pct: 0,
  us_export_tariff_pct: 0,
  china_export_tariff_pct: 0,
  canada_counter_tariff_pct: 0,
  counter_tariff_remission_active: true,
  rate_path_mode: 'neutral_tp_blend',
  targeted_section338_active: false,
  fx_usdcad_pct: 0,
  enable_brm_stabilizers: true,
  enable_supply_managed_cop: true,
  enable_hotelling_response: true,
  enable_jorgenson_capex: true,
  agristability_trigger_pct: 70,
  agristability_comp_rate_pct: 80,
  agristability_cap_cad: 3000000,
  agristability_fee_scales_with_trigger: true,
  agristability_reenrollment_mode: 'short_run',
  app_baseline_regime: 'ampa_statutory_100k',
  app_interest_free_limit_cad: 100000,
  app_canola_500k_carveout: false,
  policy_start_offset: 1,
};

const MEASURE_LABELS: Record<MeasureKey, string> = {
  nci: 'Net Cash Income (NCI)',
  rni: 'Realized Net Income (RNI)',
  tni: 'Total Net Income (TNI)',
  fcr: 'Farm Cash Receipts (FCR)',
  opex: 'Operating Expenses (OpEx)',
};

export const ForecastView: React.FC<Props> = ({ geo, geoName, basis }) => {
  const [params, setParams] = useState<ShockParamsState>(DEFAULT_SHOCKS);
  const [activePresetId, setActivePresetId] = useState<string>('baseline_reset');
  const [sliderGroup, setSliderGroup] = useState<SliderGroup>('inputs');
  const [measure, setMeasure] = useState<MeasureKey>('nci');
  const [drillTab, setDrillTab] = useState<DrillTab>('farm_types');
  const [showMarkets, setShowMarkets] = useState<boolean>(true);
  const [showValidation, setShowValidation] = useState<boolean>(false);
  const [activePolicyExplainer, setActivePolicyExplainer] = useState<'none' | 'agristability_85' | 'app_350k'>('none');

  const [presets, setPresets] = useState<{ prospective: any[]; historical_counterfactuals: any[] }>({
    prospective: [],
    historical_counterfactuals: [],
  });
  const [markets, setMarkets] = useState<any>(null);
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiGet<any>('/api/forecast/presets').then(setPresets).catch(() => {});
    apiGet<any>('/api/forecast/markets').then(setMarkets).catch(() => {});
  }, []);

  // Keep drillTab valid when switching geo
  useEffect(() => {
    if (drillTab === 'provinces' && geo !== 'CA') setDrillTab('farm_types');
    if (drillTab === 'counties' && geo !== 'ON') setDrillTab('farm_types');
  }, [geo, drillTab]);

  // Debounced real-time simulation call (<40 ms server latency)
  useEffect(() => {
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      setLoading(true);
      apiPostJson<any>(
        '/api/forecast/simulate',
        {
          ...params,
          geo,
          basis,
          include_mc: true,
          n_sims: 1000,
        },
        ctrl.signal
      )
        .then((res) => {
          setData(res);
          setError(null);
        })
        .catch((err) => {
          if (err.name !== 'AbortError') setError(err.message);
        })
        .finally(() => setLoading(false));
    }, 140);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [geo, basis, params]);

  const updateParam = <K extends keyof ShockParamsState>(key: K, val: ShockParamsState[K]) => {
    setActivePresetId('custom');
    setParams((prev) => ({ ...prev, [key]: val }));
  };

  const applyPreset = (preset: any) => {
    setActivePresetId(preset.id);
    // Bug #4 Fix: Preserve active BRM Policy Reform toggles when switching shock presets so users
    // can test AgriStability 85% and APP $350k live across every market-shock scenario in 1 click!
    setParams((prev) => ({
      ...DEFAULT_SHOCKS,
      horizon: prev.horizon,
      agristability_trigger_pct: prev.agristability_trigger_pct,
      agristability_comp_rate_pct: prev.agristability_comp_rate_pct,
      agristability_cap_cad: prev.agristability_cap_cad,
      agristability_fee_scales_with_trigger: prev.agristability_fee_scales_with_trigger,
      agristability_reenrollment_mode: prev.agristability_reenrollment_mode,
      app_baseline_regime: prev.app_baseline_regime,
      app_interest_free_limit_cad: prev.app_interest_free_limit_cad,
      app_canola_500k_carveout: prev.app_canola_500k_carveout,
      policy_start_offset: prev.policy_start_offset,
      ...(preset.params || {}),
    }));
  };

  const resetPolicyOnly = () => {
    setParams((prev) => ({
      ...prev,
      agristability_trigger_pct: 70,
      agristability_comp_rate_pct: 80,
      agristability_cap_cad: 3000000,
      agristability_fee_scales_with_trigger: true,
      agristability_reenrollment_mode: 'short_run',
      app_baseline_regime: 'ampa_statutory_100k',
      app_interest_free_limit_cad: 100000,
      app_canola_500k_carveout: false,
      policy_start_offset: 1,
    }));
  };

  const resetAll = () => {
    setActivePresetId('baseline_reset');
    setParams((prev) => ({ ...DEFAULT_SHOCKS, horizon: prev.horizon }));
  };

  const isPolicyActiveUi =
    params.agristability_trigger_pct !== 70 ||
    params.agristability_comp_rate_pct !== 80 ||
    params.agristability_cap_cad > 3000000 ||
    (params.app_baseline_regime === 'ampa_statutory_100k'
      ? params.app_interest_free_limit_cad !== 100000 || params.app_canola_500k_carveout
      : params.app_interest_free_limit_cad !== 250000 || !params.app_canola_500k_carveout);

  const handleDownloadCsv = async () => {
    try {
      const resp = await fetch('/api/forecast/export/csv', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...params, geo, basis, include_mc: false }),
      });
      if (!resp.ok) return;
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `ofa_farm_income_forecast_${geo}_${params.horizon}yr_${basis}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      // Ignore cancel
    }
  };

  // =========================================================================
  // CHART 1: Historical + Baseline vs Shocked Fan & Trajectory (Custom SVG Polygon)
  // =========================================================================
  const trajectoryOption = useMemo<echarts.EChartsCoreOption>(() => {
    if (!data) return {};
    const hist = (data.historical || []).filter((r: any) => r.year >= 2018);
    const base = data.baseline_series || [];
    const shock = data.shocked_series || [];
    const mcS = data.mc_shocked || {};
    const isZero = Boolean(data.is_zero_shock);
    const isHistCf = data.anchor_mode === 'historical_2025_counterfactual';

    // Stitch unified year axis
    const histFiltered = isHistCf ? hist.filter((r: any) => r.year < 2025) : hist;
    const years = [
      ...histFiltered.map((r: any) => String(r.year)),
      ...base.map((r: any) => String(r.year)),
    ];
    const hLen = histFiltered.length;

    const histVals = [
      ...histFiltered.map((r: any) => r[measure]),
      ...base.map(() => null),
    ];
    const baseVals = [
      ...histFiltered.map((_: any, i: number) => (i === hLen - 1 ? histFiltered[i][measure] : null)),
      ...base.map((r: any) => r[measure]),
    ];
    const shockVals = [
      ...histFiltered.map((_: any, i: number) => (i === hLen - 1 ? histFiltered[i][measure] : null)),
      ...shock.map((r: any) => r[measure]),
    ];

    // Custom polygon points for P10–P90 and P25–P75 fan bands (handles positive & negative values cleanly!)
    const p1090Pts: Array<[number, number, number]> = [];
    const p2575Pts: Array<[number, number, number]> = [];
    base.forEach((r: any, idx: number) => {
      const m = mcS[String(r.year)]?.[measure] || mcS[r.year]?.[measure];
      if (m) {
        const xIdx = hLen + idx;
        p1090Pts.push([xIdx, m.p10, m.p90]);
        p2575Pts.push([xIdx, m.p25, m.p75]);
      }
    });

    // Compute exact y-axis bounds including P10–P90 Monte Carlo bands (prevents top/bottom polygon clipping!)
    const allNumeric: number[] = [];
    for (const v of [...histVals, ...baseVals, ...(isZero ? [] : shockVals)]) {
      if (typeof v === 'number' && Number.isFinite(v)) allNumeric.push(v);
    }
    for (const pt of p1090Pts) {
      if (Number.isFinite(pt[1])) allNumeric.push(pt[1]);
      if (Number.isFinite(pt[2])) allNumeric.push(pt[2]);
    }
    const rawMin = allNumeric.length ? Math.min(...allNumeric) : 0;
    const rawMax = allNumeric.length ? Math.max(...allNumeric) : 1;
    const span = Math.max(rawMax - rawMin, Math.abs(rawMax) * 0.15, 1);
    const yMinPad = rawMin >= 0 ? Math.max(0, rawMin - span * 0.08) : rawMin - span * 0.10;
    const yMaxPad = rawMax + span * 0.10;

    const buildBandSeries = (
      name: string,
      pts: Array<[number, number, number]>,
      fillColor: string,
      swatchColor: string
    ) => ({
      name,
      type: 'custom',
      silent: true,
      itemStyle: { color: swatchColor },
      z: 1,
      renderItem: (_params: any, api: any) => {
        if (_params.dataIndex !== 0 || pts.length < 2) return null;
        const upper = pts.map((p) => api.coord([p[0], p[2]]));
        const lower = [...pts].reverse().map((p) => api.coord([p[0], p[1]]));
        return {
          type: 'polygon',
          shape: { points: [...upper, ...lower] },
          style: { fill: fillColor },
        };
      },
      data: pts,
    });

    const isPurePolicy = Boolean(data.is_policy_reform_active && data.is_zero_market_shock);
    const activeLineColor = isPurePolicy ? '#2D6A4F' : OFA_COLORS.crimson;
    const activeLineName = isPurePolicy
      ? 'Policy Reform Trajectory'
      : data.is_policy_reform_active
      ? 'Shock + BRM Reform'
      : 'Shocked Trajectory';

    const series: any[] = [
      buildBandSeries(
        'P10–P90 Band',
        p1090Pts,
        isZero
          ? 'rgba(51, 75, 88, 0.11)'
          : isPurePolicy
          ? 'rgba(45, 106, 79, 0.10)'
          : 'rgba(215, 24, 42, 0.10)',
        isZero
          ? 'rgba(51, 75, 88, 0.28)'
          : isPurePolicy
          ? 'rgba(45, 106, 79, 0.30)'
          : 'rgba(215, 24, 42, 0.28)'
      ),
      buildBandSeries(
        'P25–P75 Core',
        p2575Pts,
        isZero
          ? 'rgba(51, 75, 88, 0.18)'
          : isPurePolicy
          ? 'rgba(45, 106, 79, 0.18)'
          : 'rgba(215, 24, 42, 0.17)',
        isZero
          ? 'rgba(51, 75, 88, 0.52)'
          : isPurePolicy
          ? 'rgba(45, 106, 79, 0.52)'
          : 'rgba(215, 24, 42, 0.50)'
      ),
      {
        name: 'StatCan Actual',
        type: 'line',
        data: histVals,
        symbol: 'circle',
        symbolSize: 6,
        lineStyle: { color: '#64748B', width: 2.5 },
        itemStyle: { color: '#64748B' },
        z: 4,
      },
      {
        name: 'Empirical Baseline',
        type: 'line',
        data: baseVals,
        symbol: 'circle',
        symbolSize: 6,
        lineStyle: { color: OFA_COLORS.bluewood, width: isZero ? 3 : 2.2, type: isZero ? 'solid' : 'dashed' },
        itemStyle: { color: OFA_COLORS.bluewood },
        z: 5,
      },
    ];

    if (!isZero) {
      series.push({
        name: activeLineName,
        type: 'line',
        data: shockVals,
        symbol: 'circle',
        symbolSize: 7,
        lineStyle: { color: activeLineColor, width: 3.2 },
        itemStyle: { color: activeLineColor },
        z: 6,
      });
    }

    // AAFC Pre-Shock National Benchmark diamond overlay (Canada NCI only)
    if (data.aafc_benchmark && measure === 'nci' && !isHistCf) {
      const idx26 = years.indexOf('2026');
      if (idx26 >= 0) {
        const aafcData = years.map((_, i) =>
          i === idx26 ? data.aafc_benchmark.nci_2026_cad * (basis === 'real' ? base[0].deflator_to_2025 : 1) : null
        );
        series.push({
          name: 'AAFC Pre-Shock (Dec 2025)',
          type: 'scatter',
          data: aafcData,
          symbol: 'diamond',
          symbolSize: 13,
          itemStyle: { color: OFA_COLORS.tulip, borderColor: '#1A242B', borderWidth: 1.5 },
          z: 8,
        });
      }
    }

    return {
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#FFFFFF',
        borderColor: '#E2DBD2',
        textStyle: { color: '#1A242B', fontSize: 12 },
        formatter: (items: any[]) => {
          if (!items?.length) return '';
          const yr = items[0].axisValue;
          const lines = [`<div style="font-weight:700;margin-bottom:4px">${yr} — ${MEASURE_LABELS[measure]}</div>`];
          for (const it of items) {
            if (it.seriesType === 'custom' || it.value === null || it.value === undefined) continue;
            lines.push(
              `<div style="display:flex;justify-content:space-between;gap:16px"><span>${it.marker}${it.seriesName}</span><strong>${formatCurrency(
                Number(it.value)
              )}</strong></div>`
            );
          }
          const m = mcS[yr]?.[measure] || mcS[Number(yr)]?.[measure];
          if (m) {
            lines.push(
              `<div style="margin-top:4px;padding-top:4px;border-top:1px solid #EDE6DE;font-size:11px;color:#5B6B76">MC P10–P90: ${formatCurrency(
                m.p10
              )} to ${formatCurrency(m.p90)}</div>`
            );
          }
          return lines.join('');
        },
      },
      legend: {
        bottom: 0,
        textStyle: { fontSize: 11, color: '#334B58' },
        itemWidth: 14,
        itemHeight: 8,
      },
      grid: { top: 20, left: 68, right: 24, bottom: 44 },
      xAxis: {
        type: 'category',
        data: years,
        axisLine: { lineStyle: { color: '#D8D0C5' } },
        axisLabel: { color: '#334B58', fontWeight: 600, fontSize: 11 },
      },
      yAxis: {
        type: 'value',
        min: yMinPad,
        max: yMaxPad,
        axisLabel: {
          color: '#5B6B76',
          fontSize: 11,
          formatter: (v: number) => formatCurrency(v),
        },
        splitLine: { lineStyle: { color: '#EFEAE3' } },
      },
      series,
    };
  }, [data, measure, basis]);

  // =========================================================================
  // CHART 2: 100%-Reconciled Shock Attribution Waterfall
  // =========================================================================
  const waterfallOption = useMemo<echarts.EChartsCoreOption>(() => {
    if (!data?.waterfall?.length) return {};
    // Keep start total, non-zero deltas, and end total
    const raw: any[] = data.waterfall;
    const minStep = Math.min(100_000, Math.max(100, Math.abs(Number(raw[0]?.value || 0)) * 0.0005));
    const steps = raw.filter(
      (s, i) => i === 0 || i === raw.length - 1 || Math.abs(Number(s.value || 0)) >= minStep
    );

    const shortWfLabel = (lbl: string) =>
      lbl
        .replace('Baseline NCI ', 'Base ')
        .replace('Shocked NCI ', 'End ')
        .replace('Commodity Price / Yield', 'Price / Yield')
        .replace('Export Tariffs (US / China)', 'Export Tariffs')
        .replace('FX Receipts (Structural ERPT)', 'FX Receipts')
        .replace('Supply-Managed COP', 'COP Offset')
        .replace('Input Costs (Net Hotelling)', 'Input Costs')
        .replace('Canada Counter-Tariffs', 'Counter-Tariffs')
        .replace('FX Imported Inputs', 'FX Inputs')
        .replace('Interest Rate Repricing', 'Interest')
        .replace('APP Interest-Free Relief', 'APP Relief')
        .replace('BRM Stabilizers (Lagged)', 'BRM Lagged')
        .replace('AgriStability Participation Fees', 'AgStab Fees');

    const labels = steps.map((s) => shortWfLabel(s.label));
    const bases: number[] = [];
    const barData: any[] = [];
    let running = 0;

    steps.forEach((s, idx) => {
      const val = Number(s.value || 0);
      if (idx === 0) {
        running = val;
        bases.push(0);
        barData.push({
          value: val,
          label: { position: 'top' },
          itemStyle: { color: OFA_COLORS.bluewood, borderRadius: [4, 4, 0, 0] },
        });
      } else if (idx === steps.length - 1) {
        bases.push(0);
        barData.push({
          value: val,
          label: { position: 'top' },
          itemStyle: {
            color: val < steps[0].value ? OFA_COLORS.crimson : OFA_COLORS.bluewood,
            borderRadius: [4, 4, 0, 0],
          },
        });
      } else {
        const start = running;
        const end = running + val;
        running = end;
        bases.push(Math.min(start, end));
        const isBrmOrCop = s.label.includes('BRM') || s.label.includes('COP');
        const color = isBrmOrCop
          ? OFA_COLORS.tulip
          : val >= 0
          ? '#2D6A4F'
          : OFA_COLORS.crimson;
        barData.push({
          value: Math.abs(val),
          rawDelta: val,
          label: { position: val < 0 ? 'bottom' : 'top', distance: 5 },
          itemStyle: { color, borderRadius: [3, 3, 3, 3] },
        });
      }
    });

    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (items: any[]) => {
          const bar = items.find((i) => i.seriesName === 'Impact');
          if (!bar) return '';
          const d = bar.data?.rawDelta !== undefined ? bar.data.rawDelta : bar.value;
          const isTot = bar.dataIndex === 0 || bar.dataIndex === steps.length - 1;
          return `<strong>${steps[bar.dataIndex]?.label || bar.name}</strong><br/>${formatCurrency(d, { signed: !isTot })}`;
        },
      },
      grid: { top: 34, left: 74, right: 20, bottom: 66, containLabel: true },
      xAxis: {
        type: 'category',
        data: labels,
        axisLabel: { color: '#334B58', fontSize: 10, interval: 0, rotate: steps.length > 5 ? 16 : 0 },
        axisLine: { lineStyle: { color: '#D8D0C5' } },
      },
      yAxis: {
        type: 'value',
        axisLabel: { color: '#5B6B76', fontSize: 11, formatter: (v: number) => formatCurrency(v) },
        splitLine: { lineStyle: { color: '#EFEAE3' } },
      },
      series: [
        {
          name: 'Base',
          type: 'bar',
          stack: 'wf',
          silent: true,
          itemStyle: { color: 'transparent' },
          data: bases,
        },
        {
          name: 'Impact',
          type: 'bar',
          stack: 'wf',
          barMaxWidth: 42,
          labelLayout: { hideOverlap: true },
          label: {
            show: true,
            fontSize: 10,
            fontWeight: 700,
            color: '#1A242B',
            formatter: (p: any) => {
              const d = p.data?.rawDelta !== undefined ? p.data.rawDelta : p.value;
              const isTot = p.dataIndex === 0 || p.dataIndex === steps.length - 1;
              return formatCurrency(d, { signed: !isTot });
            },
          },
          data: barData,
        },
      ],
    };
  }, [data]);

  // =========================================================================
  // CHART 3: Deterministic FFSC Solvency (DSCR) & Empirical P(DSCR < 1.10x)
  // =========================================================================
  const solvencyOption = useMemo<echarts.EChartsCoreOption>(() => {
    if (!data?.baseline_series?.length) return {};
    const yrs = data.baseline_series.map((r: any) => String(r.year));
    const dscrBase = data.baseline_series.map((r: any) => r.dscr);
    const dscrShock = data.shocked_series.map((r: any) => r.dscr);
    const probBase = data.baseline_series.map((r: any) => r.prob_dscr_below_110_pct ?? r.distress_pct);
    const probShock = data.shocked_series.map((r: any) => r.prob_dscr_below_110_pct ?? r.distress_pct);
    const isZero = Boolean(data.is_zero_shock);

    return {
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#FFFFFF',
        borderColor: '#E2DBD2',
        formatter: (items: any[]) => {
          if (!items?.length) return '';
          const idx = items[0].dataIndex;
          const yr = items[0].axisValue;
          const rowActive = (isZero ? data.baseline_series : data.shocked_series)?.[idx];
          const lines = items.map((it) => {
            const v = Number(it.value);
            const isPct = String(it.seriesName).includes('P(<1.10');
            const fmt = Number.isFinite(v) ? (isPct ? `${v.toFixed(1).replace(/\.0$/, '')}%` : `${v.toFixed(2)}x`) : '—';
            return `${it.marker}${it.seriesName}: <strong>${fmt}</strong>`;
          });
          if (rowActive) {
            lines.push(
              `<div style="margin-top:4px;padding-top:4px;border-top:1px solid #EDE6DE;font-size:11px;color:#334B58">FFSC Zone: <strong>${
                rowActive.solvency_zone || '—'
              }</strong> · DAR: <strong>${Number(rowActive.dar_pct || 0).toFixed(1)}%</strong> · FSF: <strong>${Number(
                rowActive.fsf_pct || 0
              ).toFixed(1)}%</strong>${
                rowActive.debt_to_nci != null ? ` · Debt/NCI: <strong>${Number(rowActive.debt_to_nci).toFixed(1)}x</strong>` : ''
              }</div>`
            );
          }
          return `<strong>${yr}</strong><br/>${lines.join('<br/>')}`;
        },
      },
      legend: { bottom: 2, itemGap: 10, textStyle: { fontSize: 10, color: '#334B58' } },
      grid: { top: 26, left: 52, right: 58, bottom: 68 },
      xAxis: {
        type: 'category',
        data: yrs,
        axisLabel: { color: '#334B58', fontWeight: 600, fontSize: 11 },
      },
      yAxis: [
        {
          type: 'value',
          name: 'DSCR (x)',
          nameTextStyle: { color: '#334B58', fontSize: 10 },
          axisLabel: { color: '#334B58', fontSize: 11, formatter: (v: number) => `${v.toFixed(1)}x` },
          splitLine: { lineStyle: { color: '#EFEAE3' } },
        },
        {
          type: 'value',
          name: 'P(DSCR < 1.1x)',
          min: 0,
          max: (val: { max: number }) => Math.min(100, Math.max(25, Math.ceil(val.max / 10) * 10)),
          nameTextStyle: { color: OFA_COLORS.crimson, fontSize: 10 },
          axisLabel: { color: OFA_COLORS.crimson, fontSize: 11, formatter: (v: number) => `${v}%` },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: 'Baseline DSCR',
          type: 'bar',
          yAxisIndex: 0,
          barMaxWidth: 24,
          itemStyle: { color: 'rgba(51, 75, 88, 0.35)', borderRadius: [3, 3, 0, 0] },
          data: dscrBase,
          markLine: {
            silent: true,
            symbol: 'none',
            lineStyle: { color: OFA_COLORS.tulip, type: 'dashed', width: 1.5 },
            label: {
              formatter: 'FFSC 1.1x Threshold',
              position: 'insideStartTop',
              fontSize: 10,
              fontWeight: 600,
              color: '#7A4B00',
              backgroundColor: 'rgba(255,255,255,0.85)',
              padding: [1, 4],
            },
            data: [{ yAxis: 1.1 }],
          },
        },
        ...(!isZero
          ? [
              {
                name: 'Shocked DSCR',
                type: 'bar',
                yAxisIndex: 0,
                barMaxWidth: 24,
                itemStyle: { color: OFA_COLORS.bluewood, borderRadius: [3, 3, 0, 0] },
                data: dscrShock,
              },
            ]
          : []),
        {
          name: 'Baseline P(<1.10x)',
          type: 'line',
          yAxisIndex: 1,
          lineStyle: { color: '#64748B', width: 2, type: 'dashed' },
          itemStyle: { color: '#64748B' },
          data: probBase,
        },
        ...(!isZero
          ? [
              {
                name: 'Shocked P(<1.10x)',
                type: 'line',
                yAxisIndex: 1,
                symbolSize: 7,
                lineStyle: { color: OFA_COLORS.crimson, width: 3 },
                itemStyle: { color: OFA_COLORS.crimson },
                data: probShock,
              },
            ]
          : []),
      ],
    };
  }, [data]);

  // =========================================================================
  // CHART 4: Drill-Down (14 Farm Types / 10 Provinces / Top Ontario Counties)
  // =========================================================================
  const drillChartOption = useMemo<echarts.EChartsCoreOption>(() => {
    if (!data) return {};
    const isZero = Boolean(data.is_zero_shock);

    // Monotonic ranking: highest baseline at top under zero shock; dominant-sign impact at top under shock
    const sortDrillRows = <T,>(items: T[], getVal: (item: T) => number): T[] => {
      if (isZero) {
        return [...items].sort((a, b) => getVal(a) - getVal(b));
      }
      const vals = items.map(getVal);
      const minVal = vals.length ? Math.min(...vals) : 0;
      const maxVal = vals.length ? Math.max(...vals) : 0;
      const positiveDominant = maxVal > 0 && Math.abs(maxVal) > Math.abs(minVal);
      return [...items].sort((a, b) =>
        positiveDominant ? getVal(a) - getVal(b) : getVal(b) - getVal(a)
      );
    };

    const buildDrillXAxis = (vals: number[]) => {
      const allZero = vals.length > 0 && vals.every((v) => Math.abs(v) < 0.5);
      return {
        type: 'value' as const,
        ...(allZero ? { min: -1000, max: 1000, interval: 1000 } : { splitNumber: 4 }),
        axisLabel: {
          color: '#5B6B76',
          fontSize: 10,
          hideOverlap: true,
          formatter: (v: number) => formatCurrency(v),
        },
        splitLine: { lineStyle: { color: '#EFEAE3' } },
      };
    };

    const formatSignedPp = (v: number | null | undefined): string => {
      if (v === null || v === undefined || Number.isNaN(v)) return '—';
      if (Math.abs(v) < 0.005) return '0 pp';
      return `${v > 0 ? '+' : ''}${Number(v.toFixed(2))} pp`;
    };

    const formatPctSafe = (v: number | null | undefined, signed = false): string => {
      if (v === null || v === undefined || Number.isNaN(v)) return '—';
      if (Math.abs(v) < 0.005) return '0%';
      return formatPercent(v, { signed, decimals: 2 });
    };

    if (drillTab === 'provinces' && data.provincial_comparison?.length) {
      const getProvVal = (r: any) => Number(isZero ? r.cum_nci_baseline : r.cum_nci_delta) || 0;
      const rows = sortDrillRows(data.provincial_comparison, getProvVal);
      const vals = rows.map(getProvVal);
      const horizonYrs = data.horizon || data.baseline_series?.length || 5;
      return {
        tooltip: {
          trigger: 'axis',
          axisPointer: { type: 'shadow' },
          formatter: (items: any[]) => {
            const it = items[0];
            if (!it) return '';
            const row = rows[it.dataIndex];
            if (!row) return '';
            if (isZero) {
              return `<strong>${row.geo_name}</strong><br/>Baseline ${horizonYrs}-Yr Cumulative NCI: <strong>${formatCurrency(
                row.cum_nci_baseline
              )}</strong><br/>FFSC Zone: <strong>${row.worst_solvency_zone || '—'}</strong> · Min DSCR: ${
                row.min_dscr_baseline != null ? `${Number(row.min_dscr_baseline).toFixed(2)}x` : '—'
              }<br/>Peak P(DSCR &lt; 1.10x): ${formatPctSafe(row.yr_peak_prob_dscr_below_110_pct ?? row.yr_peak_distress_pct)}`;
            }
            return `<strong>${row.geo_name}</strong><br/>Baseline ${horizonYrs}-Yr Cumulative NCI: ${formatCurrency(
              row.cum_nci_baseline
            )}<br/>${horizonYrs}-Yr Cumulative NCI Δ: <strong>${formatCurrency(row.cum_nci_delta, {
              signed: true,
            })}</strong><br/>FFSC Zone: <strong>${row.worst_solvency_zone || '—'}</strong> · Min DSCR: ${
              row.min_dscr_shocked != null ? `${Number(row.min_dscr_shocked).toFixed(2)}x` : '—'
            }<br/>Peak P(DSCR &lt; 1.10x): ${formatPctSafe(
              row.yr_peak_prob_dscr_below_110_pct ?? row.yr_peak_distress_pct
            )} (${formatSignedPp(row.yr_peak_prob_dscr_delta_pp ?? row.yr_peak_distress_delta_pp)})`;
          },
        },
        grid: { top: 12, left: 16, right: 72, bottom: 28, containLabel: true },
        xAxis: buildDrillXAxis(vals),
        yAxis: {
          type: 'category',
          data: rows.map((r: any) => r.geo_name),
          axisLabel: { color: '#1A242B', fontSize: 11, fontWeight: 600 },
        },
        series: [
          {
            type: 'bar',
            barMaxWidth: 20,
            data: rows.map((r: any) => {
              const val = getProvVal(r);
              return {
                value: val,
                itemStyle: {
                  color: isZero
                    ? OFA_COLORS.bluewood
                    : val < 0
                    ? OFA_COLORS.crimson
                    : OFA_COLORS.bluewood,
                  borderRadius: val < 0 ? [3, 0, 0, 3] : [0, 3, 3, 0],
                },
              };
            }),
            label: {
              show: true,
              position: 'right',
              fontSize: 10,
              fontWeight: 700,
              color: '#1A242B',
              formatter: (p: any) => formatCurrency(p.value, { signed: !isZero }),
            },
          },
        ],
      };
    }

    if (drillTab === 'counties' && data.ontario_county_impacts?.length) {
      // Select top 16 Ontario counties (by baseline FCR under zero shock, or largest |NCI impact| under shock),
      // then order monotonically by sign/magnitude for clean visual hierarchy
      const getCountyVal = (r: any) => Number(isZero ? r.baseline_fcr : r.nci_delta) || 0;
      const top16 = [...data.ontario_county_impacts]
        .sort((a: any, b: any) =>
          isZero ? b.baseline_fcr - a.baseline_fcr : Math.abs(b.nci_delta) - Math.abs(a.nci_delta)
        )
        .slice(0, 16);
      const top = sortDrillRows(top16, getCountyVal);
      const vals = top.map(getCountyVal);
      const shortCounty = (name: string) =>
        name
          .replace(' Regional Municipality', ' (Reg. Mun.)')
          .replace(' United Counties', ' (Utd. Cty.)')
          .replace('Stormont, Dundas and Glengarry Counties', 'Stormont-Dundas-Glengarry')
          .replace('Prescott and Russell (Utd. Cty.)', 'Prescott & Russell')
          .replace('Leeds and Grenville (Utd. Cty.)', 'Leeds & Grenville')
          .replace('Lennox and Addington County', 'Lennox & Addington')
          .replace('Chatham-Kent Division', 'Chatham-Kent')
          .replace(' County', '');

      return {
        tooltip: {
          trigger: 'axis',
          axisPointer: { type: 'shadow' },
          formatter: (items: any[]) => {
            const it = items[0];
            if (!it) return '';
            const row = top[it.dataIndex];
            if (!row) return '';
            const unpooled =
              row.goat_share_pct != null || row.grape_share_pct != null
                ? `<br/><span style="font-size:11px;color:#5B6B76">2021 Census Shares: Goats ${Number(
                    row.goat_share_pct || 0
                  ).toFixed(2)}% · Grapes ${Number(row.grape_share_pct || 0).toFixed(2)}%</span>`
                : '';
            if (isZero) {
              return `<strong>${row.county} (${row.region})</strong><br/>Baseline FCR: <strong>${formatCurrency(
                row.baseline_fcr
              )}</strong><br/>2021 Census Operating Ratio: ${formatPctSafe(row.census_operating_ratio_pct)}${unpooled}`;
            }
            return `<strong>${row.county} (${row.region})</strong><br/>2021 Census Operating Ratio: ${formatPctSafe(
              row.census_operating_ratio_pct
            )}<br/>Baseline FCR: ${formatCurrency(
              row.baseline_fcr
            )}<br/>Est. Net Cash Impact: <strong>${formatCurrency(row.nci_delta, { signed: true })}</strong> (${formatPctSafe(
              row.nci_delta_pct_of_fcr,
              true
            )} of FCR)${
              Math.abs(Number(row.brm_offset || 0)) >= 10_000
                ? `<br/>BRM Offset: ${formatCurrency(row.brm_offset, { signed: true })}`
                : ''
            }${
              Math.abs(Number(row.app_savings || 0)) >= 10_000
                ? `<br/>APP Interest Relief: ${formatCurrency(row.app_savings, { signed: true })}`
                : ''
            }${unpooled}`;
          },
        },
        grid: { top: 12, left: 16, right: 72, bottom: 28, containLabel: true },
        xAxis: buildDrillXAxis(vals),
        yAxis: {
          type: 'category',
          data: top.map((r: any) => shortCounty(r.county)),
          axisLabel: { color: '#1A242B', fontSize: 11, fontWeight: 600 },
        },
        series: [
          {
            type: 'bar',
            barMaxWidth: 18,
            data: top.map((r: any) => {
              const val = getCountyVal(r);
              return {
                value: val,
                itemStyle: {
                  color: isZero
                    ? OFA_COLORS.bluewood
                    : val < 0
                    ? OFA_COLORS.crimson
                    : OFA_COLORS.bluewood,
                  borderRadius: val < 0 ? [3, 0, 0, 3] : [0, 3, 3, 0],
                },
              };
            }),
            label: {
              show: true,
              position: 'right',
              fontSize: 10,
              fontWeight: 700,
              color: '#1A242B',
              formatter: (p: any) => formatCurrency(p.value, { signed: !isZero }),
            },
          },
        ],
      };
    }

    // Default: 14 ATDP Farm Types
    const getFtVal = (r: any) => Number(isZero ? r.baseline_noi : r.noi_delta) || 0;
    const fts = sortDrillRows(data.farm_type_impacts || [], getFtVal);
    const vals = fts.map(getFtVal);
    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (items: any[]) => {
          const it = items[0];
          if (!it) return '';
          const row = fts[it.dataIndex];
          if (!row) return '';
          if (isZero) {
            return `<strong>${row.farm_type}</strong><br/>Baseline NOI: <strong>${formatCurrency(
              row.baseline_noi
            )}</strong><br/>Baseline Revenue: ${formatCurrency(row.baseline_revenue)}`;
          }
          return `<strong>${row.farm_type}</strong><br/>Baseline NOI: ${formatCurrency(
            row.baseline_noi
          )}<br/>Shocked NOI Δ: <strong>${formatCurrency(row.noi_delta, { signed: true })}</strong> (${formatPctSafe(
            row.noi_delta_pct,
            true
          )})<br/>BRM Offset: ${formatCurrency(row.brm_offset, { signed: true })}${
            Math.abs(Number(row.app_savings || 0)) >= 10_000
              ? `<br/>APP Interest Relief: ${formatCurrency(row.app_savings, { signed: true })}`
              : ''
          }`;
        },
      },
      grid: { top: 12, left: 16, right: 72, bottom: 28, containLabel: true },
      xAxis: buildDrillXAxis(vals),
      yAxis: {
        type: 'category',
        data: fts.map((r: any) => r.farm_type),
        axisLabel: { color: '#1A242B', fontSize: 11, fontWeight: 600 },
      },
      series: [
        {
          type: 'bar',
          barMaxWidth: 20,
          data: fts.map((r: any) => {
            const val = getFtVal(r);
            return {
              value: val,
              itemStyle: {
                color: isZero
                  ? OFA_COLORS.bluewood
                  : r.noi_delta < 0
                  ? OFA_COLORS.crimson
                  : '#2D6A4F',
                borderRadius: val < 0 ? [3, 0, 0, 3] : [0, 3, 3, 0],
              },
            };
          }),
          label: {
            show: true,
            position: 'right',
            fontSize: 10,
            fontWeight: 700,
            color: '#1A242B',
            formatter: (p: any) => formatCurrency(p.value, { signed: !isZero }),
          },
        },
      ],
    };
  }, [data, drillTab]);

  const kpis = data?.kpis;
  const boc = data?.boc_latest || markets?.boc_rates || {};
  const agWage = data?.wages_context?.Agriculture;

  return (
    <div className="space-y-6">
      {/* Top Forecast Command Banner */}
      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 shadow-[0_1px_4px_rgba(26,36,43,0.04)] flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#D7182A]/10 text-[#D7182A] font-display font-bold text-[11px] uppercase tracking-wider">
              <TrendingUp className="w-3.5 h-3.5" />
              {geoName} · Empirical Forecast &amp; Shock Simulator
            </span>
            <span
              className={`px-2 py-0.5 rounded-full text-[10px] font-display font-bold uppercase ${
                params.anchor_mode === 'historical_2025_counterfactual'
                  ? 'bg-[#ECA842]/25 text-[#7A4B00]'
                  : 'bg-[#334B58]/10 text-[#334B58]'
              }`}
            >
              {params.anchor_mode === 'historical_2025_counterfactual'
                ? '2025 Historical Counterfactual Mode'
                : `2026 Nowcast + ${params.horizon}-Yr Prospective Horizon`}
            </span>
          </div>
          <h1 className="font-display font-extrabold text-xl text-[#1A242B]">
            {data?.is_zero_shock
              ? `${geoName} Farm Income Baseline: ${formatCurrency(kpis?.nowcast_2026_nci, { prose: true })} ${
                  params.anchor_mode === 'historical_2025_counterfactual' ? 'Net Cash Income in 2025' : 'Projected Net Cash Income in 2026'
                }`
              : data?.is_policy_reform_active && data?.is_zero_market_shock
              ? `${geoName} BRM Policy Reform (${params.horizon}-Yr Cumulative): ${formatCurrency(kpis?.cum_nci_delta, {
                  signed: true,
                  prose: true,
                })} Net Cash Income Impact`
              : `${geoName} ${data?.is_policy_reform_active ? 'Shock + BRM Reform' : 'Shock Simulation'} (${data?.focus_year}): ${formatCurrency(
                  kpis?.focus_year_nci_delta,
                  {
                    signed: true,
                    prose: true,
                  }
                )} Net Cash Income Impact`}
          </h1>
          <p className="text-xs text-[#5B6B76]">
            Powered by Cointegrated Bivariate VECM + DAR Baseline (
            {data?.validation?.multiyear_vecm_vs_legacy_oos?.by_geo?.CA?.h5?.nci_mape_reduction_pct != null
              ? `−${data.validation.multiyear_vecm_vs_legacy_oos.by_geo.CA.h5.nci_mape_reduction_pct.toFixed(0)}% 5-Yr NCI OOS Error`
              : 'Live OOS Backtested'}
            ), Provincial LOOCV-Ridge 2F ARDL Interest (R² ={' '}
            {data?.validation?.interest_2f_ardl_oos_mape?.CA_R2 != null
              ? data.validation.interest_2f_ardl_oos_mape.CA_R2.toFixed(3)
              : '—'}
            ), World Bank Fertilizer Bridge, 18-Sector Trade Engine, and 1,000-path Ledoit-Wolf Monte Carlo.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {/* 5-Year vs 10-Year Horizon Toggle */}
          <div className="inline-flex rounded-lg border border-[#E2DBD2] overflow-hidden bg-[#FAF8F5] text-xs">
            <button
              onClick={() => setParams((p) => ({ ...p, horizon: 5 }))}
              className={`px-3 py-1.5 font-display font-bold transition-colors ${
                params.horizon === 5 ? 'bg-[#334B58] text-white' : 'text-[#334B58] hover:bg-[#EDE6DE]/60'
              }`}
            >
              {params.anchor_mode === 'historical_2025_counterfactual' ? '5-Yr (2025–2029)' : '5-Yr (2026–2030)'}
            </button>
            <button
              onClick={() => setParams((p) => ({ ...p, horizon: 10 }))}
              className={`px-3 py-1.5 font-display font-bold transition-colors ${
                params.horizon === 10 ? 'bg-[#334B58] text-white' : 'text-[#334B58] hover:bg-[#EDE6DE]/60'
              }`}
            >
              {params.anchor_mode === 'historical_2025_counterfactual' ? '10-Yr (2025–2034)' : '10-Yr (2026–2035)'}
            </button>
          </div>

          <button
            onClick={resetAll}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#E2DBD2] bg-white text-[#334B58] text-xs font-display font-bold hover:bg-[#FAF8F5]"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset Shocks
          </button>

          <button
            onClick={handleDownloadCsv}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#334B58] text-white text-xs font-display font-bold hover:bg-[#22343E]"
          >
            <Download className="w-3.5 h-3.5 text-[#ECA842]" />
            Export CSV
          </button>
        </div>
      </div>

      {error && (
        <div className="bg-[#D7182A]/10 border border-[#D7182A]/30 rounded-lg px-4 py-3 text-xs text-[#D7182A]">
          Forecast engine error: {error}
        </div>
      )}

      {/* Executive KPI Strip */}
      {kpis && (
        <div className={`grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 transition-opacity ${loading ? 'opacity-70' : 'opacity-100'}`}>
          <KpiCard
            label={params.anchor_mode === 'historical_2025_counterfactual' ? '2025 Baseline Anchor NCI' : '2026 Empirical Nowcast NCI'}
            value={kpis.nowcast_2026_nci}
            accent="bluewood"
            subtitle={
              params.anchor_mode === 'historical_2025_counterfactual'
                ? data?.aafc_benchmark
                  ? `AAFC 2025 Benchmark: ${formatCurrency(data.aafc_benchmark.nci_2025_cad)}`
                  : `2025 RNI: ${formatCurrency(kpis.nowcast_2026_rni)}`
                : data?.aafc_benchmark
                ? `AAFC Pre-Shock (Dec 2025): ${formatCurrency(data.aafc_benchmark.nci_2026_cad)}`
                : `2026 RNI: ${formatCurrency(kpis.nowcast_2026_rni)}`
            }
          />
          <KpiCard
            label={`Shocked NCI (${data.focus_year})`}
            value={kpis.focus_year_nci_shocked}
            yoyDiff={data.is_zero_shock ? null : kpis.focus_year_nci_delta}
            yoyPct={data.is_zero_shock ? null : kpis.focus_year_nci_delta_pct}
            accent={data.is_zero_shock ? 'neutral' : 'crimson'}
            subtitle={data.is_zero_shock ? 'Adjust sliders or select a scenario preset' : `vs. ${formatCurrency(kpis.focus_year_nci_base)} baseline`}
          />
          <KpiCard
            label={`${params.horizon}-Year Cumulative NCI`}
            value={kpis.cum_nci_shocked}
            yoyDiff={data.is_zero_shock ? null : kpis.cum_nci_delta}
            accent="tulip"
            subtitle={`Cum. RNI Δ: ${formatCurrency(kpis.cum_rni_delta, { signed: true })}`}
          />
          <KpiCard
            label={`P(DSCR < 1.10x) (${data.focus_year})`}
            value={kpis.focus_prob_dscr_below_110_shocked_pct ?? kpis.focus_distress_shocked_pct}
            unit="percent"
            yoyDiff={data.is_zero_shock ? null : (kpis.focus_prob_dscr_below_110_delta_pp ?? kpis.focus_distress_delta_pp)}
            invertColors
            badge={
              kpis.focus_solvency_zone_shocked
                ? {
                    text: `FFSC ${kpis.focus_solvency_zone_shocked}`,
                    tone:
                      kpis.focus_solvency_zone_shocked === 'Vulnerable'
                        ? 'crimson'
                        : kpis.focus_solvency_zone_shocked === 'Caution'
                        ? 'tulip'
                        : 'bluewood',
                  }
                : undefined
            }
            accent={
              kpis.focus_solvency_zone_shocked === 'Vulnerable'
                ? 'crimson'
                : kpis.focus_solvency_zone_shocked === 'Caution'
                ? 'tulip'
                : 'bluewood'
            }
            subtitle={`DSCR ${kpis.focus_dscr_shocked.toFixed(2)}x (Base ${kpis.focus_dscr_base.toFixed(2)}x)${
              kpis.focus_dar_shocked_pct != null ? ` · DAR ${kpis.focus_dar_shocked_pct.toFixed(1)}%` : ''
            }`}
          />
        </div>
      )}

      {/* Live Official Macro Rates + Optional USD-Normalized CBOT/CME Futures Bar */}
      <div className="bg-white rounded-xl border border-[#E2DBD2] overflow-hidden">
        <button
          onClick={() => setShowMarkets((s) => !s)}
          className="w-full px-4 py-2.5 bg-[#FAF8F5] flex items-center justify-between text-xs font-display font-bold text-[#334B58] hover:bg-[#EDE6DE]/60"
        >
          <span className="inline-flex items-center gap-2">
            <Activity className="w-4 h-4 text-[#D7182A]" />
            Live Macro Anchors (Bank of Canada Valet, StatCan LFS Wages, World Bank Pink Sheet &amp; Optional CBOT/CME Futures)
          </span>
          {showMarkets ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </button>

        {showMarkets && (
          <div className="p-4 space-y-3 border-t border-[#EDE6DE]">
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs tabular-nums">
              {[
                {
                  lbl: 'BoC Policy Rate',
                  val: boc.V39079 ? `${boc.V39079.value.toFixed(2)}%` : '—',
                  sub: data?.rate_path_telemetry?.fad_lag_adjusted
                    ? 'Dec 9, 2026 FAD (+25 bps)'
                    : boc.V39079?.date || '',
                },
                {
                  lbl: 'Chartered Prime',
                  val: boc.V80691311 ? `${boc.V80691311.value.toFixed(2)}%` : '—',
                  sub: data?.rate_path_telemetry?.fad_lag_adjusted
                    ? 'Policy + 220 bps (Eff. Dec 10)'
                    : boc.V80691311?.date || '',
                },
                {
                  lbl: '5Y GoC Bond',
                  val: boc['BD.CDN.5YR.DQ.YLD'] ? `${boc['BD.CDN.5YR.DQ.YLD'].value.toFixed(2)}%` : '—',
                  sub: data?.rate_path_telemetry?.target_5y_steady_pct
                    ? `Steady ${data.rate_path_telemetry.target_5y_steady_pct.toFixed(2)}% · ${boc['BD.CDN.5YR.DQ.YLD']?.date || ''}`
                    : boc['BD.CDN.5YR.DQ.YLD']?.date || '',
                },
                { lbl: 'USD / CAD Spot', val: boc.FXUSDCAD ? boc.FXUSDCAD.value.toFixed(4) : '—', sub: boc.FXUSDCAD?.date || '' },
                {
                  lbl: `${geoName} Ag Wage`,
                  val: agWage ? `$${agWage.hourly_cad_2026.toFixed(2)}/hr` : '—',
                  sub: agWage?.yoy_pct != null ? `${agWage.yoy_pct >= 0 ? '+' : ''}${agWage.yoy_pct}% YoY (LFS)` : 'StatCan LFS',
                },
                ...(markets?.world_bank || [])
                  .filter((w: any) => w.commodity.includes('Urea'))
                  .slice(0, 1)
                  .map((w: any) => ({
                    lbl: 'World Urea (Pink Sheet)',
                    val: `$${Math.round(w.price_usd)}/t`,
                    sub: `${w.yoy_pct >= 0 ? '+' : ''}${w.yoy_pct}% YoY · ${w.ref_date.slice(0, 7)}`,
                  })),
              ].map((m) => (
                <div key={m.lbl} className="bg-[#FAF8F5] border border-[#EDE6DE] rounded-lg px-3 py-2">
                  <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">{m.lbl}</div>
                  <div className="text-sm font-display font-extrabold text-[#1A242B] mt-0.5">{m.val}</div>
                  <div className="text-[10px] text-[#64748B]">{m.sub}</div>
                </div>
              ))}
            </div>

            {markets?.futures?.length > 0 && (
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                  <span className="text-[10px] font-display font-bold uppercase tracking-wider text-[#5B6B76]">
                    Optional CBOT / CME / NYMEX Commodity Futures (USD-Normalized — USX Cents Automatically Converted)
                  </span>
                  <span className="text-[10px] text-[#64748B]">Source: Yahoo Finance Market Snapshot</span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2 text-[11px] tabular-nums">
                  {markets.futures.map((f: any) => (
                    <div key={f.symbol} className="border border-[#EDE6DE] rounded-md px-2.5 py-1.5 bg-white">
                      <div className="font-display font-bold text-[#334B58] truncate" title={f.name}>
                        {f.name
                          .replace(/CBOT |CME |NYMEX /g, '')
                          .replace('ULSD Diesel / Heating Oil', 'ULSD Diesel')
                          .replace(' Futures', '')}
                      </div>
                      <div className="font-display font-extrabold text-[#1A242B] mt-0.5">
                        ${Number(f.price_usd).toFixed(2)}{' '}
                        <span className="text-[10px] font-normal text-[#64748B]">{f.unit.replace('USD/', '/')}</span>
                      </div>
                      <div className={`text-[10px] font-semibold ${f.pct_change_1y >= 0 ? 'text-[#2D6A4F]' : 'text-[#D7182A]'}`}>
                        {f.pct_change_1y >= 0 ? '+' : ''}
                        {f.pct_change_1y}% 1Y
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Main Split Stage: Interactive Shock Controls (Left) + Core Charts (Right) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        {/* LEFT RAIL: Temporal-Safe Presets & Interactive Shock Sliders */}
        <aside className="xl:col-span-4 bg-white rounded-xl border border-[#E2DBD2] shadow-[0_1px_4px_rgba(26,36,43,0.04)] overflow-hidden">
          <div className="px-4 py-3 bg-[#334B58] text-white flex items-center justify-between">
            <div className="flex items-center gap-2 font-display font-bold text-sm">
              <SlidersHorizontal className="w-4 h-4 text-[#ECA842]" />
              Real-Time Shock &amp; Policy Controls
            </div>
            <span className="text-[10px] uppercase tracking-wider bg-white/15 px-2 py-0.5 rounded font-semibold">
              Live Sync
            </span>
          </div>

          <div className="p-4 space-y-4">
            {/* Persistent Quick BRM Policy Reform Controls (Layered Live Over Any Shock Preset!) */}
            <div className="rounded-lg border border-[#334B58]/25 bg-[#FAF8F5] p-3 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <ShieldCheck className="w-4 h-4 text-[#D7182A]" />
                  <span className="text-[11px] font-display font-bold uppercase tracking-wider text-[#1A242B]">
                    BRM Policy Reforms (2027+)
                  </span>
                </div>
                {isPolicyActiveUi ? (
                  <button
                    type="button"
                    onClick={resetPolicyOnly}
                    className="text-[10px] font-display font-bold text-[#D7182A] hover:underline"
                  >
                    Reset Policy
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => {
                      setActivePresetId('custom');
                      setParams((p) => ({
                        ...p,
                        agristability_trigger_pct: 85,
                        app_interest_free_limit_cad: 350000,
                      }));
                    }}
                    className="text-[10px] font-display font-bold px-2 py-0.5 rounded bg-[#D7182A]/10 text-[#D7182A] hover:bg-[#D7182A]/20"
                  >
                    Enable Both
                  </button>
                )}
              </div>

              {/* Quick Toggle 1: AgriStability Trigger 70% vs 85% */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-display font-bold text-[#334B58]">AgriStability Trigger</span>
                  <span className="text-[10px] text-[#5B6B76]">
                    {params.agristability_fee_scales_with_trigger ? 'Fees scale +21.4%' : 'Fee freeze'}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1 text-[11px]">
                  {[
                    { v: 70, lbl: '70% Current' },
                    { v: 85, lbl: '85% Restored' },
                  ].map((opt) => (
                    <button
                      key={opt.v}
                      type="button"
                      onClick={() => {
                        setActivePresetId('custom');
                        setParams((p) => ({ ...p, agristability_trigger_pct: opt.v }));
                      }}
                      className={`py-1.5 px-2 rounded-md border font-display font-bold transition-colors ${
                        params.agristability_trigger_pct === opt.v
                          ? opt.v === 85
                            ? 'bg-[#D7182A] text-white border-[#D7182A]'
                            : 'bg-[#334B58] text-white border-[#334B58]'
                          : 'bg-white text-[#334B58] border-[#D8D0C5] hover:bg-[#EDE6DE]/60'
                      }`}
                    >
                      {opt.lbl}
                    </button>
                  ))}
                </div>
              </div>

              {/* Quick Toggle 2: APP Interest-Free Limit */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-display font-bold text-[#334B58]">APP Interest-Free Limit</span>
                  <span className="text-[10px] text-[#5B6B76]">
                    vs. {params.app_baseline_regime === 'temp_250k_2026' ? '2026 $250k/$500k' : 'AMPA $100k'}
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-1 text-[11px]">
                  {[
                    { v: 100000, lbl: '$100k' },
                    { v: 250000, lbl: '$250k' },
                    { v: 350000, lbl: '$350k' },
                  ].map((opt) => (
                    <button
                      key={opt.v}
                      type="button"
                      onClick={() => {
                        setActivePresetId('custom');
                        setParams((p) => ({ ...p, app_interest_free_limit_cad: opt.v }));
                      }}
                      className={`py-1.5 px-1.5 rounded-md border font-display font-bold transition-colors ${
                        params.app_interest_free_limit_cad === opt.v
                          ? opt.v >= 350000
                            ? 'bg-[#D7182A] text-white border-[#D7182A]'
                            : 'bg-[#334B58] text-white border-[#334B58]'
                          : 'bg-white text-[#334B58] border-[#D8D0C5] hover:bg-[#EDE6DE]/60'
                      }`}
                    >
                      {opt.lbl}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex items-center justify-between pt-1 border-t border-[#EDE6DE] text-[10px] text-[#5B6B76]">
                <span>Stays active when switching shock presets</span>
                <button
                  type="button"
                  onClick={() => setSliderGroup('toggles')}
                  className="font-display font-bold text-[#334B58] hover:text-[#D7182A]"
                >
                  Tune rules →
                </button>
              </div>
            </div>

            {/* Temporal-Safe Scenario Presets */}
            <div className="space-y-2">
              <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#5B6B76]">
                Prospective Q4 2026 / 2027+ Scenarios
              </div>
              <div className="grid grid-cols-1 gap-1.5">
                {presets.prospective.map((p) => (
                  <button
                    key={p.id}
                    onClick={() => applyPreset(p)}
                    className={`text-left px-3 py-2 rounded-lg border transition-all text-xs ${
                      activePresetId === p.id
                        ? 'border-[#D7182A] bg-[#D7182A]/5 ring-1 ring-[#D7182A]/30'
                        : 'border-[#EDE6DE] bg-[#FAF8F5] hover:border-[#334B58]'
                    }`}
                  >
                    <div className="font-display font-bold text-[#1A242B] leading-snug">{p.title}</div>
                    <div className="text-[11px] text-[#5B6B76] mt-0.5 leading-snug">{p.subtitle}</div>
                  </button>
                ))}
              </div>

              {presets.historical_counterfactuals.length > 0 && (
                <div className="pt-2 border-t border-[#EDE6DE]">
                  <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#7A4B00] mb-1.5">
                    2025 Historical Counterfactual Benchmarks (Zero Double-Counting)
                  </div>
                  <div className="grid grid-cols-1 gap-1.5">
                    {presets.historical_counterfactuals.map((p) => (
                      <button
                        key={p.id}
                        onClick={() => applyPreset(p)}
                        className={`text-left px-3 py-2 rounded-lg border transition-all text-xs ${
                          activePresetId === p.id
                            ? 'border-[#ECA842] bg-[#ECA842]/15 ring-1 ring-[#ECA842]'
                            : 'border-[#EDE6DE] bg-[#FAF8F5] hover:border-[#ECA842]'
                        }`}
                      >
                        <div className="font-display font-bold text-[#1A242B] leading-snug">{p.title}</div>
                        <div className="text-[11px] text-[#5B6B76] mt-0.5 leading-snug">{p.subtitle}</div>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Granular Slider Tabs */}
            <div className="border-t border-[#EDE6DE] pt-3">
              <div className="grid grid-cols-4 gap-1 bg-[#FAF8F5] p-1 rounded-lg border border-[#EDE6DE] text-[11px] font-display font-bold">
                {[
                  { id: 'inputs', label: 'Inputs', icon: Flame },
                  { id: 'prices_trade', label: 'Prices/Tariffs', icon: Globe2 },
                  { id: 'rates_fx', label: 'Rates/FX', icon: Landmark },
                  { id: 'toggles', label: 'BRM/Policy', icon: ShieldCheck },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    onClick={() => setSliderGroup(tab.id as SliderGroup)}
                    className={`py-1.5 px-1 rounded-md transition-colors text-center ${
                      sliderGroup === tab.id ? 'bg-[#334B58] text-white' : 'text-[#334B58] hover:bg-[#EDE6DE]/70'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              <div className="mt-3 space-y-3">
                {sliderGroup === 'inputs' && (
                  <>
                    {[
                      { k: 'fertilizer_pct' as const, label: 'Fertilizer & Lime', min: -40, max: 100 },
                      { k: 'fuel_pct' as const, label: 'Machinery Fuel (Diesel)', min: -40, max: 100 },
                      { k: 'heating_fuel_pct' as const, label: 'Heating Fuel & Utilities', min: -40, max: 100 },
                      { k: 'feed_pct' as const, label: 'Commercial Feed', min: -40, max: 80 },
                      { k: 'labour_pct' as const, label: 'Hired Labour / Wages', min: -20, max: 50 },
                      { k: 'seed_pesticides_pct' as const, label: 'Seed & Pesticides', min: -30, max: 60 },
                      { k: 'repairs_custom_pct' as const, label: 'Repairs & Custom Work', min: -25, max: 60 },
                    ].map((s) => (
                      <div key={s.k} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="font-medium text-[#1A242B]">{s.label}</span>
                          <span
                            className={`font-display font-bold tabular-nums ${
                              params[s.k] > 0 ? 'text-[#D7182A]' : params[s.k] < 0 ? 'text-[#2D6A4F]' : 'text-[#64748B]'
                            }`}
                          >
                            {params[s.k] > 0 ? `+${params[s.k]}` : params[s.k]}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={s.min}
                          max={s.max}
                          step={1}
                          value={params[s.k]}
                          onChange={(e) => updateParam(s.k, Number(e.target.value))}
                          className="w-full accent-[#D7182A] h-1.5 cursor-pointer"
                        />
                      </div>
                    ))}
                  </>
                )}

                {sliderGroup === 'prices_trade' && (
                  <>
                    <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
                      Trade Policy &amp; Bilateral Tariffs
                    </div>
                    {[
                      { k: 'us_export_tariff_pct' as const, label: 'U.S. Export Tariff (Blanket)', min: 0, max: 50 },
                      { k: 'china_export_tariff_pct' as const, label: 'China Export Tariff (+New / -Relief)', min: -60, max: 100 },
                      { k: 'canada_counter_tariff_pct' as const, label: 'Canada Input Counter-Tariff', min: 0, max: 50 },
                    ].map((s) => (
                      <div key={s.k} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="font-medium text-[#1A242B]">{s.label}</span>
                          <span
                            className={`font-display font-bold tabular-nums ${
                              params[s.k] > 0 ? 'text-[#D7182A]' : params[s.k] < 0 ? 'text-[#2D6A4F]' : 'text-[#64748B]'
                            }`}
                          >
                            {params[s.k] > 0 ? `+${params[s.k]}` : params[s.k]}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={s.min}
                          max={s.max}
                          step={1}
                          value={params[s.k]}
                          onChange={(e) => updateParam(s.k, Number(e.target.value))}
                          className="w-full accent-[#D7182A] h-1.5 cursor-pointer"
                        />
                      </div>
                    ))}

                    <div className="space-y-1.5 bg-[#FAF8F5] border border-[#EDE6DE] rounded-lg p-2.5 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-display font-bold text-[11px] text-[#334B58]">
                          Counter-Tariff Sec. 3 Ag Remission (SOR/2026-235)
                        </span>
                      </div>
                      <div className="grid grid-cols-2 gap-1.5 text-[11px]">
                        <button
                          type="button"
                          onClick={() => updateParam('counter_tariff_remission_active', true)}
                          className={`px-2 py-1.5 rounded-md border font-display font-bold transition-colors ${
                            params.counter_tariff_remission_active
                              ? 'bg-[#334B58] text-white border-[#334B58]'
                              : 'bg-white text-[#334B58] border-[#D8D0C5] hover:bg-[#EDE6DE]/60'
                          }`}
                        >
                          Active (to Jun 2028)
                        </button>
                        <button
                          type="button"
                          onClick={() => updateParam('counter_tariff_remission_active', false)}
                          className={`px-2 py-1.5 rounded-md border font-display font-bold transition-colors ${
                            !params.counter_tariff_remission_active
                              ? 'bg-[#D7182A] text-white border-[#D7182A]'
                              : 'bg-white text-[#334B58] border-[#D8D0C5] hover:bg-[#EDE6DE]/60'
                          }`}
                        >
                          Expired (Jul 2028)
                        </button>
                      </div>
                      <p className="text-[10px] text-[#5B6B76] leading-snug">
                        0% surtax on fertilizer, seed, pesticides &amp; vet meds. Active waivers (25-0466C) shield OEM harvesting parts &amp; ag cartons/bags; steel fencing, barn repairs &amp; U.S. trailers (8716.39 CapEx) remain unremitted.
                      </p>
                    </div>

                    <label className="flex items-start gap-2 bg-[#FAF8F5] border border-[#EDE6DE] rounded-lg p-2.5 text-xs cursor-pointer">
                      <input
                        type="checkbox"
                        checked={params.targeted_section338_active}
                        onChange={(e) => updateParam('targeted_section338_active', e.target.checked)}
                        className="accent-[#D7182A] mt-0.5"
                      />
                      <span>
                        <strong className="text-[#1A242B]">Targeted 2026 U.S. Section 338 Proclamations (50%)</strong>
                        <span className="block text-[11px] text-[#5B6B76]">
                          Floriculture, Dairy blend, Goat dairy, Honey, Distillery corn &amp; Specialty grapes (live DuckDB bases).
                        </span>
                      </span>
                    </label>

                    <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76] pt-2 border-t border-[#EDE6DE]">
                      Commodity Farm-Gate Price / Yield Shocks
                    </div>
                    {[
                      { k: 'grains_oilseeds_pct' as const, label: 'Grains & Oilseeds', min: -40, max: 40 },
                      { k: 'cattle_pct' as const, label: 'Cattle & Calves', min: -40, max: 40 },
                      { k: 'hogs_pct' as const, label: 'Hogs & Pork', min: -40, max: 40 },
                      { k: 'horticulture_greenhouse_pct' as const, label: 'Horticulture & Greenhouse', min: -40, max: 40 },
                      { k: 'dairy_pct' as const, label: 'Dairy (Raw Milk)', min: -20, max: 25 },
                      { k: 'poultry_eggs_pct' as const, label: 'Poultry & Eggs', min: -20, max: 25 },
                    ].map((s) => (
                      <div key={s.k} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="font-medium text-[#1A242B]">{s.label}</span>
                          <span
                            className={`font-display font-bold tabular-nums ${
                              params[s.k] < 0 ? 'text-[#D7182A]' : params[s.k] > 0 ? 'text-[#2D6A4F]' : 'text-[#64748B]'
                            }`}
                          >
                            {params[s.k] > 0 ? `+${params[s.k]}` : params[s.k]}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={s.min}
                          max={s.max}
                          step={1}
                          value={params[s.k]}
                          onChange={(e) => updateParam(s.k, Number(e.target.value))}
                          className="w-full accent-[#D7182A] h-1.5 cursor-pointer"
                        />
                      </div>
                    ))}
                  </>
                )}

                {sliderGroup === 'rates_fx' && (
                  <>
                    <div className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className="font-medium text-[#1A242B]">
                          {params.bond_5y_bps === null ? 'Interest Rate Shock (Parallel Prime & 5Y)' : 'Prime / Policy Rate Shock'}
                        </span>
                        <span
                          className={`font-display font-bold tabular-nums ${
                            params.interest_rate_bps > 0 ? 'text-[#D7182A]' : params.interest_rate_bps < 0 ? 'text-[#334B58]' : 'text-[#64748B]'
                          }`}
                        >
                          {params.interest_rate_bps > 0 ? `+${params.interest_rate_bps}` : params.interest_rate_bps} bps
                        </span>
                      </div>
                      <input
                        type="range"
                        min={-300}
                        max={500}
                        step={25}
                        value={params.interest_rate_bps}
                        onChange={(e) => updateParam('interest_rate_bps', Number(e.target.value))}
                        className="w-full accent-[#D7182A] h-1.5 cursor-pointer"
                      />
                      <div className="text-[11px] text-[#5B6B76]">
                        Reprices farm debt via each province&apos;s own LOOCV-Ridge 2-factor ARDL impulse response (Prime + 5Y GoC Bond).
                      </div>
                    </div>

                    {/* Optional 5-Year GoC Bond Yield-Curve Twist (WP-B3) */}
                    <div className="space-y-1.5 bg-[#FAF8F5] border border-[#EDE6DE] rounded-lg p-2.5 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-display font-bold text-[11px] text-[#334B58]">
                          5-Year GoC Yield-Curve Twist
                        </span>
                        <div className="inline-flex rounded border border-[#D8D0C5] overflow-hidden text-[10px] font-display font-bold">
                          <button
                            type="button"
                            onClick={() => updateParam('bond_5y_bps', null)}
                            className={`px-2 py-0.5 ${
                              params.bond_5y_bps === null ? 'bg-[#334B58] text-white' : 'bg-white text-[#334B58]'
                            }`}
                          >
                            Parallel
                          </button>
                          <button
                            type="button"
                            onClick={() => updateParam('bond_5y_bps', params.interest_rate_bps)}
                            className={`px-2 py-0.5 ${
                              params.bond_5y_bps !== null ? 'bg-[#D7182A] text-white' : 'bg-white text-[#334B58]'
                            }`}
                          >
                            Custom 5Y
                          </button>
                        </div>
                      </div>
                      {params.bond_5y_bps !== null ? (
                        <div className="space-y-1">
                          <div className="flex justify-between text-[11px]">
                            <span className="text-[#5B6B76]">
                              5Y GoC Bond Shock (Spread vs Prime:{' '}
                              <strong>
                                {params.bond_5y_bps - params.interest_rate_bps >= 0 ? '+' : ''}
                                {params.bond_5y_bps - params.interest_rate_bps} bps
                              </strong>
                              )
                            </span>
                            <span className="font-display font-bold tabular-nums text-[#334B58]">
                              {params.bond_5y_bps > 0 ? `+${params.bond_5y_bps}` : params.bond_5y_bps} bps
                            </span>
                          </div>
                          <input
                            type="range"
                            min={-300}
                            max={500}
                            step={25}
                            value={params.bond_5y_bps}
                            onChange={(e) => updateParam('bond_5y_bps', Number(e.target.value))}
                            className="w-full accent-[#334B58] h-1.5 cursor-pointer"
                          />
                        </div>
                      ) : (
                        <div className="text-[10px] text-[#5B6B76] leading-snug">
                          Locked parallel with Prime. Switch to <strong>Custom 5Y</strong> to model steepener or flattener mortgage shocks independently.
                        </div>
                      )}
                    </div>

                    <div className="space-y-1 pt-2 border-t border-[#EDE6DE]">
                      <div className="flex justify-between text-xs">
                        <span className="font-medium text-[#1A242B]">Structural USD/CAD FX (+% = Weaker CAD)</span>
                        <span className="font-display font-bold tabular-nums text-[#334B58]">
                          {params.fx_usdcad_pct > 0 ? `+${params.fx_usdcad_pct}` : params.fx_usdcad_pct}%
                        </span>
                      </div>
                      <input
                        type="range"
                        min={-20}
                        max={25}
                        step={1}
                        value={params.fx_usdcad_pct}
                        onChange={(e) => updateParam('fx_usdcad_pct', Number(e.target.value))}
                        className="w-full accent-[#334B58] h-1.5 cursor-pointer"
                      />
                      <div className="text-[11px] text-[#7A4B00] bg-[#ECA842]/15 rounded px-2.5 py-1.5">
                        <strong>Conditional ERPT Basis:</strong> USD-controlled CAD/USD ERPT on tradable inputs (Mach Fuel +0.85, Fert +0.88/+0.95, Feed +0.64/+0.83) paired with direct Law-of-One-Price FX pass-through on exchange-priced bulk exports (grains, oilseeds, cattle, hogs) and 0.70 border ERPT on contract horticulture.
                      </div>
                    </div>

                    <div className="space-y-1.5 pt-2 border-t border-[#EDE6DE]">
                      <div className="text-[11px] font-display font-bold uppercase text-[#5B6B76]">5Y GoC Rate Baseline Path</div>
                      <div className="grid grid-cols-2 gap-1.5 text-xs">
                        <button
                          type="button"
                          onClick={() => updateParam('rate_path_mode', 'neutral_tp_blend')}
                          className={`px-2 py-1.5 rounded-lg border font-display font-bold text-[11px] ${
                            params.rate_path_mode === 'neutral_tp_blend'
                              ? 'bg-[#334B58] text-white border-[#334B58]'
                              : 'bg-[#FAF8F5] text-[#334B58] border-[#EDE6DE]'
                          }`}
                        >
                          Neutral + TP Forward
                        </button>
                        <button
                          type="button"
                          onClick={() => updateParam('rate_path_mode', 'spot_hold')}
                          className={`px-2 py-1.5 rounded-lg border font-display font-bold text-[11px] ${
                            params.rate_path_mode === 'spot_hold'
                              ? 'bg-[#334B58] text-white border-[#334B58]'
                              : 'bg-[#FAF8F5] text-[#334B58] border-[#EDE6DE]'
                          }`}
                        >
                          Random-Walk Spot Hold
                        </button>
                      </div>
                      <div className="text-[10px] text-[#5B6B76] leading-snug">
                        Anchored to Dec 9, 2026 BoC Policy (2.75%), decoupled Prime (Policy + 220 bps = 4.95%), BoC Oct 2026 MPR CPI (2.9% / 3.1% / 2.2% → 2.0%) &amp; KLEMS productivity steady-state shrinkage (Yrs 4–10).
                      </div>
                    </div>

                    <div className="space-y-1.5 pt-2 border-t border-[#EDE6DE]">
                      <div className="text-[11px] font-display font-bold uppercase text-[#5B6B76]">Shock Start Timing</div>
                      <div className="grid grid-cols-2 gap-1.5 text-xs">
                        <button
                          onClick={() => updateParam('shock_start_offset', 1)}
                          className={`px-2.5 py-1.5 rounded-lg border font-display font-bold ${
                            params.shock_start_offset === 1
                              ? 'bg-[#334B58] text-white border-[#334B58]'
                              : 'bg-[#FAF8F5] text-[#334B58] border-[#EDE6DE]'
                          }`}
                        >
                          2027+ Prospective
                        </button>
                        <button
                          onClick={() => updateParam('shock_start_offset', 0)}
                          className={`px-2.5 py-1.5 rounded-lg border font-display font-bold ${
                            params.shock_start_offset === 0
                              ? 'bg-[#334B58] text-white border-[#334B58]'
                              : 'bg-[#FAF8F5] text-[#334B58] border-[#EDE6DE]'
                          }`}
                        >
                          Immediate (Year 1)
                        </button>
                      </div>
                    </div>
                  </>
                )}

                {sliderGroup === 'toggles' && (
                  <div className="space-y-3 text-xs">
                    {/* Detailed AgriStability Reform Parameters */}
                    <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded-lg p-3 space-y-2.5">
                      <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#334B58]">
                        AgriStability Statutory Design
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <div className="text-[10px] font-display font-bold text-[#5B6B76] mb-1">Comp. Rate (WTO 70% Cap)</div>
                          <div className="grid grid-cols-2 gap-1 text-[11px]">
                            {[
                              { v: 80, lbl: '80% SCAP' },
                              { v: 90, lbl: '90% Temp' },
                            ].map((opt) => (
                              <button
                                key={opt.v}
                                type="button"
                                onClick={() => {
                                  setActivePresetId('custom');
                                  setParams((p) => ({ ...p, agristability_comp_rate_pct: opt.v }));
                                }}
                                className={`py-1 px-1.5 rounded border font-display font-bold ${
                                  params.agristability_comp_rate_pct === opt.v
                                    ? 'bg-[#334B58] text-white border-[#334B58]'
                                    : 'bg-white text-[#334B58] border-[#D8D0C5]'
                                }`}
                              >
                                {opt.lbl}
                              </button>
                            ))}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] font-display font-bold text-[#5B6B76] mb-1">Per-Farm Cap</div>
                          <div className="grid grid-cols-2 gap-1 text-[11px]">
                            {[
                              { v: 3000000, lbl: '$3M' },
                              { v: 6000000, lbl: '$6M' },
                            ].map((opt) => (
                              <button
                                key={opt.v}
                                type="button"
                                onClick={() => {
                                  setActivePresetId('custom');
                                  setParams((p) => ({ ...p, agristability_cap_cad: opt.v }));
                                }}
                                className={`py-1 px-1.5 rounded border font-display font-bold ${
                                  params.agristability_cap_cad === opt.v
                                    ? 'bg-[#334B58] text-white border-[#334B58]'
                                    : 'bg-white text-[#334B58] border-[#D8D0C5]'
                                }`}
                              >
                                {opt.lbl}
                              </button>
                            ))}
                          </div>
                        </div>
                      </div>

                      <div>
                        <div className="text-[10px] font-display font-bold text-[#5B6B76] mb-1">
                          Participation Fee Rule (0.45% × Coverage% × CRM)
                        </div>
                        <div className="grid grid-cols-2 gap-1 text-[11px]">
                          <button
                            type="button"
                            onClick={() => setParams((p) => ({ ...p, agristability_fee_scales_with_trigger: true }))}
                            className={`py-1 px-2 rounded border font-display font-bold ${
                              params.agristability_fee_scales_with_trigger
                                ? 'bg-[#334B58] text-white border-[#334B58]'
                                : 'bg-white text-[#334B58] border-[#D8D0C5]'
                            }`}
                          >
                            Statutory Scale (+21.4%)
                          </button>
                          <button
                            type="button"
                            onClick={() => setParams((p) => ({ ...p, agristability_fee_scales_with_trigger: false }))}
                            className={`py-1 px-2 rounded border font-display font-bold ${
                              !params.agristability_fee_scales_with_trigger
                                ? 'bg-[#ECA842] text-[#1A242B] border-[#ECA842]'
                                : 'bg-white text-[#334B58] border-[#D8D0C5]'
                            }`}
                          >
                            Gov. Fee Freeze
                          </button>
                        </div>
                      </div>

                      <div>
                        <div className="text-[10px] font-display font-bold text-[#5B6B76] mb-1">
                          Dynamic Re-Enrollment Sensitivity Bound
                        </div>
                        <div className="grid grid-cols-3 gap-1 text-[10px]">
                          {[
                            { v: 'static' as const, lbl: 'Static (0%)' },
                            { v: 'short_run' as const, lbl: 'Short-Run (+6%)' },
                            { v: 'structural_upper' as const, lbl: 'Upper (+15%)' },
                          ].map((opt) => (
                            <button
                              key={opt.v}
                              type="button"
                              onClick={() => setParams((p) => ({ ...p, agristability_reenrollment_mode: opt.v }))}
                              className={`py-1 px-1 rounded border font-display font-bold ${
                                params.agristability_reenrollment_mode === opt.v
                                  ? 'bg-[#334B58] text-white border-[#334B58]'
                                  : 'bg-white text-[#334B58] border-[#D8D0C5]'
                              }`}
                            >
                              {opt.lbl}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>

                    {/* Detailed APP Counterfactual & Options */}
                    <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded-lg p-3 space-y-2.5">
                      <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#334B58]">
                        APP Counterfactual &amp; Carve-Out
                      </div>
                      <div>
                        <div className="text-[10px] font-display font-bold text-[#5B6B76] mb-1">
                          2027+ Counterfactual Baseline
                        </div>
                        <div className="grid grid-cols-2 gap-1 text-[10px]">
                          <button
                            type="button"
                            onClick={() => setParams((p) => ({ ...p, app_baseline_regime: 'ampa_statutory_100k' }))}
                            className={`py-1.5 px-1.5 rounded border font-display font-bold ${
                              params.app_baseline_regime === 'ampa_statutory_100k'
                                ? 'bg-[#334B58] text-white border-[#334B58]'
                                : 'bg-white text-[#334B58] border-[#D8D0C5]'
                            }`}
                          >
                            2027+ AMPA $100k
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              setParams((p) => ({
                                ...p,
                                app_baseline_regime: 'temp_250k_2026',
                                app_interest_free_limit_cad:
                                  p.app_interest_free_limit_cad === 100000 ? 350000 : p.app_interest_free_limit_cad,
                              }))
                            }
                            className={`py-1.5 px-1.5 rounded border font-display font-bold ${
                              params.app_baseline_regime === 'temp_250k_2026'
                                ? 'bg-[#334B58] text-white border-[#334B58]'
                                : 'bg-white text-[#334B58] border-[#D8D0C5]'
                            }`}
                          >
                            2026 Temp ($250k/$500k)
                          </button>
                        </div>
                      </div>
                      <label className="flex items-start gap-2 cursor-pointer text-[11px]">
                        <input
                          type="checkbox"
                          checked={params.app_canola_500k_carveout}
                          onChange={(e) => setParams((p) => ({ ...p, app_canola_500k_carveout: e.target.checked }))}
                          className="accent-[#D7182A] mt-0.5"
                        />
                        <span className="text-[#334B58]">
                          <strong>Retain $500k Canola Carve-Out</strong> (SOR/2025-188; Prairie canola headroom)
                        </span>
                      </label>
                    </div>

                    {[
                      {
                        k: 'enable_brm_stabilizers' as const,
                        title: 'Statutory BRM Stabilizers (AgriStability + ON RMP / QC ASRA)',
                        desc: '5-yr Olympic Production Margins (ex-Cannabis), exact CRA RC4060 allowability, empirical cash lag, and ON/QC coordination.',
                      },
                      {
                        k: 'enable_supply_managed_cop' as const,
                        title: 'Supply-Managed COP Formula Pass-Through',
                        desc: 'Passes eligible cost shifts into farm-gate milk (20% Yr-1 / 43.3% LR) and poultry/eggs (79% Yr-1 / 90% LR).',
                      },
                      {
                        k: 'enable_hotelling_response' as const,
                        title: 'Hotelling Input-Volume Moderation',
                        desc: 'Producers reduce discretionary fertilizer, feed, and fuel application volumes following steep input spikes.',
                      },
                      {
                        k: 'enable_jorgenson_capex' as const,
                        title: 'Jorgenson CapEx & Depreciation Sensitivity',
                        desc: 'Higher interest rates slow machinery/building replacement CapEx and multi-year depreciation growth.',
                      },
                    ].map((tg) => (
                      <label
                        key={tg.k}
                        className="flex items-start gap-2.5 bg-[#FAF8F5] border border-[#EDE6DE] rounded-lg p-2.5 cursor-pointer"
                      >
                        <input
                          type="checkbox"
                          checked={params[tg.k]}
                          onChange={(e) => updateParam(tg.k, e.target.checked)}
                          className="accent-[#D7182A] mt-0.5"
                        />
                        <span>
                          <strong className="text-[#1A242B] block">{tg.title}</strong>
                          <span className="text-[11px] text-[#5B6B76]">{tg.desc}</span>
                        </span>
                      </label>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        </aside>

        {/* RIGHT STAGE: Core Forecast Visual Suite */}
        <div className="xl:col-span-8 space-y-5">
          {/* Policy x Market-Shock 4-Way Interaction & Federal/Provincial Fiscal Cost Card */}
          {data?.policy_interaction_summary && data?.fiscal_cost_summary && (() => {
            const pi = data.policy_interaction_summary;
            const fc = data.fiscal_cost_summary;
            const cum = pi.cumulative_cash;
            const foc = pi.focus_year_cash;
            const af = fc.annual_focus;
            const hasShock = Boolean(pi.has_market_shock);
            const activeTags: string[] = [];
            if (pi.active_reforms.agristability_trigger_pct > 70) {
              activeTags.push(`AgriStability ${pi.active_reforms.agristability_trigger_pct}%`);
            }
            if (pi.active_reforms.agristability_comp_rate_pct > 80) {
              activeTags.push(`${pi.active_reforms.agristability_comp_rate_pct}% Comp`);
            }
            if (pi.active_reforms.agristability_cap_cad > 3000000) {
              activeTags.push('$6M Cap');
            }
            if (
              (pi.active_reforms.app_baseline_regime === 'ampa_statutory_100k' &&
                pi.active_reforms.app_interest_free_limit_cad > 100000) ||
              (pi.active_reforms.app_baseline_regime === 'temp_250k_2026' &&
                (pi.active_reforms.app_interest_free_limit_cad !== 250000 || !pi.active_reforms.app_canola_500k_carveout))
            ) {
              activeTags.push(`APP $${Math.round(pi.active_reforms.app_interest_free_limit_cad / 1000)}k`);
            }
            return (
              <div className="bg-white rounded-xl border border-[#334B58]/30 shadow-[0_1px_4px_rgba(26,36,43,0.05)] overflow-hidden">
                <div className="px-5 py-3.5 bg-[#334B58] text-white flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[10px] font-display font-bold uppercase tracking-wider text-[#ECA842]">
                        Policy × Shock Interaction &amp; Fiscal Impact ({geoName})
                      </span>
                      {activeTags.map((tg) => (
                        <span
                          key={tg}
                          className="px-2 py-0.5 rounded-full bg-white/15 text-white text-[10px] font-display font-bold"
                        >
                          {tg}
                        </span>
                      ))}
                    </div>
                    <h2 className="font-display font-bold text-sm sm:text-base mt-0.5">
                      {hasShock
                        ? `Active BRM Reforms Deliver ${formatCurrency(cum.net_policy_shield, {
                            signed: true,
                            prose: true,
                          })} Net Shield Over ${pi.horizon} Years${
                            cum.shock_mitigation_pct > 0 ? ` (${cum.shock_mitigation_pct}% of Market Shock)` : ''
                          }`
                        : `Active BRM Reforms Add ${formatCurrency(cum.pure_policy_reform_delta, {
                            signed: true,
                            prose: true,
                          })} Cumulative Cash Income Over ${pi.horizon} Years`}
                    </h2>
                  </div>
                  <div className="flex items-center gap-1.5 text-[10px] shrink-0">
                    <button
                      type="button"
                      onClick={() =>
                        setActivePolicyExplainer((v) => (v === 'agristability_85' ? 'none' : 'agristability_85'))
                      }
                      className={`px-2 py-1 rounded font-display font-bold border transition-colors ${
                        activePolicyExplainer === 'agristability_85'
                          ? 'bg-[#ECA842] text-[#1A242B] border-[#ECA842]'
                          : 'bg-white/10 text-white border-white/20 hover:bg-white/20'
                      }`}
                    >
                      85% Rules
                    </button>
                    <button
                      type="button"
                      onClick={() => setActivePolicyExplainer((v) => (v === 'app_350k' ? 'none' : 'app_350k'))}
                      className={`px-2 py-1 rounded font-display font-bold border transition-colors ${
                        activePolicyExplainer === 'app_350k'
                          ? 'bg-[#ECA842] text-[#1A242B] border-[#ECA842]'
                          : 'bg-white/10 text-white border-white/20 hover:bg-white/20'
                      }`}
                    >
                      APP Rules
                    </button>
                  </div>
                </div>

                <div className="p-4 space-y-3.5">
                  {activePolicyExplainer !== 'none' && (
                    <MetricExplainer definition={INCOME_AND_CORE_MEASURES[activePolicyExplainer]} compact />
                  )}

                  {/* 4-Way Net-Score Bridge (5-Year / 10-Year Cumulative Cash NCI) */}
                  <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5 tabular-nums">
                    <div className="rounded-lg border border-[#EDE6DE] bg-[#FAF8F5] p-3">
                      <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
                        1. Status Quo + Shock ({pi.horizon}Y)
                      </div>
                      <div
                        className={`text-base font-display font-extrabold mt-0.5 ${
                          cum.status_quo_shock_delta < 0 ? 'text-[#D7182A]' : 'text-[#334B58]'
                        }`}
                      >
                        {formatCurrency(cum.status_quo_shock_delta, { signed: true })}
                      </div>
                      <div className="text-[10px] text-[#64748B] mt-0.5">
                        {hasShock ? 'Market shock under 70% / base APP' : 'Zero market shock active'}
                      </div>
                    </div>

                    <div className="rounded-lg border border-[#EDE6DE] bg-[#FAF8F5] p-3">
                      <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
                        2. Pure Policy Reform ({pi.horizon}Y)
                      </div>
                      <div className="text-base font-display font-extrabold text-[#2D6A4F] mt-0.5">
                        {formatCurrency(cum.pure_policy_reform_delta, { signed: true })}
                      </div>
                      <div className="text-[10px] text-[#64748B] mt-0.5">
                        Baseline value net of fees &amp; cash lag
                      </div>
                    </div>

                    <div className="rounded-lg border border-[#EDE6DE] bg-[#FAF8F5] p-3">
                      <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
                        3. Reform + Shock ({pi.horizon}Y)
                      </div>
                      <div
                        className={`text-base font-display font-extrabold mt-0.5 ${
                          cum.combined_delta < 0 ? 'text-[#D7182A]' : 'text-[#2D6A4F]'
                        }`}
                      >
                        {formatCurrency(cum.combined_delta, { signed: true })}
                      </div>
                      <div className="text-[10px] text-[#64748B] mt-0.5">
                        P(&lt;1.10x) Δ vs SQ:{' '}
                        {(foc.prob_dscr_below_110_delta_pp ?? foc.distress_reduction_pp) > 0 ? '+' : ''}
                        {foc.prob_dscr_below_110_delta_pp ?? foc.distress_reduction_pp} pp
                      </div>
                    </div>

                    <div className="rounded-lg border border-[#2D6A4F]/30 bg-[#2D6A4F]/5 p-3">
                      <div className="text-[10px] font-display font-bold uppercase text-[#2D6A4F]">
                        4. Net Policy Shield ({pi.horizon}Y)
                      </div>
                      <div className="text-base font-display font-extrabold text-[#1A242B] mt-0.5">
                        {formatCurrency(cum.net_policy_shield, { signed: true })}
                      </div>
                      <div className="text-[10px] text-[#334B58] mt-0.5 leading-snug">
                        {hasShock ? (
                          <>
                            Shock Synergy:{' '}
                            <strong className={cum.interaction_synergy >= 0 ? 'text-[#2D6A4F]' : 'text-[#D7182A]'}>
                              {formatCurrency(cum.interaction_synergy, { signed: true })}
                            </strong>
                          </>
                        ) : (
                          <>
                            P10 Tail Lift ({foc.mc_p10_year || pi.focus_year}):{' '}
                            <strong className="text-[#2D6A4F]">
                              {formatCurrency(foc.mc_p10_nci_lift, { signed: true })}
                            </strong>
                          </>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Federal vs Provincial Fiscal Cost & Producer Net Benefit Strip (Annual Focus-Year Accrual) */}
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5 pt-2 border-t border-[#EDE6DE] text-[11px] tabular-nums">
                    <div className="bg-[#FAF8F5] rounded-lg px-3 py-2 border border-[#EDE6DE]">
                      <div className="flex items-center justify-between">
                        <span className="font-display font-bold text-[#334B58]">Federal Cost ({fc.focus_year} Accrual)</span>
                        <strong className="font-display text-[#1A242B]">
                          {formatCurrency(af.total_federal_fiscal_cost, { signed: true })}
                        </strong>
                      </div>
                      <div className="text-[10px] text-[#5B6B76] mt-0.5">
                        60% AgStab: {formatCurrency(af.federal_agristability_accrual, { signed: true })} · APP:{' '}
                        {formatCurrency(af.federal_app_total_cost, { signed: true })} (incl.{' '}
                        {formatCurrency(af.federal_app_default_cost)} 0.48% default)
                      </div>
                    </div>

                    <div className="bg-[#FAF8F5] rounded-lg px-3 py-2 border border-[#EDE6DE]">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-display font-bold text-[#334B58]">
                          Provincial Net ({fc.focus_year} Accrual)
                          {af.provincial_net_fiscal_accrual < -1000 && (
                            <span className="ml-1 text-[9px] font-semibold text-[#5B6B76]">(Fed→Prov Shift)</span>
                          )}
                        </span>
                        <strong className="font-display text-[#1A242B]">
                          {formatCurrency(af.provincial_net_fiscal_accrual, { signed: true })}
                        </strong>
                      </div>
                      <div className="text-[10px] text-[#5B6B76] mt-0.5">
                        40% AgStab: {formatCurrency(af.provincial_agristability_gross_accrual, { signed: true })}
                        {Math.abs(af.ontario_rmp_sdrm_shock_accrual || 0) >= 100_000
                          ? ` · ON RMP/SDRM: ${formatCurrency(af.ontario_rmp_sdrm_shock_accrual, { signed: true })}`
                          : ''}
                        {Math.abs(af.ontario_rmp_offset_accrual) >= 100_000
                          ? ` · ON RMP Off: −${formatCurrency(af.ontario_rmp_offset_accrual)}`
                          : ''}
                        {Math.abs(af.quebec_aqp_displacement_accrual) >= 100_000
                          ? ` · QC AQP Displ: −${formatCurrency(af.quebec_aqp_displacement_accrual)}`
                          : ''}
                        {Math.abs(af.quebec_asra_offset_accrual || 0) >= 100_000
                          ? ` · QC ASRA Off: −${formatCurrency(af.quebec_asra_offset_accrual)}`
                          : ''}
                      </div>
                    </div>

                    <div className="bg-[#FAF8F5] rounded-lg px-3 py-2 border border-[#EDE6DE]">
                      <div className="flex items-center justify-between">
                        <span className="font-display font-bold text-[#334B58]">Producer Net Benefit ({fc.focus_year})</span>
                        <strong className="font-display text-[#2D6A4F]">
                          {formatCurrency(af.producer_total_net_accrual, { signed: true })}
                        </strong>
                      </div>
                      <div className="text-[10px] text-[#5B6B76] mt-0.5">
                        Accrual (Yr-1 Cash: {formatCurrency(af.producer_total_net_cash, { signed: true })} due to ~12-mo
                        lag) · Fees: −{formatCurrency(af.agristability_fee_delta)}
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            );
          })()}

          {/* Chart 1: Fan & Trajectory Chart */}
          <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 shadow-[0_1px_4px_rgba(26,36,43,0.04)]">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-3">
              <div>
                <h2 className="font-display font-bold text-base text-[#1A242B]">
                  {geoName} {MEASURE_LABELS[measure]} Trajectory &amp; Monte Carlo P10–P90 Bands
                </h2>
                <p className="text-xs text-[#5B6B76]">
                  {params.anchor_mode === 'historical_2025_counterfactual'
                    ? `StatCan 2018–2024 actuals anchored to exact 2025 StatCan baseline and ${params.horizon}-year probabilistic counterfactual paths (1,000 correlated simulations).`
                    : `StatCan 2018–2025 actuals stitched seamlessly to 2026 empirical nowcast and ${params.horizon}-year probabilistic paths (1,000 correlated simulations).`}
                </p>
              </div>
              <div className="inline-flex flex-nowrap shrink-0 gap-1 bg-[#FAF8F5] p-1 rounded-lg border border-[#EDE6DE]">
                {(['nci', 'rni', 'tni', 'fcr', 'opex'] as MeasureKey[]).map((m) => (
                  <button
                    key={m}
                    onClick={() => setMeasure(m)}
                    className={`px-2 py-1 rounded text-[11px] font-display font-bold uppercase whitespace-nowrap ${
                      measure === m ? 'bg-[#334B58] text-white' : 'text-[#334B58] hover:bg-[#EDE6DE]/70'
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
            </div>
            <div className="mb-3">
              <MetricExplainer
                definition={INCOME_AND_CORE_MEASURES[measure]}
                showIncomeComparison={measure === 'nci' || measure === 'rni' || measure === 'tni'}
                activeIncomeKey={measure}
                onSelectIncomeKey={(mk) => setMeasure(mk)}
                compact
              />
            </div>
            <EChart option={trajectoryOption} height={340} />
          </div>

          {/* Chart 2 + Chart 3: Reconciled Waterfall + Solvency/Distress */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 shadow-[0_1px_4px_rgba(26,36,43,0.04)]">
              <h3 className="font-display font-bold text-sm text-[#1A242B]">
                100%-Reconciled Shock Attribution Bridge ({data?.focus_year || 2027})
              </h3>
              <p className="text-[11px] text-[#5B6B76] mb-2">
                Exact StatCan accounting bridge from Baseline NCI to Shocked NCI (zero unexplained residual).
              </p>
              <EChart option={waterfallOption} height={300} />
            </div>

            <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 shadow-[0_1px_4px_rgba(26,36,43,0.04)]">
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-display font-bold text-sm text-[#1A242B]">
                  Debt Service Coverage (DSCR) &amp; Empirical P(DSCR &lt; 1.10x)
                </h3>
                {kpis?.focus_solvency_zone_shocked && (
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-display font-bold uppercase ${
                      kpis.focus_solvency_zone_shocked === 'Vulnerable'
                        ? 'bg-[#D7182A]/12 text-[#D7182A]'
                        : kpis.focus_solvency_zone_shocked === 'Caution'
                        ? 'bg-[#ECA842]/25 text-[#7A4B00]'
                        : 'bg-[#334B58]/12 text-[#334B58]'
                    }`}
                  >
                    {data?.focus_year} FFSC: {kpis.focus_solvency_zone_shocked}
                  </span>
                )}
              </div>
              <p className="text-[11px] text-[#5B6B76] mb-2">
                Deterministic FFSC / USDA ERS solvency ratios (StatCan FFS debt schedules) paired with 1,000-path Ledoit-Wolf Monte Carlo breach probability.
              </p>
              <EChart option={solvencyOption} height={300} />
            </div>
          </div>

          {/* Chart 4: Sector / Provincial / Ontario 48-County Drill-Down */}
          <div className="bg-white rounded-xl border border-[#E2DBD2] p-5 shadow-[0_1px_4px_rgba(26,36,43,0.04)]">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-3">
              <div>
                <h3 className="font-display font-bold text-base text-[#1A242B]">
                  {drillTab === 'provinces'
                    ? data?.is_zero_shock
                      ? 'Provincial Baseline Cumulative NCI Comparison (All 10 Provinces)'
                      : 'Provincial Cumulative NCI Impact Comparison (All 10 Provinces)'
                    : drillTab === 'counties'
                    ? data?.is_zero_shock
                      ? 'Ontario County Baseline Farm Cash Receipts (Top 16 of 48 Counties)'
                      : 'Ontario County-Level Exposure Ranking (Top 16 of 48 Counties)'
                    : data?.is_zero_shock
                    ? `${geoName} Baseline Net Operating Income by Farm Type (ATDP Profile)`
                    : `${geoName} Vulnerability Across Farm Types (ATDP Operating Profile)`}
                </h3>
                <p className="text-xs text-[#5B6B76]">
                  {data?.is_zero_shock
                    ? drillTab === 'provinces'
                      ? `Showing ${data?.horizon ?? params.horizon}-year cumulative baseline Net Cash Income across all 10 provinces — move any shock slider to compare provincial impacts.`
                      : drillTab === 'counties'
                      ? "Showing baseline Farm Cash Receipts across Ontario's top 16 counties — move any shock slider to compare county-level net cash impacts."
                      : 'Showing baseline Net Operating Income across farm types — move any shock slider to compare relative exposure.'
                    : drillTab === 'provinces'
                    ? `Cumulative ${data?.horizon ?? params.horizon}-year Net Cash Income impact across all 10 provinces, summing identically to the national Canada trajectory.`
                    : drillTab === 'counties'
                    ? `Scaled to Ontario's ${data?.focus_year ?? ''} forecast baseline with cash-lagged BRM & APP relief — all 48 counties sum identically to the provincial Ontario Net Cash Income impact.`
                    : 'Weighted dynamically by exact StatCan ATDP expense structures and commodity revenue exposures.'}
                </p>
              </div>
              <div className="inline-flex flex-nowrap shrink-0 gap-1 bg-[#FAF8F5] p-1 rounded-lg border border-[#EDE6DE] text-xs font-display font-bold">
                <button
                  onClick={() => setDrillTab('farm_types')}
                  className={`px-2.5 py-1 rounded whitespace-nowrap ${
                    drillTab === 'farm_types' ? 'bg-[#334B58] text-white' : 'text-[#334B58] hover:bg-[#EDE6DE]/70'
                  }`}
                >
                  Farm Types
                </button>
                {geo === 'CA' && (
                  <button
                    onClick={() => setDrillTab('provinces')}
                    className={`px-2.5 py-1 rounded whitespace-nowrap ${
                      drillTab === 'provinces' ? 'bg-[#334B58] text-white' : 'text-[#334B58] hover:bg-[#EDE6DE]/70'
                    }`}
                  >
                    10 Provinces
                  </button>
                )}
                {geo === 'ON' && (
                  <button
                    onClick={() => setDrillTab('counties')}
                    className={`px-2.5 py-1 rounded whitespace-nowrap ${
                      drillTab === 'counties' ? 'bg-[#334B58] text-white' : 'text-[#334B58] hover:bg-[#EDE6DE]/70'
                    }`}
                  >
                    Ontario 48 Counties
                  </button>
                )}
              </div>
            </div>
            <EChart option={drillChartOption} height={350} />
          </div>
        </div>
      </div>

      {/* Refactored Ontario Per-Acre & Per-Head Enterprise Budget Stress-Tester */}
      <OntarioEnterpriseStressPanel
        macroShocks={{
          interest_rate_bps: params.interest_rate_bps,
          fertilizer_pct: params.fertilizer_pct,
          fuel_pct: params.fuel_pct,
          feed_pct: params.feed_pct,
          labour_pct: params.labour_pct,
          seed_pesticides_pct: params.seed_pesticides_pct,
          repairs_custom_pct: params.repairs_custom_pct,
          grains_oilseeds_pct: params.grains_oilseeds_pct,
          cattle_pct: params.cattle_pct,
          hogs_pct: params.hogs_pct,
          dairy_pct: params.dairy_pct,
          horticulture_greenhouse_pct: params.horticulture_greenhouse_pct,
          app_interest_free_limit_cad: params.app_interest_free_limit_cad,
          app_baseline_regime: params.app_baseline_regime,
        }}
      />

      {/* Expandable Model Validation, OOS Backtest & Trade Exposure Transparency Drawer */}
      <div className="bg-white rounded-xl border border-[#E2DBD2] overflow-hidden">
        <button
          onClick={() => setShowValidation((s) => !s)}
          className="w-full px-5 py-3 bg-[#FAF8F5] flex items-center justify-between text-xs font-display font-bold text-[#334B58] hover:bg-[#EDE6DE]/60"
        >
          <span className="inline-flex items-center gap-2">
            <Info className="w-4 h-4 text-[#ECA842]" />
            Empirical Validation (2014–2025 Out-of-Sample Backtest), Live Provincial U.S. Trade Context &amp; Disclosures
          </span>
          {showValidation ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </button>

        {showValidation && data && (
          <div className="p-5 border-t border-[#EDE6DE] grid grid-cols-1 lg:grid-cols-2 gap-5 text-xs">
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <div className="font-display font-bold text-[#1A242B]">
                  Live Expanding-Window {data.validation?.window || '2014–2025'} Out-of-Sample Accuracy
                </div>
                {data.validation?.is_live_computed && (
                  <span className="px-2 py-0.5 rounded-full text-[10px] font-display font-bold uppercase bg-[#334B58]/10 text-[#334B58]">
                    Live Computed ({data.validation.n_years}-Yr Window)
                  </span>
                )}
              </div>
              <div className="grid grid-cols-2 gap-2 tabular-nums">
                <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                  <div className="text-[10px] uppercase text-[#5B6B76] font-bold">Canada OpEx Nowcast (Selected)</div>
                  <div className="text-base font-display font-extrabold text-[#334B58]">
                    {data.validation?.opex_nowcast_oos_mape?.CA_BU_ProvSum_Disc_DecBoC?.toFixed(2) ?? '—'}% MAPE
                  </div>
                  <div className="text-[11px] text-[#64748B]">
                    vs. {data.validation?.opex_nowcast_oos_mape?.CA_TopDown_FIPI_Naive?.toFixed(2) ?? '—'}% naive Top-Down FIPI (beats TD{' '}
                    {data.validation?.opex_nowcast_oos_mape?.bu_beats_top_down_count ?? '—'}/10 prov.)
                  </div>
                </div>
                <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                  <div className="text-[10px] uppercase text-[#5B6B76] font-bold">2-Factor ARDL Interest</div>
                  <div className="text-base font-display font-extrabold text-[#334B58]">
                    {data.validation?.interest_2f_ardl_oos_mape?.CA_DecBoC?.toFixed(2) ?? '—'}% MAPE
                  </div>
                  <div className="text-[11px] text-[#64748B]">
                    R² = {data.validation?.interest_2f_ardl_oos_mape?.CA_R2?.toFixed(3) ?? '—'} CA /{' '}
                    {data.validation?.interest_2f_ardl_oos_mape?.ON_R2?.toFixed(3) ?? '—'} ON (Prime + 5Y GoC Bond)
                  </div>
                </div>
                <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                  <div className="text-[10px] uppercase text-[#5B6B76] font-bold">Q1–Q3 Cash Receipts Nowcast</div>
                  <div className="text-base font-display font-extrabold text-[#334B58]">
                    {data.validation?.fcr_nowcast_oos_mape?.ON?.toFixed(2) ?? '—'}% ON /{' '}
                    {data.validation?.fcr_nowcast_oos_mape?.CA?.toFixed(2) ?? '—'}% CA
                  </div>
                  <div className="text-[11px] text-[#64748B]">5Y median Q1–Q3 category share (Q4 FPPI applied to fall-crop commodity weights)</div>
                </div>
                <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                  <div className="text-[10px] uppercase text-[#5B6B76] font-bold">Depreciation (5Y Median Drift)</div>
                  <div className="text-base font-display font-extrabold text-[#334B58]">
                    {data.validation?.depreciation_5y_drift_oos_mape?.CA?.toFixed(2) ?? '—'}% MAPE
                  </div>
                  <div className="text-[11px] text-[#64748B]">
                    ON: {data.validation?.depreciation_5y_drift_oos_mape?.ON?.toFixed(2) ?? '—'}% MAPE (Provincial-Summed 5Y Drift)
                  </div>
                </div>
                {data.validation?.nci_nowcast_oos && (
                  <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                    <div className="text-[10px] uppercase text-[#5B6B76] font-bold">Bottom-Line NCI &amp; RNI Nowcast</div>
                    <div className="text-base font-display font-extrabold text-[#334B58]">
                      {data.validation.nci_nowcast_oos.CA_mape_pct?.toFixed(2)}% CA /{' '}
                      {data.validation.nci_nowcast_oos.ON_mape_pct?.toFixed(1)}% ON NCI
                    </div>
                    <div className="text-[11px] text-[#64748B]">
                      CA MAE {formatCurrency(data.validation.nci_nowcast_oos.CA_mae_cad)} · RNI:{' '}
                      {data.validation.rni_nowcast_oos?.CA_mape_pct?.toFixed(1)}% CA /{' '}
                      {data.validation.rni_nowcast_oos?.ON_mape_pct?.toFixed(1)}% ON
                    </div>
                  </div>
                )}
                {data.validation?.multiyear_vecm_vs_legacy_oos?.by_geo?.CA?.h5 && (
                  <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                    <div className="text-[10px] uppercase text-[#5B6B76] font-bold">
                      5-Yr VECM+DAR vs Legacy ({data.validation.multiyear_vecm_vs_legacy_oos.origins})
                    </div>
                    <div className="text-base font-display font-extrabold text-[#334B58]">
                      −{data.validation.multiyear_vecm_vs_legacy_oos.by_geo.CA.h5.nci_mape_reduction_pct}% CA / −
                      {data.validation.multiyear_vecm_vs_legacy_oos.by_geo.ON?.h5?.nci_mape_reduction_pct}% ON
                    </div>
                    <div className="text-[11px] text-[#64748B]">
                      CA h=5 NCI: {data.validation.multiyear_vecm_vs_legacy_oos.by_geo.CA.h5.legacy_nci_mape_pct}% →{' '}
                      {data.validation.multiyear_vecm_vs_legacy_oos.by_geo.CA.h5.vecm_nci_mape_pct}% (beats legacy h=1..5)
                    </div>
                  </div>
                )}
                {data.validation?.year_t1_fert_bridge_oos?.CA && (
                  <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                    <div className="text-[10px] uppercase text-[#5B6B76] font-bold">Year t+1 World Bank Fert Bridge</div>
                    <div className="text-base font-display font-extrabold text-[#334B58]">
                      −{data.validation.year_t1_fert_bridge_oos.CA.mae_reduction_pct}% CA / −
                      {data.validation.year_t1_fert_bridge_oos.ON?.mae_reduction_pct}% ON MAE
                    </div>
                    <div className="text-[11px] text-[#64748B]">
                      CA MAE {data.validation.year_t1_fert_bridge_oos.CA.bridge_mae_pp} pp vs{' '}
                      {data.validation.year_t1_fert_bridge_oos.CA.median_mae_pp} pp trailing median
                    </div>
                  </div>
                )}
                {data.validation?.mc_pit_coverage_oos?.by_geo?.ON && (
                  <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                    <div className="text-[10px] uppercase text-[#5B6B76] font-bold">
                      Monte Carlo PIT Coverage ({data.validation.mc_pit_coverage_oos.origins})
                    </div>
                    <div className="text-base font-display font-extrabold text-[#334B58]">
                      {data.validation.mc_pit_coverage_oos.by_geo.ON.h1_p10_p90_pct}% ON /{' '}
                      {data.validation.mc_pit_coverage_oos.by_geo.CA?.h3_p10_p90_pct}% CA
                    </div>
                    <div className="text-[11px] text-[#64748B]">
                      Realized P10–P90 (80% target) · Nested OpEx audit:{' '}
                      {data.validation.nested_opex_selection_oos?.CA?.fixed_spec_mape_pct}% fixed vs{' '}
                      {data.validation.nested_opex_selection_oos?.CA?.nested_oos_mape_pct}% nested
                    </div>
                  </div>
                )}
              </div>
              <ul className="space-y-1.5 text-[11px] text-[#5B6B76] pt-1">
                {(data.disclosures || []).map((d: string, i: number) => (
                  <li key={i} className="flex items-start gap-1.5">
                    <AlertTriangle className="w-3.5 h-3.5 text-[#ECA842] shrink-0 mt-0.5" />
                    <span>{d}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="space-y-2.5">
              <div className="font-display font-bold text-[#1A242B]">
                Live {geoName} 2025 U.S. Domestic Exports by Clean HS Section (StatCan 12-10-0099-01)
              </div>
              <p className="text-[11px] text-[#5B6B76]">
                Isolates seafood-free Section II (Vegetable products), Section III (Fats &amp; oils), and Section IV (Prepared food) directly from live StatCan WDS monthly data.
              </p>
              <div className="border border-[#EDE6DE] rounded-lg overflow-hidden">
                <table className="w-full text-[11px]">
                  <thead className="bg-[#334B58] text-white">
                    <tr>
                      <th className="text-left px-3 py-1.5">HS Section</th>
                      <th className="text-right px-3 py-1.5">2025 U.S. Exports (CAD)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EDE6DE] tabular-nums">
                    {(data.trade_context?.us_hs_2025 || []).map((t: any) => (
                      <tr key={t.hs_section}>
                        <td className="px-3 py-1.5 font-medium text-[#1A242B]">
                          Section {t.hs_section} — {t.hs_label}
                        </td>
                        <td className="px-3 py-1.5 text-right font-bold text-[#334B58]">
                          {formatCurrency(t.exports_2025_cad)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
