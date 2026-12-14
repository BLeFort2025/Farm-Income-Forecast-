import React, { useEffect, useMemo, useState } from 'react';
import { Calculator, RefreshCw, ArrowDownToLine, AlertCircle, CheckCircle2 } from 'lucide-react';
import { apiGet, apiPostJson } from '../utils/api';

interface BudgetCatalogItem {
  enterprise_key: string;
  label: string;
  category: string;
  vintage_year: number;
  source_type: string;
  source_note: string;
  unit_name: string;
  default_scale: number;
  yield_label: string;
  price_label: string;
  gross_revenue: number;
  rent_toggle_applicable: boolean;
  market_land_rent: number;
  has_feed: boolean;
  has_custom_work?: boolean;
  has_corn_drying_toggle?: boolean;
  app_eligible?: boolean;
  corn_drying_share_of_dsm?: number;
  term_loan_interest_published?: boolean;
  non_cash_investment_interest?: number;
  drying_energy_fuel_weight?: number;
}

interface StressLineItem {
  item: string;
  group: string;
  baseline_per_unit: number;
  shocked_per_unit: number;
  delta_per_unit: number;
  whole_farm_delta: number;
}

interface StressResponse {
  enterprise_key: string;
  label: string;
  category: string;
  vintage_year: number;
  source_type: string;
  source_note: string;
  unit_name: string;
  scale_units: number;
  yield_label: string;
  price_label: string;
  rent_toggle_applicable: boolean;
  app_eligible?: boolean;
  app_active?: boolean;
  app_eligible_principal_whole?: number;
  app_incremental_principal_whole?: number;
  app_whole_farm_savings?: number;
  term_loan_interest_published?: boolean;
  user_term_debt_substitution_active?: boolean;
  non_cash_investment_interest_zeroed?: number;
  corn_drying_mode?: string | null;
  custom_work_diesel_regime?: string | null;
  drying_energy_fuel_weight?: number;
  live_prime_anchor_pct: number;
  operating_rate_baseline_pct: number;
  operating_rate_shocked_pct: number;
  operating_rate_source?: string;
  methodology_notes?: string[];
  summary: {
    baseline_revenue_per_unit: number;
    shocked_revenue_per_unit: number;
    baseline_total_cost_per_unit: number;
    shocked_total_cost_per_unit: number;
    cost_delta_per_unit: number;
    baseline_net_margin_per_unit: number;
    shocked_net_margin_per_unit: number;
    net_margin_delta_per_unit: number;
    whole_farm_baseline_net: number;
    whole_farm_shocked_net: number;
    whole_farm_net_delta: number;
  };
  line_items: StressLineItem[];
}

export interface MacroSyncPayload {
  interest_rate_bps: number;
  fertilizer_pct: number;
  fuel_pct: number;
  feed_pct: number;
  labour_pct: number;
  seed_pesticides_pct: number;
  repairs_custom_pct: number;
  grains_oilseeds_pct: number;
  cattle_pct: number;
  hogs_pct?: number;
  dairy_pct?: number;
  horticulture_greenhouse_pct: number;
  app_interest_free_limit_cad?: number;
  app_baseline_regime?: 'ampa_statutory_100k' | 'temp_250k_2026';
}

interface Props {
  macroShocks: MacroSyncPayload;
}

const fmtUnit = (v: number, signed = false) => {
  const sign = v < 0 ? '-' : signed && v > 0 ? '+' : '';
  const abs = Math.abs(v);
  if (abs >= 1000) {
    return `${sign}$${Math.round(abs).toLocaleString('en-CA')}`;
  }
  return `${sign}$${abs.toFixed(2)}`;
};

const fmtWhole = (v: number, signed = false) => {
  const sign = v < 0 ? '-' : signed && v > 0 ? '+' : '';
  const abs = Math.abs(v);
  if (abs >= 1_000_000_000) return `${sign}$${(abs / 1e9).toFixed(2).replace(/\.00$/, '')}B`;
  if (abs >= 1_000_000) {
    const m = abs / 1e6;
    if (Number(m.toFixed(2)) >= 1000) return `${sign}$1B`;
    return `${sign}$${m.toFixed(2).replace(/\.00$/, '')}M`;
  }
  return `${sign}$${Math.round(abs).toLocaleString('en-CA')}`;
};

export const OntarioEnterpriseStressPanel: React.FC<Props> = ({ macroShocks }) => {
  const [catalog, setCatalog] = useState<BudgetCatalogItem[]>([]);
  const [selectedKey, setSelectedKey] = useState<string>('omafa_grain_corn_conv_2026');
  const [scaleUnits, setScaleUnits] = useState<number>(500);
  const [includeRent, setIncludeRent] = useState<boolean>(false);
  const [passThroughCustom, setPassThroughCustom] = useState<boolean>(false);
  const [cornDryingMode, setCornDryingMode] = useState<'commercial_ng_elevator' | 'on_farm_propane_dryer'>('commercial_ng_elevator');
  const [customDieselRegime, setCustomDieselRegime] = useState<'ofimp_oct2026_216' | 'omafa_base_135'>('ofimp_oct2026_216');
  const [enableTermDebtSub, setEnableTermDebtSub] = useState<boolean>(false);
  const [userTermDebtPerUnit, setUserTermDebtPerUnit] = useState<number>(25);
  const [enableAppOffset, setEnableAppOffset] = useState<boolean>(false);
  const [appLimitCad, setAppLimitCad] = useState<number>(350000);
  const [appBaselineLimitCad, setAppBaselineLimitCad] = useState<number>(100000);

  const [pricePct, setPricePct] = useState<number>(0);
  const [fertPct, setFertPct] = useState<number>(0);
  const [fuelPct, setFuelPct] = useState<number>(0);
  const [feedPct, setFeedPct] = useState<number>(0);
  const [seedPct, setSeedPct] = useState<number>(0);
  const [pestPct, setPestPct] = useState<number>(0);
  const [repairsPct, setRepairsPct] = useState<number>(0);
  const [customWorkPct, setCustomWorkPct] = useState<number>(0);
  const [labourPct, setLabourPct] = useState<number>(0);
  const [interestBps, setInterestBps] = useState<number>(0);

  const [result, setResult] = useState<StressResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);

  useEffect(() => {
    apiGet<{ budgets: BudgetCatalogItem[] }>('/api/forecast/enterprise-budgets')
      .then((res) => {
        setCatalog(res.budgets);
        const found = res.budgets.find((b) => b.enterprise_key === selectedKey) || res.budgets[0];
        if (found) {
          setSelectedKey(found.enterprise_key);
          setScaleUnits(found.default_scale);
        }
      })
      .catch(() => {});
  }, []);

  const activeItem = useMemo(
    () => catalog.find((c) => c.enterprise_key === selectedKey) || null,
    [catalog, selectedKey]
  );

  const groupedCatalog = useMemo(() => {
    const groups: Record<string, BudgetCatalogItem[]> = {};
    for (const item of catalog) {
      (groups[item.category] ||= []).push(item);
    }
    return groups;
  }, [catalog]);

  useEffect(() => {
    if (!selectedKey) return;
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      setLoading(true);
      apiPostJson<StressResponse>(
        '/api/forecast/enterprise-budgets/stress',
        {
          enterprise_key: selectedKey,
          scale_units: Math.max(1, scaleUnits || 1),
          shock_output_price_pct: pricePct,
          shock_seed_pct: seedPct,
          shock_fertilizer_pct: fertPct,
          shock_pesticides_pct: pestPct,
          shock_fuel_pct: fuelPct,
          shock_feed_pct: feedPct,
          shock_repairs_pct: repairsPct,
          shock_custom_work_pct: customWorkPct,
          shock_labour_pct: labourPct,
          shock_interest_bps: interestBps,
          include_market_land_rent: includeRent,
          pass_through_custom_work: passThroughCustom,
          corn_drying_mode: cornDryingMode,
          custom_work_diesel_regime: customDieselRegime,
          enable_user_term_debt_substitution: enableTermDebtSub,
          user_term_debt_per_unit: enableTermDebtSub ? Math.max(0, userTermDebtPerUnit || 0) : 0,
          enable_app_interest_free: enableAppOffset,
          app_limit_cad: appLimitCad,
          app_baseline_limit_cad: appBaselineLimitCad,
        },
        ctrl.signal
      )
        .then((d) => setResult(d))
        .catch(() => {})
        .finally(() => setLoading(false));
    }, 120);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [
    selectedKey,
    scaleUnits,
    pricePct,
    seedPct,
    fertPct,
    pestPct,
    fuelPct,
    feedPct,
    repairsPct,
    customWorkPct,
    labourPct,
    interestBps,
    includeRent,
    passThroughCustom,
    cornDryingMode,
    customDieselRegime,
    enableTermDebtSub,
    userTermDebtPerUnit,
    enableAppOffset,
    appLimitCad,
    appBaselineLimitCad,
  ]);

  const handleSelectBudget = (key: string) => {
    setSelectedKey(key);
    const item = catalog.find((c) => c.enterprise_key === key);
    if (item) {
      setScaleUnits(item.default_scale);
      if (!item.rent_toggle_applicable) setIncludeRent(false);
      if (!item.has_custom_work) {
        setPassThroughCustom(false);
        setCustomWorkPct(0);
      }
      if (item.term_loan_interest_published) {
        setEnableTermDebtSub(false);
      }
      if (item.app_eligible === false) {
        setEnableAppOffset(false);
      }
    }
  };

  const syncFromMacro = () => {
    setInterestBps(macroShocks.interest_rate_bps);
    if (
      activeItem?.app_eligible !== false &&
      macroShocks.app_interest_free_limit_cad &&
      macroShocks.app_interest_free_limit_cad > 100000
    ) {
      setEnableAppOffset(true);
      setAppLimitCad(macroShocks.app_interest_free_limit_cad);
      setAppBaselineLimitCad(macroShocks.app_baseline_regime === 'temp_250k_2026' ? 250000 : 100000);
    }
    setFertPct(macroShocks.fertilizer_pct);
    setFuelPct(macroShocks.fuel_pct);
    setFeedPct(macroShocks.feed_pct);
    setLabourPct(macroShocks.labour_pct);
    setSeedPct(activeItem?.category.includes('Livestock') ? 0 : macroShocks.seed_pesticides_pct);
    setPestPct(activeItem?.category.includes('Livestock') ? 0 : macroShocks.seed_pesticides_pct);
    setRepairsPct(macroShocks.repairs_custom_pct);
    setCustomWorkPct(activeItem?.has_custom_work ? macroShocks.repairs_custom_pct : 0);
    if (selectedKey.includes('swine')) {
      setPricePct(macroShocks.hogs_pct ?? 0);
    } else if (selectedKey.includes('dairy')) {
      setPricePct(macroShocks.dairy_pct ?? 0);
    } else if (selectedKey.includes('sheep') || selectedKey.includes('ewe')) {
      // Macro panel has no dedicated lamb/sheep price slider — keep at 0% rather than applying cattle price
      setPricePct(0);
    } else if (activeItem?.category.includes('Livestock')) {
      setPricePct(macroShocks.cattle_pct);
    } else if (activeItem?.category.includes('Greenhouse') || activeItem?.category.includes('Fruit')) {
      setPricePct(macroShocks.horticulture_greenhouse_pct);
    } else {
      setPricePct(macroShocks.grains_oilseeds_pct);
    }
  };

  const resetBudgetShocks = () => {
    setPricePct(0);
    setFertPct(0);
    setFuelPct(0);
    setFeedPct(0);
    setSeedPct(0);
    setPestPct(0);
    setRepairsPct(0);
    setCustomWorkPct(0);
    setLabourPct(0);
    setInterestBps(0);
  };

  return (
    <section className="bg-white rounded-xl border border-[#E2DBD2] shadow-[0_1px_4px_rgba(26,36,43,0.04)] overflow-hidden">
      <div className="px-5 py-4 border-b border-[#EDE6DE] bg-[#FAF8F5] flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="flex items-start gap-3">
          <div className="w-9 h-9 rounded-lg bg-[#334B58] text-white flex items-center justify-center shrink-0 mt-0.5">
            <Calculator className="w-4 h-4 text-[#ECA842]" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="font-display font-bold text-base text-[#1A242B]">
                Ontario Enterprise Budget Stress-Tester (Per-Acre &amp; Per-Head)
              </h3>
              <span className="px-2 py-0.5 rounded-full text-[10px] font-display font-bold uppercase tracking-wide bg-[#334B58]/10 text-[#334B58]">
                Ontario Benchmarks Only
              </span>
            </div>
            <p className="text-xs text-[#5B6B76] mt-0.5">
              Live OMAFA calculators (Grain Corn, Beef Feedlot, Ewe Flock), official OMAFA Swine (Oct 2026) &amp; 2025 Ontario Dairy (ODFAP, n=87), plus curated Pub 60 &amp; horticulture budgets with 100% reconciled costs, endogenous operating credit, and explicit vintage badges.
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={syncFromMacro}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#D7182A] text-white font-display font-bold text-xs hover:bg-[#DC4949] transition-colors"
            title="Copy active macro interest, input, and price sliders into this farm budget"
          >
            <ArrowDownToLine className="w-3.5 h-3.5" />
            Sync Macro Sliders
          </button>
          <button
            onClick={resetBudgetShocks}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[#E2DBD2] bg-white text-[#334B58] font-medium text-xs hover:bg-[#EDE6DE]/60"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Reset
          </button>
        </div>
      </div>

      <div className="p-5 space-y-5">
        {/* Budget Selector, Vintage Badges & Scale */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-end">
          <div className="lg:col-span-6">
            <label className="block text-[11px] font-display font-bold uppercase tracking-wider text-[#5B6B76] mb-1">
              Ontario Enterprise Budget
            </label>
            <select
              aria-label="Ontario Enterprise Budget"
              value={selectedKey}
              onChange={(e) => handleSelectBudget(e.target.value)}
              className="w-full px-3 py-2 rounded-lg border border-[#D8D0C5] bg-[#FAF8F5] text-xs font-display font-bold text-[#1A242B] focus:outline-none focus:border-[#334B58]"
            >
              {Object.entries(groupedCatalog).map(([cat, list]) => (
                <optgroup key={cat} label={cat}>
                  {list.map((b) => (
                    <option key={b.enterprise_key} value={b.enterprise_key}>
                      {b.label} [{b.vintage_year}]
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </div>

          <div className="lg:col-span-2">
            <label className="block text-[11px] font-display font-bold uppercase tracking-wider text-[#5B6B76] mb-1">
              Farm Scale ({activeItem?.unit_name || 'units'})
            </label>
            <input
              type="number"
              min={1}
              max={50000}
              value={scaleUnits}
              onChange={(e) => setScaleUnits(Math.max(1, Number(e.target.value) || 1))}
              className="w-full px-3 py-2 rounded-lg border border-[#D8D0C5] bg-white text-xs font-display font-bold text-[#1A242B] tabular-nums"
            />
          </div>

          <div className="lg:col-span-4 flex flex-wrap items-center gap-3 pb-1">
            {activeItem && (
              <>
                <span
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-display font-bold ${
                    activeItem.vintage_year >= 2026
                      ? 'bg-[#334B58] text-white'
                      : 'bg-[#ECA842]/25 text-[#7A4B00]'
                  }`}
                >
                  {activeItem.vintage_year >= 2026 ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-[#ECA842]" />
                  ) : (
                    <AlertCircle className="w-3.5 h-3.5 text-[#7A4B00]" />
                  )}
                  {activeItem.vintage_year} Vintage · {activeItem.source_type}
                </span>
              </>
            )}
          </div>
        </div>

        {/* Toggles Row */}
        <div className="space-y-2.5 text-xs text-[#334B58] bg-[#FAF8F5] border border-[#EDE6DE] rounded-lg px-3.5 py-2.5">
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <label
              className={`inline-flex items-center gap-2 ${
                activeItem?.rent_toggle_applicable ? 'cursor-pointer' : 'opacity-50 cursor-not-allowed'
              }`}
              title={
                activeItem?.rent_toggle_applicable
                  ? `Add Ontario market cash land rent ($${activeItem.market_land_rent}/ac)`
                  : 'Cash land rent is already embedded or not applicable to this greenhouse/livestock budget'
              }
            >
              <input
                type="checkbox"
                checked={includeRent}
                disabled={!activeItem?.rent_toggle_applicable}
                onChange={(e) => setIncludeRent(e.target.checked)}
                className="accent-[#D7182A]"
              />
              <span className="font-medium">
                Include Market Cash Land Rent
                {activeItem?.rent_toggle_applicable
                  ? ` (+$${activeItem.market_land_rent}/${activeItem.unit_name})`
                  : ' (N/A — embedded/owned)'}
              </span>
            </label>
            <label
              className={`inline-flex items-center gap-2 ${
                activeItem?.has_custom_work ? 'cursor-pointer' : 'opacity-50 cursor-not-allowed'
              }`}
              title="Opt-in 4-operation OMAFA/ASABE custom work cost shares (re-indexed to OFIMP Oct 2026 $2.16/L or OMAFA $1.35/L base)"
            >
              <input
                type="checkbox"
                checked={passThroughCustom}
                disabled={!activeItem?.has_custom_work}
                onChange={(e) => setPassThroughCustom(e.target.checked)}
                className="accent-[#D7182A]"
              />
              <span className="font-medium">
                Opt-In Custom Work Pass-Through (OMAFA/ASABE 4-Op)
              </span>
            </label>
            {passThroughCustom && activeItem?.has_custom_work && (
              <div className="inline-flex rounded-md border border-[#D8D0C5] overflow-hidden bg-white text-[11px]">
                <button
                  type="button"
                  onClick={() => setCustomDieselRegime('ofimp_oct2026_216')}
                  className={`px-2 py-0.5 font-display font-bold ${
                    customDieselRegime === 'ofimp_oct2026_216'
                      ? 'bg-[#334B58] text-white'
                      : 'text-[#334B58] hover:bg-[#EDE6DE]/60'
                  }`}
                >
                  OFIMP $2.16/L
                </button>
                <button
                  type="button"
                  onClick={() => setCustomDieselRegime('omafa_base_135')}
                  className={`px-2 py-0.5 font-display font-bold ${
                    customDieselRegime === 'omafa_base_135'
                      ? 'bg-[#334B58] text-white'
                      : 'text-[#334B58] hover:bg-[#EDE6DE]/60'
                  }`}
                >
                  Base $1.35/L
                </button>
              </div>
            )}
            {result && (
              <span className="ml-auto text-[11px] text-[#5B6B76] tabular-nums">
                Operating Credit Anchor: <strong>{result.operating_rate_baseline_pct}%</strong> (
                {result.operating_rate_source || `BoC Prime ${result.live_prime_anchor_pct}% + 0.75%`}) →{' '}
                <strong className={interestBps > 0 ? 'text-[#D7182A]' : 'text-[#334B58]'}>
                  {result.operating_rate_shocked_pct}%
                </strong>
              </span>
            )}
          </div>

          {(activeItem?.has_corn_drying_toggle || !activeItem?.term_loan_interest_published) && (
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-2 border-t border-[#EDE6DE]">
              {activeItem?.has_corn_drying_toggle && (
                <div className="inline-flex flex-wrap items-center gap-2">
                  <span className="font-display font-bold text-[11px] text-[#334B58]">Corn Drying Facility:</span>
                  <div className="inline-flex rounded-md border border-[#D8D0C5] overflow-hidden bg-white text-[11px]">
                    <button
                      type="button"
                      onClick={() => setCornDryingMode('commercial_ng_elevator')}
                      className={`px-2.5 py-1 font-display font-bold ${
                        cornDryingMode === 'commercial_ng_elevator'
                          ? 'bg-[#334B58] text-white'
                          : 'text-[#334B58] hover:bg-[#EDE6DE]/60'
                      }`}
                    >
                      Commercial NG Elevator (22.9% Fuel)
                    </button>
                    <button
                      type="button"
                      onClick={() => setCornDryingMode('on_farm_propane_dryer')}
                      className={`px-2.5 py-1 font-display font-bold ${
                        cornDryingMode === 'on_farm_propane_dryer'
                          ? 'bg-[#D7182A] text-white'
                          : 'text-[#334B58] hover:bg-[#EDE6DE]/60'
                      }`}
                    >
                      On-Farm Propane Dryer (78.0% Fuel)
                    </button>
                  </div>
                </div>
              )}

              {activeItem && !activeItem.term_loan_interest_published && (
                <div className="inline-flex flex-wrap items-center gap-2">
                  <label className="inline-flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={enableTermDebtSub}
                      onChange={(e) => setEnableTermDebtSub(e.target.checked)}
                      className="accent-[#D7182A]"
                    />
                    <span className="font-medium">
                      Substitute Cash Term-Loan Interest (Pub 60 p. 1)
                    </span>
                  </label>
                  {enableTermDebtSub && (
                    <div className="inline-flex items-center gap-1.5">
                      <span className="text-[11px] text-[#5B6B76]">$/{activeItem.unit_name}:</span>
                      <input
                        type="number"
                        min={0}
                        max={50000}
                        step={5}
                        value={userTermDebtPerUnit}
                        onChange={(e) => setUserTermDebtPerUnit(Math.max(0, Number(e.target.value) || 0))}
                        className="w-20 px-2 py-0.5 rounded border border-[#D8D0C5] bg-white text-xs font-display font-bold text-[#1A242B] tabular-nums"
                      />
                      {(result?.non_cash_investment_interest_zeroed ?? 0) > 0 && (
                        <span className="px-2 py-0.5 rounded bg-[#ECA842]/20 text-[#7A4B00] text-[10px] font-display font-bold">
                          −${result?.non_cash_investment_interest_zeroed?.toFixed(2)} non-cash inv. interest zeroed
                        </span>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Ontario ACC Advance Payments Program (APP) Per-Farm Cash-Advance Toggle */}
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 pt-2 border-t border-[#EDE6DE]">
            <label
              className={`inline-flex items-center gap-2 ${
                activeItem?.app_eligible === false ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'
              }`}
              title={
                activeItem?.app_eligible === false
                  ? 'Supply-managed dairy is statutorily ineligible for APP under AMPA'
                  : 'Apply Ontario ACC Advance Payments Program interest-free offset (capped by AMPA s. 19(2) 48.5% revenue ceiling)'
              }
            >
              <input
                type="checkbox"
                checked={enableAppOffset}
                disabled={activeItem?.app_eligible === false}
                onChange={(e) => setEnableAppOffset(e.target.checked)}
                className="accent-[#D7182A]"
              />
              <span className="font-medium">
                ACC Ontario APP Cash-Advance Offset
                {activeItem?.app_eligible === false ? ' (Ineligible — Supply-Managed Dairy)' : ''}
              </span>
            </label>
            {enableAppOffset && activeItem?.app_eligible !== false && (
              <>
                <div className="inline-flex rounded-md border border-[#D8D0C5] overflow-hidden bg-white text-[11px]">
                  {[
                    { lim: 250000, lbl: '$250k' },
                    { lim: 350000, lbl: '$350k' },
                  ].map((opt) => (
                    <button
                      key={opt.lim}
                      type="button"
                      onClick={() => setAppLimitCad(opt.lim)}
                      className={`px-2 py-0.5 font-display font-bold ${
                        appLimitCad === opt.lim ? 'bg-[#334B58] text-white' : 'text-[#334B58] hover:bg-[#EDE6DE]/60'
                      }`}
                    >
                      {opt.lbl}
                    </button>
                  ))}
                </div>
                <div className="inline-flex items-center gap-1.5 text-[11px] text-[#5B6B76]">
                  <span>vs.</span>
                  <div className="inline-flex rounded-md border border-[#D8D0C5] overflow-hidden bg-white">
                    {[
                      { base: 100000, lbl: '$100k AMPA' },
                      { base: 250000, lbl: '$250k Temp' },
                      { base: 0, lbl: '$0 (Full Line)' },
                    ].map((opt) => (
                      <button
                        key={opt.base}
                        type="button"
                        onClick={() => setAppBaselineLimitCad(opt.base)}
                        className={`px-2 py-0.5 font-display font-bold ${
                          appBaselineLimitCad === opt.base
                            ? 'bg-[#ECA842] text-[#1A242B]'
                            : 'text-[#334B58] hover:bg-[#EDE6DE]/60'
                        }`}
                      >
                        {opt.lbl}
                      </button>
                    ))}
                  </div>
                </div>
                {result?.app_active && (
                  <span className="ml-auto px-2 py-0.5 rounded bg-[#334B58]/10 text-[#334B58] text-[11px] font-display font-bold tabular-nums">
                    APP Ceiling: {fmtWhole(result.app_eligible_principal_whole || 0)} · Whole-Farm Savings:{' '}
                    {fmtWhole(result.app_whole_farm_savings || 0, true)}
                  </span>
                )}
              </>
            )}
          </div>
        </div>

        {/* Granular Micro-Budget Sliders */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
          {[
            { label: 'Output Price', val: pricePct, set: setPricePct, min: -40, max: 40, unit: '%' },
            { label: 'Interest Rate', val: interestBps, set: setInterestBps, min: -250, max: 400, step: 25, unit: ' bps' },
            { label: 'Fertilizer', val: fertPct, set: setFertPct, min: -40, max: 80, unit: '%' },
            { label: 'Fuel & Energy', val: fuelPct, set: setFuelPct, min: -40, max: 80, unit: '%' },
            activeItem?.has_feed
              ? { label: 'Feed Ration', val: feedPct, set: setFeedPct, min: -40, max: 80, unit: '%' }
              : { label: 'Seed & Plants', val: seedPct, set: setSeedPct, min: -30, max: 50, unit: '%' },
            { label: 'Pesticides / Health', val: pestPct, set: setPestPct, min: -30, max: 50, unit: '%' },
            { label: 'Repairs', val: repairsPct, set: setRepairsPct, min: -20, max: 50, unit: '%' },
            ...(activeItem?.has_custom_work
              ? [{ label: 'Custom Fieldwork', val: customWorkPct, set: setCustomWorkPct, min: -30, max: 60, unit: '%' }]
              : []),
            { label: 'Hired Labour', val: labourPct, set: setLabourPct, min: -20, max: 40, unit: '%' },
          ].map((sl) => (
            <div key={sl.label} className="bg-[#FAF8F5] border border-[#EDE6DE] rounded-lg px-3 py-2">
              <div className="flex items-center justify-between text-[11px] mb-1">
                <span className="font-display font-semibold text-[#334B58]">{sl.label}</span>
                <span
                  className={`font-display font-bold tabular-nums ${
                    sl.val === 0
                      ? 'text-[#64748B]'
                      : (sl.label === 'Output Price' ? sl.val > 0 : sl.val < 0)
                      ? 'text-[#334B58]'
                      : 'text-[#D7182A]'
                  }`}
                >
                  {sl.val > 0 ? `+${sl.val}` : sl.val}
                  {sl.unit}
                </span>
              </div>
              <input
                type="range"
                min={sl.min}
                max={sl.max}
                step={sl.step || 1}
                value={sl.val}
                onChange={(e) => sl.set(Number(e.target.value))}
                className="w-full accent-[#D7182A] h-1.5 cursor-pointer"
              />
            </div>
          ))}
        </div>

        {/* Summary KPI Strip + 100%-Reconciling Line-Item Table */}
        {result && (
          <div className={`space-y-4 transition-opacity ${loading ? 'opacity-65' : 'opacity-100'}`}>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="rounded-lg border border-[#E2DBD2] border-t-[3px] border-t-[#334B58] p-3.5 bg-white">
                <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
                  Baseline Net Margin / {result.unit_name}
                </div>
                <div className="text-xl font-display font-extrabold text-[#1A242B] tabular-nums mt-1">
                  {fmtUnit(result.summary.baseline_net_margin_per_unit)}
                </div>
                <div className="text-[11px] text-[#64748B] mt-0.5">
                  Rev {fmtUnit(result.summary.baseline_revenue_per_unit)} − Cost {fmtUnit(result.summary.baseline_total_cost_per_unit)}
                </div>
              </div>

              <div className="rounded-lg border border-[#E2DBD2] border-t-[3px] border-t-[#D7182A] p-3.5 bg-white">
                <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
                  Shocked Net Margin / {result.unit_name}
                </div>
                <div
                  className={`text-xl font-display font-extrabold tabular-nums mt-1 ${
                    result.summary.shocked_net_margin_per_unit < 0 ? 'text-[#D7182A]' : 'text-[#1A242B]'
                  }`}
                >
                  {fmtUnit(result.summary.shocked_net_margin_per_unit)}
                </div>
                <div className="text-[11px] text-[#5B6B76] tabular-nums mt-0.5">
                  Margin Δ:{' '}
                  <strong className={result.summary.net_margin_delta_per_unit < 0 ? 'text-[#D7182A]' : 'text-[#334B58]'}>
                    {fmtUnit(result.summary.net_margin_delta_per_unit, true)}/{result.unit_name}
                  </strong>
                </div>
              </div>

              <div className="rounded-lg border border-[#E2DBD2] border-t-[3px] border-t-[#ECA842] p-3.5 bg-white">
                <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
                  Total Cost Shift / {result.unit_name}
                </div>
                <div className="text-xl font-display font-extrabold text-[#1A242B] tabular-nums mt-1">
                  {fmtUnit(result.summary.cost_delta_per_unit, true)}
                </div>
                <div className="text-[11px] text-[#64748B] mt-0.5">
                  {result.yield_label} · {result.price_label}
                </div>
              </div>

              <div className="rounded-lg border border-[#E2DBD2] border-t-[3px] border-t-[#334B58] p-3.5 bg-[#FAF8F5]">
                <div className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">
                  Whole-Farm Net Impact ({result.scale_units.toLocaleString('en-CA')}{' '}
                  {result.unit_name === 'head' || result.unit_name.includes('hL')
                    ? result.unit_name
                    : result.scale_units === 1
                    ? result.unit_name
                    : result.unit_name.includes('(')
                    ? result.unit_name.replace(/^(\S+)/, '$1s')
                    : `${result.unit_name}s`}
                  )
                </div>
                <div
                  className={`text-xl font-display font-extrabold tabular-nums mt-1 ${
                    result.summary.whole_farm_net_delta < 0 ? 'text-[#D7182A]' : 'text-[#334B58]'
                  }`}
                >
                  {fmtWhole(result.summary.whole_farm_net_delta, true)}
                </div>
                <div className="text-[11px] text-[#5B6B76] tabular-nums mt-0.5">
                  {fmtWhole(result.summary.whole_farm_baseline_net)} → {fmtWhole(result.summary.whole_farm_shocked_net)}
                </div>
              </div>
            </div>

            <div className="overflow-x-auto border border-[#EDE6DE] rounded-lg">
              <table className="w-full text-xs">
                <thead>
                  <tr className="bg-[#334B58] text-white font-display text-[11px]">
                    <th className="text-left px-3 py-2 font-semibold">Budget Cost Line (100% Reconciled)</th>
                    <th className="text-left px-3 py-2 font-semibold">Category</th>
                    <th className="text-right px-3 py-2 font-semibold">Baseline (/{result.unit_name})</th>
                    <th className="text-right px-3 py-2 font-semibold">Shocked (/{result.unit_name})</th>
                    <th className="text-right px-3 py-2 font-semibold">Delta (/{result.unit_name})</th>
                    <th className="text-right px-3 py-2 font-semibold">Whole-Farm Delta</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EDE6DE] tabular-nums">
                  {result.line_items.map((li) => (
                    <tr key={li.item} className="hover:bg-[#FAF8F5]">
                      <td className="px-3 py-1.5 font-medium text-[#1A242B]">{li.item}</td>
                      <td className="px-3 py-1.5 text-[#5B6B76]">{li.group}</td>
                      <td className="px-3 py-1.5 text-right text-[#334B58]">{fmtUnit(li.baseline_per_unit)}</td>
                      <td className="px-3 py-1.5 text-right font-semibold text-[#1A242B]">{fmtUnit(li.shocked_per_unit)}</td>
                      <td
                        className={`px-3 py-1.5 text-right font-semibold ${
                          Math.abs(li.delta_per_unit) < 0.01
                            ? 'text-[#94A3B8]'
                            : li.delta_per_unit > 0
                            ? 'text-[#D7182A]'
                            : 'text-[#334B58]'
                        }`}
                      >
                        {Math.abs(li.delta_per_unit) < 0.01 ? '—' : fmtUnit(li.delta_per_unit, true)}
                      </td>
                      <td
                        className={`px-3 py-1.5 text-right font-semibold ${
                          Math.abs(li.whole_farm_delta) < 1
                            ? 'text-[#94A3B8]'
                            : li.whole_farm_delta > 0
                            ? 'text-[#D7182A]'
                            : 'text-[#334B58]'
                        }`}
                      >
                        {Math.abs(li.whole_farm_delta) < 1 ? '—' : fmtWhole(li.whole_farm_delta, true)}
                      </td>
                    </tr>
                  ))}
                  <tr className="bg-[#EDE6DE]/70 font-display font-bold text-[#1A242B]">
                    <td className="px-3 py-2" colSpan={2}>
                      Total Reconciled Costs (Variable + Financing + Fixed/Depreciation)
                    </td>
                    <td className="px-3 py-2 text-right">{fmtUnit(result.summary.baseline_total_cost_per_unit)}</td>
                    <td className="px-3 py-2 text-right">{fmtUnit(result.summary.shocked_total_cost_per_unit)}</td>
                    <td className={`px-3 py-2 text-right ${result.summary.cost_delta_per_unit > 0 ? 'text-[#D7182A]' : 'text-[#334B58]'}`}>
                      {fmtUnit(result.summary.cost_delta_per_unit, true)}
                    </td>
                    <td className={`px-3 py-2 text-right ${result.summary.cost_delta_per_unit > 0 ? 'text-[#D7182A]' : 'text-[#334B58]'}`}>
                      {fmtWhole(result.summary.cost_delta_per_unit * result.scale_units, true)}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div className="space-y-1 text-[11px] text-[#64748B]">
              <div>Source: {result.source_note}.</div>
              {(result.methodology_notes || []).map((note, i) => (
                <div key={i} className="text-[#5B6B76]">• {note}</div>
              ))}
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
