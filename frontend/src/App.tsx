import React, { Suspense, lazy, useCallback, useEffect, useMemo, useState } from 'react';
import {
  BarChart3,
  GitCompare,
  Wheat,
  Receipt,
  Tractor,
  Map as MapIcon,
  Landmark,
  Users,
  BookOpen,
  Bell,
  CheckCircle2,
  AlertTriangle,
  Info,
  RotateCcw,
  TrendingUp,
} from 'lucide-react';
import { DollarBasis, MetaResponse, NavTab, SectorProfile, UpdateCheckResponse } from './types/api';
import { apiGet } from './utils/api';
import { OfaFooter } from './components/OfaFooter';
import { UpdateMonitorDrawer } from './components/UpdateBanner';
const OverviewView = lazy(() => import('./views/OverviewView').then((m) => ({ default: m.OverviewView })));
const ForecastView = lazy(() => import('./views/ForecastView').then((m) => ({ default: m.ForecastView })));
const DriversView = lazy(() => import('./views/DriversView').then((m) => ({ default: m.DriversView })));
const CommoditiesView = lazy(() => import('./views/CommoditiesView').then((m) => ({ default: m.CommoditiesView })));
const ExpensesView = lazy(() => import('./views/ExpensesView').then((m) => ({ default: m.ExpensesView })));
const FarmTypesView = lazy(() => import('./views/FarmTypesView').then((m) => ({ default: m.FarmTypesView })));
const GeographyView = lazy(() => import('./views/GeographyView').then((m) => ({ default: m.GeographyView })));
const BalanceSheetView = lazy(() => import('./views/BalanceSheetView').then((m) => ({ default: m.BalanceSheetView })));
const FarmFamiliesView = lazy(() => import('./views/FarmFamiliesView').then((m) => ({ default: m.FarmFamiliesView })));
const MeasureGuideView = lazy(() => import('./views/MeasureGuideView').then((m) => ({ default: m.MeasureGuideView })));

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: React.ComponentType<any> }> = [
  { id: 'overview', label: 'Overview', icon: BarChart3 },
  { id: 'forecast', label: 'Forecast & Shocks', icon: TrendingUp },
  { id: 'drivers', label: 'Drivers', icon: GitCompare },
  { id: 'commodities', label: 'Commodities', icon: Wheat },
  { id: 'expenses', label: 'Expenses', icon: Receipt },
  { id: 'farm-types', label: 'Farm Types', icon: Tractor },
  { id: 'geography', label: 'Maps & Regions', icon: MapIcon },
  { id: 'balance-sheet', label: 'Balance Sheet', icon: Landmark },
  { id: 'farm-families', label: 'Farm Families', icon: Users },
  { id: 'guide', label: 'Guide & CSV', icon: BookOpen },
];

const DEFAULT_SECTOR: SectorProfile = {
  id: 'all',
  label: 'All Agriculture (All Farms)',
  group: 'All',
  farm_type: 'All Farm Types',
  cash_receipt_commodity: null,
  omafa_commodity: 'Total Farm Cash Receipts',
  receipt_category: 'all',
  is_sub_commodity: false,
  granularity_note: null,
};

export const App: React.FC = () => {
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<NavTab>('overview');
  const [geo, setGeo] = useState<string>('CA');
  const [sectorId, setSectorId] = useState<string>('all');
  const [compareGeo, setCompareGeo] = useState<string>('');
  const [year, setYear] = useState<number>(2025);
  const [basis, setBasis] = useState<DollarBasis>('nominal');
  const [refreshTick, setRefreshTick] = useState<number>(0);

  const [updateInfo, setUpdateInfo] = useState<UpdateCheckResponse | null>(null);
  const [checkingUpdates, setCheckingUpdates] = useState<boolean>(false);
  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);

  const loadMeta = useCallback(() => {
    apiGet<MetaResponse>('/api/meta')
      .then((m) => {
        setMeta(m);
        setYear(m.latest_year);
        setMetaError(null);
      })
      .catch((e) => setMetaError(e.message));
  }, []);

  const checkUpdates = useCallback(async (force = false) => {
    setCheckingUpdates(true);
    try {
      const res = await apiGet<UpdateCheckResponse>('/api/updates/check', { force });
      setUpdateInfo(res);
    } catch {
      // Offline mode still serves local DuckDB cleanly
    } finally {
      setCheckingUpdates(false);
    }
  }, []);

  useEffect(() => {
    loadMeta();
    checkUpdates(false);
  }, [loadMeta, checkUpdates]);

  const geoName = useMemo(() => {
    return meta?.geos.find((g) => g.geo_code === geo)?.short_name || geo;
  }, [meta, geo]);

  const compareGeoName = useMemo(() => {
    return meta?.geos.find((g) => g.geo_code === compareGeo)?.short_name || compareGeo;
  }, [meta, compareGeo]);

  const activeSector = useMemo(() => {
    return meta?.sectors?.find((s) => s.id === sectorId) || DEFAULT_SECTOR;
  }, [meta, sectorId]);

  const groupedSectors = useMemo(() => {
    const groups: Record<string, SectorProfile[]> = {};
    for (const s of meta?.sectors || [DEFAULT_SECTOR]) {
      (groups[s.group] ||= []).push(s);
    }
    return groups;
  }, [meta]);

  const yearOptions = useMemo(() => {
    const maxY = meta?.latest_year || 2025;
    const minY = sectorId !== 'all' ? 2015 : 1971;
    const arr: number[] = [];
    for (let y = maxY; y >= minY; y--) arr.push(y);
    return arr;
  }, [meta, sectorId]);

  const handleSyncComplete = () => {
    loadMeta();
    setRefreshTick((t) => t + 1);
  };

  if (metaError) {
    return (
      <div className="min-h-screen flex items-center justify-center p-8 bg-[#FAF8F5]">
        <div className="max-w-md bg-white border border-[#D7182A]/30 rounded-xl p-6 text-center space-y-2">
          <AlertTriangle className="w-8 h-8 text-[#D7182A] mx-auto" />
          <h1 className="font-display font-bold text-lg text-[#1A242B]">Backend API Unavailable</h1>
          <p className="text-xs text-[#5B6B76]">{metaError}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen flex flex-col bg-[#FAF8F5] text-[#1A242B]">
      {/* Official OFA Top Accent Bar */}
      <div className="h-1.5 bg-[#D7182A] w-full" />

      {/* Header & Global Controls */}
      <header className="bg-white border-b border-[#E2DBD2] sticky top-0 z-30 shadow-[0_1px_4px_rgba(26,36,43,0.04)]">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-3 flex flex-col xl:flex-row xl:items-center justify-between gap-3">
          {/* Institutional Brand Identity */}
          <div className="flex items-center gap-3 shrink-0">
            <div
              className="w-10 h-10 bg-[#D7182A] text-white flex items-center justify-center font-display font-extrabold text-sm tracking-tight shrink-0 ofa-squircle"
              aria-hidden="true"
            >
              OFA
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="font-display font-extrabold text-base sm:text-lg text-[#1A242B] tracking-tight leading-none">
                  Canadian Farm Income Explorer
                </h1>
                <span className="hidden 2xl:inline-flex px-2 py-0.5 rounded text-[10px] font-display font-bold bg-[#EDE6DE] text-[#334B58]">
                  Ontario Federation of Agriculture
                </span>
              </div>
              <p className="text-[11px] text-[#5B6B76] mt-0.5 hidden sm:block">
                Verified StatCan &amp; OMAFA farm income breakdowns
              </p>
            </div>
          </div>

          {/* Global Analytical Filter Bar */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {/* Primary Geography */}
            <div className="flex items-center gap-1.5 bg-[#FAF8F5] border border-[#E2DBD2] rounded-lg px-2.5 py-1.5">
              <span className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">Geo</span>
              <select
                aria-label="Primary Geography"
                value={geo}
                onChange={(e) => setGeo(e.target.value)}
                className="bg-transparent font-display font-bold text-[#1A242B] focus:outline-none cursor-pointer"
              >
                {(meta?.geos || []).map((g) => (
                  <option key={g.geo_code} value={g.geo_code}>
                    {g.short_name}
                  </option>
                ))}
              </select>
            </div>

            {/* Global Commodity / Farm Sector Selector */}
            <div
              className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 border transition-colors ${
                sectorId !== 'all'
                  ? 'bg-[#D7182A]/8 border-[#D7182A]/50'
                  : 'bg-[#FAF8F5] border-[#E2DBD2]'
              }`}
            >
              <span className="text-[10px] font-display font-bold uppercase text-[#D7182A]">Commodity</span>
              <select
                aria-label="Commodity or Farm Sector"
                value={sectorId}
                onChange={(e) => {
                  const nextId = e.target.value;
                  setSectorId(nextId);
                  if (nextId !== 'all' && year < 2015) setYear(2025);
                }}
                className="bg-transparent font-display font-bold text-[#1A242B] focus:outline-none cursor-pointer max-w-[175px]"
              >
                {Object.entries(groupedSectors).map(([grp, list]) =>
                  grp === 'All' ? (
                    list.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.label}
                      </option>
                    ))
                  ) : (
                    <optgroup key={grp} label={grp}>
                      {list.map((s) => (
                        <option key={s.id} value={s.id}>
                          {s.label}
                        </option>
                      ))}
                    </optgroup>
                  )
                )}
              </select>
            </div>

            {/* Optional Comparator Geography (Overview Aggregate Mode) */}
            {activeTab === 'overview' && sectorId === 'all' && (
              <div className="flex items-center gap-1.5 bg-[#FAF8F5] border border-[#E2DBD2] rounded-lg px-2.5 py-1.5">
                <span className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">Compare</span>
                <select
                  aria-label="Compare Geography"
                  value={compareGeo}
                  onChange={(e) => setCompareGeo(e.target.value)}
                  className="bg-transparent font-medium text-[#334B58] focus:outline-none cursor-pointer"
                >
                  <option value="">None</option>
                  {(meta?.geos || [])
                    .filter((g) => g.geo_code !== geo)
                    .map((g) => (
                      <option key={g.geo_code} value={g.geo_code}>
                        {g.short_name}
                      </option>
                    ))}
                </select>
              </div>
            )}

            {/* Focus Year */}
            <div className="flex items-center gap-1.5 bg-[#FAF8F5] border border-[#E2DBD2] rounded-lg px-2.5 py-1.5">
              <span className="text-[10px] font-display font-bold uppercase text-[#5B6B76]">Year</span>
              <select
                aria-label="Focus Year"
                value={year}
                onChange={(e) => setYear(Number(e.target.value))}
                className="bg-transparent font-display font-bold text-[#1A242B] tabular-nums focus:outline-none cursor-pointer"
              >
                {yearOptions.map((y) => (
                  <option key={y} value={y}>
                    {y}
                  </option>
                ))}
              </select>
            </div>

            {/* Nominal vs. Constant Real Dollars Toggle */}
            <div className="inline-flex rounded-lg border border-[#E2DBD2] overflow-hidden bg-[#FAF8F5]">
              <button
                onClick={() => setBasis('nominal')}
                className={`px-2.5 py-1.5 font-medium transition-colors ${
                  basis === 'nominal' ? 'bg-[#334B58] text-white' : 'text-[#334B58] hover:bg-[#EDE6DE]/60'
                }`}
              >
                Nominal $
              </button>
              <button
                onClick={() => setBasis('real')}
                className={`px-2.5 py-1.5 font-medium transition-colors ${
                  basis === 'real' ? 'bg-[#334B58] text-white' : 'text-[#334B58] hover:bg-[#EDE6DE]/60'
                }`}
                title={`CPI-deflated constant ${meta?.cpi_base_year || 2025} Canadian dollars`}
              >
                Real ({meta?.cpi_base_year || 2025}$)
              </button>
            </div>

            {/* Live Data Freshness & Alert Pill */}
            <button
              onClick={() => setDrawerOpen(true)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border font-medium transition-colors ${
                updateInfo && !updateInfo.up_to_date
                  ? 'bg-[#ECA842]/20 border-[#ECA842] text-[#7A4B00]'
                  : 'bg-[#FAF8F5] border-[#E2DBD2] text-[#334B58] hover:border-[#334B58]'
              }`}
              title="Open Statistics Canada & OMAFA Automated Update Monitor"
            >
              {updateInfo && !updateInfo.up_to_date ? (
                <>
                  <Bell className="w-3.5 h-3.5 text-[#D7182A]" />
                  <span>{updateInfo.updates_count} Update(s)</span>
                </>
              ) : (
                <>
                  <CheckCircle2 className="w-3.5 h-3.5 text-[#334B58]" />
                  <span className="hidden sm:inline">Data Current</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Live Update Alert Strip */}
        {updateInfo && !updateInfo.up_to_date && (
          <div className="bg-[#ECA842]/20 border-t border-[#ECA842]/50">
            <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[#1A242B]">
              <div className="flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-[#D7182A] shrink-0" />
                <span>
                  <strong>New official farm income data detected:</strong>{' '}
                  {updateInfo.updates_available
                    .slice(0, 3)
                    .map((u) => `${u.label} (${u.table_number})`)
                    .join(', ')}
                  .
                </span>
              </div>
              <button
                onClick={() => setDrawerOpen(true)}
                className="px-3 py-1 rounded bg-[#D7182A] text-white font-display font-bold text-[11px] hover:bg-[#DC4949]"
              >
                Review &amp; Sync Now
              </button>
            </div>
          </div>
        )}

        {/* Primary View Navigation Tabs */}
        <div className="border-t border-[#EDE6DE] bg-[#FAF8F5]/90">
          <div className="max-w-[1440px] mx-auto px-4 sm:px-6 overflow-x-auto">
            <nav className="flex items-center gap-1 py-1.5" aria-label="Analytical views">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => setActiveTab(item.id)}
                    className={`px-2.5 py-1.5 rounded-lg text-xs font-display whitespace-nowrap inline-flex items-center gap-1.5 transition-all ${
                      active
                        ? 'bg-[#334B58] text-white font-bold shadow-sm'
                        : item.id === 'forecast'
                        ? 'text-[#D7182A] font-bold hover:bg-[#D7182A]/10'
                        : 'text-[#334B58] font-semibold hover:bg-[#EDE6DE]/80'
                    }`}
                  >
                    <Icon
                      className={`w-3.5 h-3.5 ${
                        active ? 'text-[#ECA842]' : item.id === 'forecast' ? 'text-[#D7182A]' : 'text-[#5B6B76]'
                      }`}
                    />
                    {item.label}
                  </button>
                );
              })}
            </nav>
          </div>
        </div>

        {/* Active Commodity / Sector Context Disclosure Strip */}
        {sectorId !== 'all' && activeSector.granularity_note && (
          <div className="bg-[#334B58] text-white border-t border-[#22343E]">
            <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-2 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs">
              <div className="flex items-start sm:items-center gap-2">
                <Info className="w-4 h-4 text-[#ECA842] shrink-0 mt-0.5 sm:mt-0" />
                <span>
                  <strong className="text-[#ECA842]">
                    {geoName} · {activeSector.short_label || activeSector.label}:
                  </strong>{' '}
                  {activeSector.granularity_note}
                </span>
              </div>
              <button
                onClick={() => setSectorId('all')}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-white/10 hover:bg-white/20 text-[11px] font-medium shrink-0 self-start sm:self-auto"
              >
                <RotateCcw className="w-3 h-3" />
                Reset to All Agriculture
              </button>
            </div>
          </div>
        )}
      </header>

      {/* Main Content Stage */}
      <main key={refreshTick} className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6">
        {!meta ? (
          <div className="py-24 text-center text-sm text-[#5B6B76]">
            Connecting to Canadian Farm Income Explorer database...
          </div>
        ) : (
          <Suspense
            fallback={
              <div className="py-20 text-center text-xs font-display font-semibold text-[#5B6B76]">
                Loading module...
              </div>
            }
          >
            {activeTab === 'overview' && (
              <OverviewView
                geo={geo}
                geoName={geoName}
                compareGeo={compareGeo}
                compareGeoName={compareGeoName}
                year={year}
                basis={basis}
                cpiBaseYear={meta.cpi_base_year}
                sector={activeSector}
                onNavigate={setActiveTab}
              />
            )}
            {activeTab === 'forecast' && (
              <ForecastView geo={geo} geoName={geoName} basis={basis} />
            )}
            {activeTab === 'drivers' && (
              <DriversView geo={geo} geoName={geoName} year={year} basis={basis} sector={activeSector} />
            )}
            {activeTab === 'commodities' && (
              <CommoditiesView geo={geo} geoName={geoName} year={year} basis={basis} sector={activeSector} />
            )}
            {activeTab === 'expenses' && (
              <ExpensesView geo={geo} geoName={geoName} year={year} basis={basis} sector={activeSector} />
            )}
            {activeTab === 'farm-types' && (
              <FarmTypesView geo={geo} geoName={geoName} year={year} basis={basis} sector={activeSector} />
            )}
            {activeTab === 'geography' && (
              <GeographyView
                geo={geo}
                year={year}
                basis={basis}
                sector={activeSector}
                onSelectGeo={(code) => {
                  setGeo(code);
                  setActiveTab('overview');
                }}
              />
            )}
            {activeTab === 'balance-sheet' && (
              <BalanceSheetView geo={geo} geoName={geoName} year={year} basis={basis} sector={activeSector} />
            )}
            {activeTab === 'farm-families' && (
              <FarmFamiliesView geo={geo} geoName={geoName} year={year} basis={basis} sector={activeSector} />
            )}
            {activeTab === 'guide' && (
              <MeasureGuideView meta={meta} geo={geo} year={year} basis={basis} />
            )}
          </Suspense>
        )}
      </main>

      <OfaFooter />

      <UpdateMonitorDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        updateInfo={updateInfo}
        checking={checkingUpdates}
        onRecheck={checkUpdates}
        onSyncComplete={handleSyncComplete}
      />
    </div>
  );
};
export default App;
