import React from 'react';
import { Activity, ChevronDown, ChevronUp } from 'lucide-react';

interface ForecastMarketsBarProps {
  geoName: string;
  showMarkets: boolean;
  onToggle: () => void;
  boc: Record<string, any>;
  rateTelemetry: any;
  agWage: any;
  markets: any;
}

export const ForecastMarketsBar: React.FC<ForecastMarketsBarProps> = ({
  geoName,
  showMarkets,
  onToggle,
  boc,
  rateTelemetry,
  agWage,
  markets,
}) => {
  const polDate = rateTelemetry?.policy_spot_date || boc.V39079?.date || '';
  const primeDate = rateTelemetry?.prime_spot_date || boc.V80691311?.date || '';

  const cards = [
    {
      lbl: 'BoC Policy Rate',
      val: boc.V39079 ? `${Number(boc.V39079.value).toFixed(2)}%` : '—',
      sub: rateTelemetry?.fad_lag_adjusted ? `FAD Effective (${polDate})` : polDate,
    },
    {
      lbl: 'Chartered Prime',
      val: boc.V80691311 ? `${Number(boc.V80691311.value).toFixed(2)}%` : '—',
      sub: rateTelemetry?.fad_lag_adjusted ? `Policy + 220 bps (${primeDate})` : primeDate,
    },
    {
      lbl: '5Y GoC Bond',
      val: boc['BD.CDN.5YR.DQ.YLD'] ? `${Number(boc['BD.CDN.5YR.DQ.YLD'].value).toFixed(2)}%` : '—',
      sub: rateTelemetry?.target_5y_steady_pct
        ? `Steady ${Number(rateTelemetry.target_5y_steady_pct).toFixed(2)}% · ${boc['BD.CDN.5YR.DQ.YLD']?.date || ''}`
        : boc['BD.CDN.5YR.DQ.YLD']?.date || '',
    },
    {
      lbl: 'USD / CAD Spot',
      val: boc.FXUSDCAD ? Number(boc.FXUSDCAD.value).toFixed(4) : '—',
      sub: boc.FXUSDCAD?.date || '',
    },
    {
      lbl: `${geoName} Ag Wage`,
      val: agWage ? `$${Number(agWage.hourly_cad_2026).toFixed(2)}/hr` : '—',
      sub: agWage?.yoy_pct != null ? `${agWage.yoy_pct >= 0 ? '+' : ''}${agWage.yoy_pct}% YoY (LFS)` : 'StatCan LFS',
    },
    ...(markets?.world_bank || [])
      .filter((w: any) => String(w.commodity || '').includes('Urea'))
      .slice(0, 1)
      .map((w: any) => ({
        lbl: 'World Urea (Pink Sheet)',
        val: `$${Math.round(Number(w.price_usd))}/t`,
        sub: `${w.yoy_pct >= 0 ? '+' : ''}${w.yoy_pct}% YoY · ${String(w.ref_date || '').slice(0, 7)}`,
      })),
  ];

  return (
    <div className="bg-white rounded-xl border border-[#E2DBD2] overflow-hidden">
      <button
        onClick={onToggle}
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
            {cards.map((m) => (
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
                      {String(f.name)
                        .replace(/CBOT |CME |NYMEX /g, '')
                        .replace('ULSD Diesel / Heating Oil', 'ULSD Diesel')
                        .replace(' Futures', '')}
                    </div>
                    <div className="font-display font-extrabold text-[#1A242B] mt-0.5">
                      ${Number(f.price_usd).toFixed(2)}{' '}
                      <span className="text-[10px] font-normal text-[#64748B]">{String(f.unit).replace('USD/', '/')}</span>
                    </div>
                    <div className={`text-[10px] font-semibold ${f.pct_change_1y >= 0 ? 'text-[#334B58]' : 'text-[#D7182A]'}`}>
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
  );
};
