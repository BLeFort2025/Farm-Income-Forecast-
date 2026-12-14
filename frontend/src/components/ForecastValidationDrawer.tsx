import React from 'react';
import { AlertTriangle, ChevronDown, ChevronUp, Info } from 'lucide-react';
import { formatCurrency } from '../utils/format';

interface ForecastValidationDrawerProps {
  geoName: string;
  data: any;
  showValidation: boolean;
  onToggle: () => void;
}

export const ForecastValidationDrawer: React.FC<ForecastValidationDrawerProps> = ({
  geoName,
  data,
  showValidation,
  onToggle,
}) => {
  const val = data?.validation;
  const endYr = val?.end_year || 2025;

  return (
    <div className="bg-white rounded-xl border border-[#E2DBD2] overflow-hidden">
      <button
        onClick={onToggle}
        className="w-full px-5 py-3 bg-[#FAF8F5] flex items-center justify-between text-xs font-display font-bold text-[#334B58] hover:bg-[#EDE6DE]/60"
      >
        <span className="inline-flex items-center gap-2">
          <Info className="w-4 h-4 text-[#ECA842]" />
          Empirical Validation ({val?.window || '2014–2025'} Out-of-Sample Backtest), Live Provincial U.S. Trade Context &amp; Disclosures
        </span>
        {showValidation ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
      </button>

      {showValidation && data && (
        <div className="p-5 border-t border-[#EDE6DE] grid grid-cols-1 lg:grid-cols-2 gap-5 text-xs">
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <div className="font-display font-bold text-[#1A242B]">
                Live Expanding-Window {val?.window || '2014–2025'} Out-of-Sample Accuracy
              </div>
              {val?.is_live_computed && (
                <span className="px-2 py-0.5 rounded-full text-[10px] font-display font-bold uppercase bg-[#334B58]/10 text-[#334B58]">
                  Live Computed ({val.n_years}-Yr Window)
                </span>
              )}
            </div>
            <div className="grid grid-cols-2 gap-2 tabular-nums">
              <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                <div className="text-[10px] uppercase text-[#5B6B76] font-bold">Canada OpEx Nowcast (Selected)</div>
                <div className="text-base font-display font-extrabold text-[#334B58]">
                  {val?.opex_nowcast_oos_mape?.CA_BU_ProvSum_Disc_DecBoC?.toFixed(2) ?? '—'}% MAPE
                </div>
                <div className="text-[11px] text-[#64748B]">
                  vs. {val?.opex_nowcast_oos_mape?.CA_TopDown_FIPI_Naive?.toFixed(2) ?? '—'}% naive Top-Down FIPI (beats TD{' '}
                  {val?.opex_nowcast_oos_mape?.bu_beats_top_down_count ?? '—'}/10 prov.)
                </div>
              </div>
              <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                <div className="text-[10px] uppercase text-[#5B6B76] font-bold">2-Factor ARDL Interest</div>
                <div className="text-base font-display font-extrabold text-[#334B58]">
                  {val?.interest_2f_ardl_oos_mape?.CA_DecBoC?.toFixed(2) ?? '—'}% MAPE
                </div>
                <div className="text-[11px] text-[#64748B]">
                  R² = {val?.interest_2f_ardl_oos_mape?.CA_R2?.toFixed(3) ?? '—'} CA /{' '}
                  {val?.interest_2f_ardl_oos_mape?.ON_R2?.toFixed(3) ?? '—'} ON (Prime + 5Y GoC Bond)
                </div>
              </div>
              <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                <div className="text-[10px] uppercase text-[#5B6B76] font-bold">Q1–Q3 Cash Receipts Nowcast</div>
                <div className="text-base font-display font-extrabold text-[#334B58]">
                  {val?.fcr_nowcast_oos_mape?.ON?.toFixed(2) ?? '—'}% ON / {val?.fcr_nowcast_oos_mape?.CA?.toFixed(2) ?? '—'}% CA
                </div>
                <div className="text-[11px] text-[#64748B]">5Y median Q1–Q3 category share across all 10 provinces</div>
              </div>
              <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                <div className="text-[10px] uppercase text-[#5B6B76] font-bold">Depreciation (5Y Median Drift)</div>
                <div className="text-base font-display font-extrabold text-[#334B58]">
                  {val?.depreciation_5y_drift_oos_mape?.CA?.toFixed(2) ?? '—'}% MAPE
                </div>
                <div className="text-[11px] text-[#64748B]">
                  ON: {val?.depreciation_5y_drift_oos_mape?.ON?.toFixed(2) ?? '—'}% MAPE (Provincial-Summed 5Y Drift)
                </div>
              </div>
              {val?.nci_nowcast_oos && (
                <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                  <div className="text-[10px] uppercase text-[#5B6B76] font-bold">Bottom-Line NCI &amp; RNI Nowcast</div>
                  <div className="text-base font-display font-extrabold text-[#334B58]">
                    {val.nci_nowcast_oos.CA_mape_pct?.toFixed(2)}% CA / {val.nci_nowcast_oos.ON_mape_pct?.toFixed(1)}% ON NCI
                  </div>
                  <div className="text-[11px] text-[#64748B]">
                    CA MAE {formatCurrency(val.nci_nowcast_oos.CA_mae_cad)} · RNI:{' '}
                    {val.rni_nowcast_oos?.CA_mape_pct?.toFixed(1)}% CA / {val.rni_nowcast_oos?.ON_mape_pct?.toFixed(1)}% ON
                  </div>
                </div>
              )}
              {val?.multiyear_vecm_vs_legacy_oos?.by_geo?.CA?.h5 && (
                <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                  <div className="text-[10px] uppercase text-[#5B6B76] font-bold">
                    5-Yr VECM+DAR vs Legacy ({val.multiyear_vecm_vs_legacy_oos.origins})
                  </div>
                  <div className="text-base font-display font-extrabold text-[#334B58]">
                    −{val.multiyear_vecm_vs_legacy_oos.by_geo.CA.h5.nci_mape_reduction_pct}% CA / −
                    {val.multiyear_vecm_vs_legacy_oos.by_geo.ON?.h5?.nci_mape_reduction_pct}% ON
                  </div>
                  <div className="text-[11px] text-[#64748B]">
                    CA h=5 NCI: {val.multiyear_vecm_vs_legacy_oos.by_geo.CA.h5.legacy_nci_mape_pct}% →{' '}
                    {val.multiyear_vecm_vs_legacy_oos.by_geo.CA.h5.vecm_nci_mape_pct}% (beats legacy h=1..5)
                  </div>
                </div>
              )}
              {val?.year_t1_fert_bridge_oos?.CA && (
                <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                  <div className="text-[10px] uppercase text-[#5B6B76] font-bold">Year t+1 World Bank Fert Bridge</div>
                  <div className="text-base font-display font-extrabold text-[#334B58]">
                    −{val.year_t1_fert_bridge_oos.CA.mae_reduction_pct}% CA / −{val.year_t1_fert_bridge_oos.ON?.mae_reduction_pct}% ON MAE
                  </div>
                  <div className="text-[11px] text-[#64748B]">
                    CA MAE {val.year_t1_fert_bridge_oos.CA.bridge_mae_pp} pp vs {val.year_t1_fert_bridge_oos.CA.median_mae_pp} pp trailing median
                  </div>
                </div>
              )}
              {val?.mc_pit_coverage_oos?.by_geo?.ON && (
                <div className="bg-[#FAF8F5] border border-[#EDE6DE] rounded p-2.5">
                  <div className="text-[10px] uppercase text-[#5B6B76] font-bold">
                    Monte Carlo PIT Coverage ({val.mc_pit_coverage_oos.origins})
                  </div>
                  <div className="text-base font-display font-extrabold text-[#334B58]">
                    {val.mc_pit_coverage_oos.by_geo.ON.h1_p10_p90_pct}% ON / {val.mc_pit_coverage_oos.by_geo.CA?.h3_p10_p90_pct}% CA
                  </div>
                  <div className="text-[11px] text-[#64748B]">
                    Realized P10–P90 (80% target) · Nested OpEx audit:{' '}
                    {val.nested_opex_selection_oos?.CA?.fixed_spec_mape_pct}% fixed vs{' '}
                    {val.nested_opex_selection_oos?.CA?.nested_oos_mape_pct}% nested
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
              Live {geoName} {endYr} U.S. Domestic Exports by Clean HS Section (StatCan 12-10-0099-01)
            </div>
            <p className="text-[11px] text-[#5B6B76]">
              Isolates seafood-free Section II (Vegetable products), Section III (Fats &amp; oils), and Section IV (Prepared food) directly from live StatCan WDS monthly data.
            </p>
            <div className="border border-[#EDE6DE] rounded-lg overflow-hidden">
              <table className="w-full text-[11px]">
                <thead className="bg-[#334B58] text-white">
                  <tr>
                    <th className="text-left px-3 py-1.5">HS Section</th>
                    <th className="text-right px-3 py-1.5">{endYr} U.S. Exports (CAD)</th>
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
  );
};
