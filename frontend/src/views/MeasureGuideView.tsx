import React from 'react';
import { Download, CheckCircle2, Layers } from 'lucide-react';
import { DollarBasis, MetaResponse } from '../types/api';
import { exportCsvUrl } from '../utils/api';

interface MeasureGuideViewProps {
  meta: MetaResponse;
  geo: string;
  year: number;
  basis: DollarBasis;
}

const MEASURES = [
  {
    name: 'Net Cash Income (NCI)',
    table: '32-10-0052-01',
    formula: 'Farm Cash Receipts − Operating Expenses (after rebates)',
    bestFor: 'Primary AAFC benchmark for sector cash flow available for debt service, capital reinvestment, and operator withdrawals.',
    caveat: 'Excludes non-cash depreciation and year-end inventory swings; can overstate true economic returns in asset-heavy years.',
  },
  {
    name: 'Realized Net Income (RNI)',
    table: '32-10-0052-01',
    formula: 'Net Cash Income + Income-in-Kind − Depreciation Charges',
    bestFor: 'True realized cash-basis profitability after accounting for wear and tear on machinery and farm buildings.',
    caveat: 'Does not capture unpriced grain/livestock stored on farm at December 31.',
  },
  {
    name: 'Total Net Income (TNI)',
    table: '32-10-0052-01',
    formula: 'Realized Net Income + Value of Inventory Change',
    bestFor: 'Accrual-basis production earnings in the calendar year—essential in drought or bumper-crop years.',
    caveat: 'Volatile year to year when crop stocks build or draw down sharply.',
  },
  {
    name: 'Net Value Added (NVA)',
    table: '32-10-0048-01',
    formula: 'Total Value of Production − Input Expenses − Business Taxes − Depreciation',
    bestFor: 'Macroeconomic / GDP view showing how agricultural wealth is distributed across operators, corporations, labour, lenders, and landlords.',
    caveat: 'Measures total factor returns to the sector, not strictly money retained by farm operators.',
  },
  {
    name: 'Net Operating Income (NOI, ATDP)',
    table: '32-10-0136-01',
    formula: 'Tax-Reported Operating Revenues − Operating Expenses',
    bestFor: 'Comparing profitability, margins, and specific input costs across 14 farm types and 10 farm revenue sizes (both per-farm average and total).',
    caveat: 'Sourced from CRA tax filings (not strictly identical to aggregate AES cash accounts due to fiscal year-ends and farm universe thresholds).',
  },
  {
    name: 'Net Market Income',
    table: '32-10-0136-01',
    formula: 'Net Operating Income − Net Program Payments',
    bestFor: 'Isolating pure market profitability stripped of government business risk management (BRM) transfers.',
    caveat: 'Program payments often arrive with a 1-year lag relative to the loss year.',
  },
  {
    name: 'Farm Family Total Income',
    table: '32-10-0213-01',
    formula: 'Off-Farm Income + Farm Net Operating Income (and CCA-Adjusted)',
    bestFor: 'Understanding farm household livelihood resilience and off-farm wage dependence across farm types and sizes.',
    caveat: 'Released with a longer CRA tax-linkage lag (latest complete year: 2023).',
  },
];

export const MeasureGuideView: React.FC<MeasureGuideViewProps> = ({ meta, geo, year, basis }) => {
  const exports = [
    { id: 'net_farm_income', label: 'Net Farm Income (1971–2025)', table: '32-10-0052-01' },
    { id: 'commodities', label: `Commodity Cash Receipts (${year})`, table: '32-10-0045-01' },
    { id: 'expenses', label: `Operating Expenses & Rebates (${year})`, table: '32-10-0049-01' },
    { id: 'farm_types', label: `Farm-Type Financials (${Math.min(year, 2025)})`, table: '32-10-0136-01' },
    { id: 'balance_sheet', label: 'Balance Sheet & Solvency (1995–2025)', table: '32-10-0056-01' },
    { id: 'farm_families', label: 'Farm Family Off-Farm vs. Farm Income', table: '32-10-0213-01' },
    { id: 'ontario_counties', label: `Ontario County × Commodity (${Math.min(year, 2025)})`, table: 'OMAFA' },
  ];

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl border border-[#E2DBD2] p-5">
        <div className="text-[11px] font-display font-bold uppercase tracking-wider text-[#D7182A]">
          Methodology, Measure Reference & Data Downloads
        </div>
        <h2 className="mt-0.5 text-xl font-display font-extrabold text-[#1A242B]">
          Which Farm Income Measure Should You Use?
        </h2>
        <p className="text-xs text-[#5B6B76] mt-1">
          Every figure in this application is ingested directly from official Statistics Canada and OMAFA releases with
          automated 100% accounting reconciliation checks. Real dollar series are deflated using Statistics Canada
          All-Items Canada CPI (Table 18-10-0005-01, Constant {meta.cpi_base_year} CAD) so provincial real values sum
          exactly to Canada totals.
        </p>

        <div className="mt-4 overflow-x-auto border border-[#E2DBD2] rounded-lg">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#334B58] text-white font-display text-[11px]">
              <tr>
                <th className="py-2.5 px-3">Measure</th>
                <th className="py-2.5 px-3">Accounting Definition</th>
                <th className="py-2.5 px-3">Best Used For</th>
                <th className="py-2.5 px-3">Key Methodological Caveat</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EDE6DE]">
              {MEASURES.map((m) => (
                <tr key={m.name} className="hover:bg-[#FAF8F5]">
                  <td className="py-3 px-3 align-top">
                    <div className="font-display font-bold text-[#1A242B]">{m.name}</div>
                    <div className="text-[10px] text-[#64748B] mt-0.5">StatCan {m.table}</div>
                  </td>
                  <td className="py-3 px-3 align-top font-medium text-[#334B58]">{m.formula}</td>
                  <td className="py-3 px-3 align-top text-[#1A242B] leading-relaxed">{m.bestFor}</td>
                  <td className="py-3 px-3 align-top text-[#5B6B76] leading-relaxed">{m.caveat}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Export Hub + Phase 2 Readiness */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 bg-white rounded-xl border border-[#E2DBD2] p-5">
          <h3 className="font-display font-bold text-base text-[#1A242B] mb-1">
            Export Reconciled CSV Tables ({geo}, {basis === 'real' ? `Constant ${meta.cpi_base_year}$` : 'Nominal $'})
          </h3>
          <p className="text-xs text-[#5B6B76] mb-3">
            Includes official Statistics Canada / OMAFA table citation headers and status flags
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {exports.map((ex) => (
              <a
                key={ex.id}
                href={exportCsvUrl(ex.id, geo, year, basis)}
                className="flex items-center justify-between gap-2 p-3 rounded-lg border border-[#E2DBD2] bg-[#FAF8F5] hover:border-[#D7182A] transition-colors"
              >
                <div>
                  <div className="text-xs font-display font-bold text-[#1A242B]">{ex.label}</div>
                  <div className="text-[10px] text-[#64748B]">{ex.table}</div>
                </div>
                <Download className="w-4 h-4 text-[#D7182A] shrink-0" />
              </a>
            ))}
          </div>
        </div>

        <div className="lg:col-span-5 bg-[#EDE6DE]/60 rounded-xl border border-[#E2DBD2] p-5 space-y-3">
          <div className="flex items-center gap-2 text-xs font-display font-bold uppercase tracking-wider text-[#334B58]">
            <Layers className="w-4 h-4 text-[#D7182A]" />
            Phase 2 Forecasting Engine (Live)
          </div>
          <h3 className="font-display font-extrabold text-base text-[#1A242B]">
            Canada &amp; Ontario 5-Year &amp; 10-Year Forecasts
          </h3>
          <p className="text-xs text-[#334B58] leading-relaxed">
            High-frequency leading indicators feed the interactive <strong>Forecast &amp; Shocks</strong> tab—projecting
            2026–2035 Net Cash Income, Realized Net Income, and Total Net Income with real-time interest rate, input,
            commodity price, FX, and bilateral tariff simulations while keeping historical accounts strictly verified:
          </p>
          <ul className="space-y-1.5 text-xs text-[#1A242B]">
            <li className="flex items-center gap-2">
              <CheckCircle2 className="w-3.5 h-3.5 text-[#334B58] shrink-0" />
              Quarterly Farm Cash Receipts through <strong>{meta.latest_quarterly_receipts}</strong> (
              <code className="font-mono text-[11px] bg-[#EDE6DE]/70 px-1 rounded">32-10-0046-01</code>)
            </li>
            <li className="flex items-center gap-2">
              <CheckCircle2 className="w-3.5 h-3.5 text-[#334B58] shrink-0" />
              Monthly Farm Product Price Index through <strong>{meta.latest_fppi}</strong> (
              <code className="font-mono text-[11px] bg-[#EDE6DE]/70 px-1 rounded">32-10-0098-01</code>)
            </li>
            <li className="flex items-center gap-2">
              <CheckCircle2 className="w-3.5 h-3.5 text-[#334B58] shrink-0" />
              Quarterly Farm Input Price Index through <strong>{meta.latest_fipi}</strong> (
              <code className="font-mono text-[11px] bg-[#EDE6DE]/70 px-1 rounded">18-10-0258-01</code>)
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
};
