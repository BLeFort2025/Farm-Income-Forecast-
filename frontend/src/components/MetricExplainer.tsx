import React, { useState } from 'react';
import { Info, ChevronDown, ChevronUp } from 'lucide-react';
import {
  INCOME_AND_CORE_MEASURES,
  INCOME_MEASURE_KEYS,
  MetricDefinition,
} from '../utils/metricDefinitions';

interface MetricExplainerProps {
  definition: MetricDefinition;
  /** Shows a one-click inline comparison of NCI, RNI, and TNI alongside the active selection. */
  showIncomeComparison?: boolean;
  /** Highlights which of the three core income measures is currently selected. */
  activeIncomeKey?: string;
  /** Optional callback so clicking any card in the 3-measure comparison switches the active measure. */
  onSelectIncomeKey?: (key: 'nci' | 'rni' | 'tni') => void;
  compact?: boolean;
}

export const MetricExplainer: React.FC<MetricExplainerProps> = ({
  definition,
  showIncomeComparison = false,
  activeIncomeKey,
  onSelectIncomeKey,
  compact = false,
}) => {
  const [compareOpen, setCompareOpen] = useState(false);

  return (
    <div
      className={`rounded-lg border border-[#E2DBD2] border-l-4 border-l-[#334B58] bg-[#FAF8F5] ${
        compact ? 'px-3.5 py-2.5' : 'px-4 py-3'
      }`}
    >
      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-2">
        <div className="flex items-start gap-2.5 min-w-0">
          <Info className="w-4 h-4 text-[#334B58] shrink-0 mt-0.5" />
          <div className="space-y-1 min-w-0">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
              <span className="font-display font-bold text-xs text-[#1A242B]">
                {definition.title}
              </span>
              {definition.formula && (
                <span className="px-2 py-0.5 rounded bg-white border border-[#E2DBD2] text-[10.5px] font-medium text-[#334B58]">
                  {definition.formula}
                </span>
              )}
              {definition.source && (
                <span className="text-[10px] text-[#64748B]">{definition.source}</span>
              )}
            </div>
            <p className="text-xs text-[#1A242B] leading-relaxed">
              <strong className="text-[#334B58]">What it measures:</strong> {definition.what}
            </p>
            <p className="text-xs text-[#5B6B76] leading-relaxed">
              <strong className="text-[#334B58]">Why it is useful:</strong> {definition.why}
            </p>
          </div>
        </div>

        {showIncomeComparison && (
          <button
            type="button"
            onClick={() => setCompareOpen((v) => !v)}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md border border-[#D8D0C5] bg-white text-[11px] font-display font-bold text-[#334B58] hover:border-[#334B58] shrink-0 self-start transition-colors"
          >
            {compareOpen ? 'Hide 3-Measure Comparison' : 'Compare NCI · RNI · TNI'}
            {compareOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        )}
      </div>

      {showIncomeComparison && compareOpen && (
        <div className="mt-3 pt-3 border-t border-[#E2DBD2] grid grid-cols-1 md:grid-cols-3 gap-2.5">
          {INCOME_MEASURE_KEYS.map((k) => {
            const m = INCOME_AND_CORE_MEASURES[k];
            const isSelected = activeIncomeKey === k;
            const clickable = Boolean(onSelectIncomeKey);
            return (
              <div
                key={k}
                onClick={clickable ? () => onSelectIncomeKey?.(k) : undefined}
                role={clickable ? 'button' : undefined}
                tabIndex={clickable ? 0 : undefined}
                onKeyDown={
                  clickable
                    ? (e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onSelectIncomeKey?.(k);
                        }
                      }
                    : undefined
                }
                className={`rounded-lg p-3 border text-xs transition-all ${
                  isSelected
                    ? 'bg-white border-[#D7182A] ring-1 ring-[#D7182A]/25'
                    : 'bg-white/80 border-[#E2DBD2]'
                } ${clickable ? 'cursor-pointer hover:border-[#334B58]' : ''}`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="font-display font-bold text-[#1A242B]">{m.title}</span>
                  {isSelected && (
                    <span className="px-1.5 py-0.5 rounded bg-[#D7182A] text-white text-[9.5px] font-display font-bold uppercase">
                      Selected
                    </span>
                  )}
                </div>
                {m.formula && (
                  <div className="text-[10.5px] font-medium text-[#334B58] mt-1">{m.formula}</div>
                )}
                <p className="text-[11px] text-[#5B6B76] mt-1.5 leading-snug">{m.why}</p>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
