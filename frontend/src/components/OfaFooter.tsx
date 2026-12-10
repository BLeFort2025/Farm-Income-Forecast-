import React from 'react';

export const OfaFooter: React.FC = () => {
  return (
    <footer className="mt-12 bg-white border-t border-[#E2DBD2]">
      {/* Official OFA Alternate Contact Bar keyline (OFA Brand Identity Guidelines p. 15) */}
      <div className="max-w-[1440px] mx-auto px-6 pt-5 pb-6">
        <div className="flex h-[2px] w-full mb-4 overflow-hidden rounded-full">
          <div className="w-2/3 bg-[#D7182A]" />
          <div className="w-1/3 bg-[#000000]" />
        </div>
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4 text-xs text-[#334B58]">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="font-display font-extrabold text-[#D7182A] tracking-tight text-sm">
              OFA
            </span>
            <span className="font-display font-semibold text-[#1A242B]">
              Ontario Federation of Agriculture
            </span>
            <span className="text-[#CBD5E1]">|</span>
            <span className="italic text-[#5B6B76]">Farms and Food Forever.</span>
          </div>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-medium text-[#1A242B]">
            <a
              href="https://ofa.on.ca"
              target="_blank"
              rel="noreferrer"
              className="hover:text-[#D7182A] transition-colors font-bold"
            >
              ofa.on.ca
            </a>
            <span className="text-[#D7182A] font-bold">//</span>
            <span>Tel: 519-821-8883 / 1-800-668-3276</span>
          </div>
        </div>
        <p className="mt-3 text-[11px] text-[#64748B] leading-relaxed">
          Data sources: Statistics Canada Agriculture Economic Statistics (Tables 32-10-0052-01, 32-10-0048-01,
          32-10-0045-01, 32-10-0046-01, 32-10-0049-01, 32-10-0106-01, 32-10-0056-01, 32-10-0051-01), Agriculture
          Taxation Data Program (32-10-0136-01, 32-10-0213-01), 2021 Census of Agriculture (32-10-0240-01,
          32-10-0241-01, 32-10-0231-01), Price Indices (32-10-0098-01, 18-10-0258-01, 18-10-0005-01), and Ontario
          Ministry of Agriculture, Food and Agribusiness (OMAFA) County Farm Cash Receipts.
        </p>
      </div>
    </footer>
  );
};
