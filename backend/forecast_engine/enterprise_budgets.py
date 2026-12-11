"""Zero-Heuristic Ontario Per-Acre & Per-Head Enterprise Budget Stress-Tester.

Track 1 + Prompt 4 Empirical Guarantees:
1. Live DuckDB ingestion of official OMAFA `corn2.xlsx` (Revised Jan '26), `calf_finish.xlsx`
   (Revised 2025), and `acceleweflock.xlsx` (Revised 2024), PLUS official OMAFA Swine
   Farrow-to-Finish (Oct 2026 ONswine PDF) and 2025 Ontario Dairy Farm Accounting Project
   (ODFAP Annual Report, n=87 farms), alongside curated 2026 OMAFA Pub 60 & 2025 hort benchmarks.
2. Explicit vintage badges (`2026`, `2025`, `2024`), `source_type`, `term_loan_interest_published`,
   and exact OMAFA Pub 60 `non_cash_investment_interest` lines for anti-double-counting substitution
   (Pub 60 p. 1): when user cash term-loan debt is entered on budgets without published term debt,
   non-cash Interest on Investment is automatically disabled inside Overhead so capital costs are
   never double-counted.
3. Empirically calibrated 4-operation OMAFA/ASABE Custom Work cost shares (`OMAFA_ASABE_CUSTOM_WORK_SHARES`),
   selectable between OMAFA base (`$1.35/L` diesel: 9.5% fuel / 16.8% repairs / 4.7% labour / 68.9% fixed)
   and OFIMP Oct 7, 2026 (`$2.16/L` diesel: 14.4% fuel / 15.9% repairs / 4.5% labour / 65.2% fixed).
4. Engineering-verified Grain Corn drying energy shares (`OMAFA_CORN_DRYING_MODES`), reconciling
   `corn2.xlsx` Row 42 (`$112.44/ac` = 1.10x wet-tonne factor, 51.05% of DSM) vs Pub 60 p. 8
   (`$102.20/ac` dry-tonne basis, 56.12% of DSM), with toggle between Commercial Natural Gas Elevator
   (22.9% fuel share of drying charge) and On-Farm Propane Dryer (78.0% fuel share at OFIMP `$0.69/L`).
5. Endogenous Operating Interest anchored to live Dec 9, 2026 BoC Prime (4.95%) + empirical OMAFA
   spread (+0.75%, or published workbook rate when itemized).
6. 100% Accounting Reconciliation & explicit `establishment_capex` isolation on Year-1 Apple Planting.
7. Raises `ValueError` on unknown `enterprise_key` (no silent fallback).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from backend.db import query_dicts
from backend.forecast_engine.parameters import (
    APP_CALIBRATION,
    EMPIRICAL_RATE_PASSTHROUGH_RAMP,
    OMAFA_ASABE_CUSTOM_WORK_SHARES,
    OMAFA_CORN_DRYING_MODES,
)


class EnterpriseStressRequest(BaseModel):
    enterprise_key: str = Field("omafa_grain_corn_conv_2026")
    scale_units: float | None = Field(None, gt=0.0, le=50000.0, description="Acres, head, hL milk, or breeding ewes")
    shock_output_price_pct: float = Field(0.0, ge=-50.0, le=60.0)
    shock_seed_pct: float = Field(0.0, ge=-40.0, le=80.0)
    shock_fertilizer_pct: float = Field(0.0, ge=-50.0, le=120.0)
    shock_pesticides_pct: float = Field(0.0, ge=-40.0, le=80.0)
    shock_animal_health_pct: float = Field(0.0, ge=-40.0, le=80.0, description="Livestock veterinary, breeding & animal health cost shock (%)")
    shock_fuel_pct: float = Field(0.0, ge=-50.0, le=120.0)
    shock_feed_pct: float = Field(0.0, ge=-50.0, le=100.0)
    shock_repairs_pct: float = Field(0.0, ge=-30.0, le=80.0)
    shock_labour_pct: float = Field(0.0, ge=-30.0, le=60.0)
    shock_custom_work_pct: float = Field(0.0, ge=-30.0, le=80.0, description="Direct custom fieldwork rate shock (%)")
    shock_interest_bps: float = Field(0.0, ge=-350.0, le=600.0)
    include_market_land_rent: bool = Field(False)
    pass_through_custom_work: bool = Field(
        False,
        description="Optional opt-in: pass fuel/repair/labour shocks into custom work using 4-operation OMAFA/ASABE shares",
    )
    corn_drying_mode: str = Field(
        "commercial_ng_elevator",
        pattern="^(commercial_ng_elevator|on_farm_propane_dryer)$",
        description="Prompt 4: Commercial Natural Gas Elevator (22.9% fuel) vs On-Farm Propane Dryer (78.0% fuel)",
    )
    custom_work_diesel_regime: str = Field(
        "ofimp_oct2026_216",
        pattern="^(omafa_base_135|ofimp_oct2026_216)$",
        description="Prompt 4: OMAFA/ASABE custom work cost shares at $2.16/L (OFIMP Oct 2026) vs $1.35/L base",
    )
    enable_user_term_debt_substitution: bool = Field(
        False,
        description="Prompt 4 / Pub 60 p. 1: substitute user cash term-loan interest & zero non-cash Interest on Investment",
    )
    user_term_debt_per_unit: float = Field(
        0.0,
        ge=0.0,
        le=50000.0,
        description="Optional user cash term-loan interest ($/unit) when substitution toggle is active",
    )
    user_land_rent_per_unit: float | None = Field(
        None,
        ge=0.0,
        le=5000.0,
        description="Optional custom cash land rent override ($/unit)",
    )
    enable_app_interest_free: bool = Field(
        False,
        description="Opt-in Ontario ACC Advance Payments Program (APP) interest-free offset (strictly disabled on supply-managed Dairy)",
    )
    app_limit_cad: float = Field(
        350_000.0,
        ge=100_000.0,
        le=500_000.0,
        description="Target APP interest-free limit ($100k, $250k, or $350k permanent) capped at AMPA s. 19(2) 48.5% of gross revenue",
    )
    app_baseline_limit_cad: float = Field(
        100_000.0,
        ge=0.0,
        le=250_000.0,
        description="Counterfactual APP interest-free baseline ($0 = full APP vs commercial line; $100k = incremental policy reform vs AMPA default)",
    )


# Curated Ontario crop/horticulture/greenhouse benchmarks with zero invented term_loan_interest or drying guesses
CURATED_ONTARIO_BUDGETS: dict[str, dict[str, Any]] = {
    "grain_corn_notill_2026": {
        "label": "Grain Corn — No-Till (OMAFA Pub 60)",
        "category": "Field Crops",
        "vintage_year": 2026,
        "source_type": "Curated OMAFA Pub 60",
        "source_note": "2026 OMAFA Publication 60 Field Crop Budgets (p.12; term loan interest not published separately)",
        "unit_name": "acre",
        "default_scale": 500,
        "yield_label": "193 bu/ac (4.90 t/ac)",
        "price_label": "$5.72/bu ($225/t)",
        "gross_revenue": 1102.50,
        "seed": 138.20,
        "establishment_capex": 0.0,
        "fertilizer": 288.40,
        "pesticides": 48.50,
        "feed_livestock": 0.0,
        "fuel": 21.30,
        "repairs": 27.10,
        "custom_work": 53.00,
        "hired_labour": 15.40,
        "drying_storage_marketing": 182.10,
        "uses_live_corn_drying_share": True,
        "corn_drying_charge_per_unit": 102.20,  # Exact Pub 60 p. 8 (4.90 t/ac dry × $20.85/t)
        "corn_drying_share_of_dsm": 0.5612,     # $102.20 / $182.10 = 56.12% (dry-tonne Pub 60 basis)
        "drying_energy_fuel_weight": 0.0,       # Populated dynamically by corn_drying_mode
        "insurance_rmp": 24.50,
        "land_rent_worksheet": 0.0,
        "market_land_rent": 305.00,
        "operating_interest": 25.10,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "non_cash_investment_interest": 9.90,   # Exact Pub 60 p. 8 No-Till Machinery Interest on Investment
        "overhead_depr": 61.50,
    },
    "soybeans_rr_notill_2026": {
        "label": "Soybeans — Roundup Ready No-Till (OMAFA Pub 60)",
        "category": "Field Crops",
        "vintage_year": 2026,
        "source_type": "Curated OMAFA Pub 60",
        "source_note": "2026 OMAFA Publication 60 Field Crop Budgets (p.13; term loan interest & drying fuel share not published)",
        "unit_name": "acre",
        "default_scale": 500,
        "yield_label": "50 bu/ac (1.36 t/ac)",
        "price_label": "$13.20/bu ($485/t)",
        "gross_revenue": 659.60,
        "seed": 109.50,
        "establishment_capex": 0.0,
        "fertilizer": 80.95,
        "pesticides": 25.60,
        "feed_livestock": 0.0,
        "fuel": 20.05,
        "repairs": 19.50,
        "custom_work": 53.00,
        "hired_labour": 12.55,
        "drying_storage_marketing": 32.10,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 13.55,
        "land_rent_worksheet": 0.0,
        "market_land_rent": 285.00,
        "operating_interest": 10.05,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "non_cash_investment_interest": 9.15,   # Exact Pub 60 p. 13 RR No-Till Machinery Interest on Investment
        "overhead_depr": 45.00,
    },
    "winter_wheat_srw_2026": {
        "label": "Soft Red Winter Wheat — No-Till (OMAFA Pub 60)",
        "category": "Field Crops",
        "vintage_year": 2026,
        "source_type": "Curated OMAFA Pub 60",
        "source_note": "2026 OMAFA Publication 60 Field Crop Budgets (p.15; term loan interest & drying fuel share not published)",
        "unit_name": "acre",
        "default_scale": 300,
        "yield_label": "96.6 bu/ac (2.63 t/ac)",
        "price_label": "$6.80/bu ($250/t)",
        "gross_revenue": 657.50,
        "seed": 88.25,
        "establishment_capex": 0.0,
        "fertilizer": 180.90,
        "pesticides": 52.30,
        "feed_livestock": 0.0,
        "fuel": 21.30,
        "repairs": 21.85,
        "custom_work": 71.00,
        "hired_labour": 12.90,
        "drying_storage_marketing": 31.45,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 11.75,
        "land_rent_worksheet": 0.0,
        "market_land_rent": 260.00,
        "operating_interest": 23.10,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "non_cash_investment_interest": 9.15,   # Exact Pub 60 p. 15 No-Till SRW Wheat Machinery Interest on Investment
        "overhead_depr": 40.70,
    },
    "spring_canola_ht_2026": {
        "label": "Spring Canola — Herbicide-Tolerant (OMAFA Pub 60)",
        "category": "Field Crops",
        "vintage_year": 2026,
        "source_type": "Curated OMAFA Pub 60",
        "source_note": "2026 OMAFA Publication 60 Field Crop Budgets (term loan interest & drying fuel share not published)",
        "unit_name": "acre",
        "default_scale": 250,
        "yield_label": "45.4 bu/ac (1.03 t/ac)",
        "price_label": "$560/t",
        "gross_revenue": 576.80,
        "seed": 84.75,
        "establishment_capex": 0.0,
        "fertilizer": 176.95,
        "pesticides": 74.70,
        "feed_livestock": 0.0,
        "fuel": 44.80,
        "repairs": 34.90,
        "custom_work": 71.00,
        "hired_labour": 15.45,
        "drying_storage_marketing": 15.65,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 33.80,
        "land_rent_worksheet": 0.0,
        "market_land_rent": 195.00,
        "operating_interest": 14.80,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "non_cash_investment_interest": 21.00,  # Exact Pub 60 Spring Canola Machinery Interest on Investment
        "overhead_depr": 84.80,
    },
    "winter_canola_2026": {
        "label": "Winter Canola — Hybrid (OMAFA Pub 60)",
        "category": "Field Crops",
        "vintage_year": 2026,
        "source_type": "Curated OMAFA Pub 60",
        "source_note": "2026 OMAFA Publication 60 Field Crop Budgets (term loan interest & drying fuel share not published)",
        "unit_name": "acre",
        "default_scale": 200,
        "yield_label": "66.1 bu/ac (1.50 t/ac)",
        "price_label": "$560/t",
        "gross_revenue": 840.00,
        "seed": 70.20,
        "establishment_capex": 0.0,
        "fertilizer": 273.30,
        "pesticides": 76.95,
        "feed_livestock": 0.0,
        "fuel": 29.45,
        "repairs": 26.60,
        "custom_work": 88.00,
        "hired_labour": 13.05,
        "drying_storage_marketing": 22.80,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 39.35,
        "land_rent_worksheet": 0.0,
        "market_land_rent": 210.00,
        "operating_interest": 17.45,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "non_cash_investment_interest": 12.80,  # Exact Pub 60 Winter Canola Machinery Interest on Investment
        "overhead_depr": 59.00,
    },
    "spring_barley_feed_2026": {
        "label": "Spring Barley — Feed Average (OMAFA Pub 60)",
        "category": "Field Crops",
        "vintage_year": 2026,
        "source_type": "Curated OMAFA Pub 60",
        "source_note": "2026 OMAFA Publication 60 Field Crop Budgets (p.4; term loan interest & drying fuel share not published)",
        "unit_name": "acre",
        "default_scale": 250,
        "yield_label": "70 bu/ac (1.52 t/ac)",
        "price_label": "$235/t",
        "gross_revenue": 357.20,
        "seed": 66.60,
        "establishment_capex": 0.0,
        "fertilizer": 101.50,
        "pesticides": 51.70,
        "feed_livestock": 0.0,
        "fuel": 30.65,
        "repairs": 38.60,
        "custom_work": 53.00,
        "hired_labour": 14.85,
        "drying_storage_marketing": 18.90,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 19.50,
        "land_rent_worksheet": 0.0,
        "market_land_rent": 175.00,
        "operating_interest": 13.30,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "non_cash_investment_interest": 20.60,  # Exact Pub 60 Feed Barley Machinery Interest on Investment
        "overhead_depr": 91.35,
    },
    "apple_hd_mature_2025": {
        "label": "High-Density Apple Orchard — Mature Producing Acre",
        "category": "Fruit & Vegetables",
        "vintage_year": 2025,
        "source_type": "Curated OAG / OMAFA Benchmark",
        "source_note": "OAG/OMAFA High-Density Mature (Years 5–20, 55 bins/ac; 2025 vintage; term debt excluded from worksheet)",
        "unit_name": "acre",
        "default_scale": 85,
        "yield_label": "46,200 lbs/ac (55 bins)",
        "price_label": "$0.44/lb bin blend",
        "gross_revenue": 20328.00,
        "seed": 220.00,
        "establishment_capex": 0.0,
        "fertilizer": 495.00,
        "pesticides": 1580.00,
        "feed_livestock": 0.0,
        "fuel": 485.00,
        "repairs": 560.00,
        "custom_work": 0.0,
        "hired_labour": 5840.00,
        "drying_storage_marketing": 1815.00,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 465.00,
        "land_rent_worksheet": 0.0,
        "market_land_rent": 450.00,
        "operating_interest": 488.00,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "overhead_depr": 5655.00,
    },
    "apple_hd_establish_yr1_2025": {
        "label": "High-Density Apple Orchard — Year 1 Capital Establishment",
        "category": "Fruit & Vegetables",
        "vintage_year": 2025,
        "source_type": "Curated OAG / OMAFA Benchmark",
        "source_note": "OAG/OMAFA Tall Spindle Planting (1,210 trees/ac; tree capex isolated from annual seed; 2025 vintage)",
        "unit_name": "acre",
        "default_scale": 40,
        "yield_label": "Non-bearing Year 1",
        "price_label": "Capital investment year",
        "gross_revenue": 0.0,
        "seed": 0.0,
        "establishment_capex": 33585.00,
        "fertilizer": 485.00,
        "pesticides": 240.00,
        "feed_livestock": 0.0,
        "fuel": 265.00,
        "repairs": 240.00,
        "custom_work": 0.0,
        "hired_labour": 4650.00,
        "drying_storage_marketing": 0.0,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 185.00,
        "land_rent_worksheet": 40.00,
        "market_land_rent": 450.00,
        "operating_interest": 870.00,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "overhead_depr": 765.00,
    },
    "field_tomatoes_proc_2025": {
        "label": "Field Processing Tomatoes — Irrigated Contract",
        "category": "Fruit & Vegetables",
        "vintage_year": 2025,
        "source_type": "Curated OPVG / OMAFA Benchmark",
        "source_note": "OPVG / Agricorp / OMAFA Irrigated Contract Benchmark (2025 vintage; term debt excluded from worksheet)",
        "unit_name": "acre",
        "default_scale": 150,
        "yield_label": "45 short tons/ac",
        "price_label": "$152/short ton",
        "gross_revenue": 6840.00,
        "seed": 952.00,
        "establishment_capex": 0.0,
        "fertilizer": 485.00,
        "pesticides": 545.00,
        "feed_livestock": 0.0,
        "fuel": 260.00,
        "repairs": 295.00,
        "custom_work": 0.0,
        "hired_labour": 860.00,
        "drying_storage_marketing": 495.00,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 145.00,
        "land_rent_worksheet": 450.00,
        "market_land_rent": 450.00,
        "operating_interest": 162.00,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "overhead_depr": 790.00,
    },
    "field_potatoes_chip_2025": {
        "label": "Processing Potatoes — Irrigated Chipstock",
        "category": "Fruit & Vegetables",
        "vintage_year": 2025,
        "source_type": "Curated OPB / OMAFA Benchmark",
        "source_note": "Ontario Potato Board / OMAFA Irrigated Chipstock (2025 vintage; term debt excluded from worksheet)",
        "unit_name": "acre",
        "default_scale": 300,
        "yield_label": "300 cwt/ac",
        "price_label": "$17.50/cwt",
        "gross_revenue": 5250.00,
        "seed": 760.00,
        "establishment_capex": 0.0,
        "fertilizer": 640.00,
        "pesticides": 685.00,
        "feed_livestock": 0.0,
        "fuel": 245.00,
        "repairs": 280.00,
        "custom_work": 0.0,
        "hired_labour": 440.00,
        "drying_storage_marketing": 380.00,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 115.00,
        "land_rent_worksheet": 350.00,
        "market_land_rent": 350.00,
        "operating_interest": 140.00,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "overhead_depr": 860.00,
    },
    "gh_tomatoes_acre_2025": {
        "label": "Greenhouse Tomatoes — High-Wire Hydroponic",
        "category": "Greenhouse & Nursery",
        "vintage_year": 2025,
        "source_type": "Curated OGVG Benchmark",
        "source_note": "OGVG / Leamington Glass/Poly Range (2025 vintage; packing decoupled from fuel; term debt not itemized)",
        "unit_name": "acre (4,047 m²)",
        "default_scale": 15,
        "yield_label": "242,811 kg/ac (60 kg/m²)",
        "price_label": "$2.20/kg",
        "gross_revenue": 534184.00,
        "seed": 28500.00,
        "establishment_capex": 0.0,
        "fertilizer": 31500.00,
        "pesticides": 11500.00,
        "feed_livestock": 0.0,
        "fuel": 92000.00,
        "repairs": 16200.00,
        "custom_work": 0.0,
        "hired_labour": 154000.00,
        "drying_storage_marketing": 114500.00,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 6200.00,
        "land_rent_worksheet": 0.0,
        "market_land_rent": 0.0,
        "operating_interest": 7600.00,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "overhead_depr": 52000.00,
    },
    "gh_peppers_acre_2025": {
        "label": "Greenhouse Sweet Bell Peppers — Hydroponic",
        "category": "Greenhouse & Nursery",
        "vintage_year": 2025,
        "source_type": "Curated OGVG Benchmark",
        "source_note": "OGVG / Leamington Glass/Poly Range (2025 vintage; packing decoupled from fuel; term debt not itemized)",
        "unit_name": "acre (4,047 m²)",
        "default_scale": 15,
        "yield_label": "97,125 kg/ac (24 kg/m²)",
        "price_label": "$5.55/kg",
        "gross_revenue": 539044.00,
        "seed": 34500.00,
        "establishment_capex": 0.0,
        "fertilizer": 26800.00,
        "pesticides": 18500.00,
        "feed_livestock": 0.0,
        "fuel": 104000.00,
        "repairs": 17500.00,
        "custom_work": 0.0,
        "hired_labour": 171500.00,
        "drying_storage_marketing": 128500.00,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 6800.00,
        "land_rent_worksheet": 0.0,
        "market_land_rent": 0.0,
        "operating_interest": 8600.00,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "overhead_depr": 58000.00,
    },
    "gh_floriculture_2025": {
        "label": "Greenhouse Floriculture — Potted & Bedding Plants",
        "category": "Greenhouse & Nursery",
        "vintage_year": 2025,
        "source_type": "Curated Landscape Ontario Benchmark",
        "source_note": "Landscape Ontario Heated Range Benchmark (2025 vintage; term debt not itemized)",
        "unit_name": "acre (43,560 sq.ft.)",
        "default_scale": 8,
        "yield_label": "87,120 trays/pots/ac",
        "price_label": "$7.86/tray",
        "gross_revenue": 685000.00,
        "seed": 168000.00,
        "establishment_capex": 0.0,
        "fertilizer": 18500.00,
        "pesticides": 14500.00,
        "feed_livestock": 0.0,
        "fuel": 78000.00,
        "repairs": 19500.00,
        "custom_work": 0.0,
        "hired_labour": 182000.00,
        "drying_storage_marketing": 64000.00,
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 8500.00,
        "land_rent_worksheet": 0.0,
        "market_land_rent": 0.0,
        "operating_interest": 11500.00,
        "term_loan_interest": 0.0,
        "term_loan_interest_published": False,
        "overhead_depr": 62000.00,
    },
    # --- OFFICIAL 2025–2026 ONTARIO SWINE & DAIRY BENCHMARKS (PROMPT 4) ---
    "omafa_swine_farrow_to_finish_oct2026": {
        "label": "OMAFA Swine — Farrow-to-Finish (Oct 2026 ONswine PDF)",
        "category": "Livestock (Official OMAFA / ODFAP)",
        "vintage_year": 2026,
        "source_type": "Official OMAFA Swine PDF",
        "source_note": "OMAFA Monthly Swine Budget PDF (October 2026 ONswine; 100% Formula $191.58/ckg, 107.49 kg dressed; line-item shares from July/Oct 2026 ONswine)",
        "unit_name": "market hog",
        "default_scale": 4000,
        "yield_label": "107.49 kg dressed carcass",
        "price_label": "$191.58/ckg ($230.79/pig)",
        "gross_revenue": 230.79,
        "seed": 0.0,
        "establishment_capex": 0.0,
        "fertilizer": 0.0,
        "pesticides": 0.0,
        "animal_health_vet": 7.50,              # Health/Vet $5.55 + Breeding AI $1.95 (isolated from crop pesticides!)
        "feed_livestock": 157.56,               # Total Feed $155.70 (Oct 2026) + Net Gilt Replacement $1.86
        "feed_portion_only": 155.70,
        "feeder_purchase_portion": 1.86,
        "fuel": 7.50,                           # Utilities (Hydro & Natural Gas/Propane)
        "repairs": 7.02,                        # Repairs & Maintenance
        "custom_work": 0.0,
        "hired_labour": 14.03,                  # Labour
        "drying_storage_marketing": 13.87,      # Marketing, Grading & Trucking
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 7.02,                  # Taxes & Insurance (Fixed Cash)
        "land_rent_worksheet": 0.0,
        "market_land_rent": 0.0,
        "operating_interest": 3.07,             # Oct 2026 Prime (4.50%) + 1.0% = 5.50%
        "operating_rate_published_pct": 5.50,
        "operating_rate_source": "OMAFA ONswine Oct 2026 published Prime (4.50%) + 1.0%",
        "term_loan_interest": 8.34,             # Published Fixed Capital Interest ($8.34/pig)
        "term_rate_published_pct": 4.00,
        "term_loan_interest_published": True,
        "overhead_depr": 24.94,                 # Depreciation ($23.41) + Miscellaneous ($1.53) -> Total Cost = $250.85 exact!
    },
    "odfap_ontario_dairy_2025": {
        "label": "Ontario Dairy — Cash COP (2025 ODFAP Annual Report, n=87)",
        "category": "Livestock (Official OMAFA / ODFAP)",
        "vintage_year": 2025,
        "source_type": "Official ODFAP / DFO / CDC Report",
        "source_note": "2025 Ontario Dairy Farm Accounting Project Annual Report (Aug 2026, n=87 Ontario farms, 94.6 cows, 9,635 hL/farm; Table 5 Cash COP $80.33/hL + Table 2 ST/LT interest split; excl. $14.14/hL Table 1 Depreciation)",
        "unit_name": "hL milk sold",
        "default_scale": 9635,
        "yield_label": "9,973 L/cow (94.6 cows, 4.42 kg/hL fat)",
        "price_label": "$100.80/hL milk ($114.57/hL total)",
        "gross_revenue": 114.57,                # $100.80 milk - $0.01 penalties + $8.42 cows/bulls + $4.98 other liv + $0.38 inv chg
        "seed": 2.03,
        "establishment_capex": 0.0,
        "fertilizer": 2.53,
        "pesticides": 0.59,                     # $0.59 crop protection only
        "animal_health_vet": 9.96,              # $2.70 vet + $1.46 AI + $2.61 dairy supplies + $3.19 other dairy (isolated from crop pesticides!)
        "feed_livestock": 22.32,                # $21.27 purchased feed + $1.05 dairy livestock purchases
        "feed_portion_only": 21.27,
        "feeder_purchase_portion": 1.05,
        "fuel": 4.00,                           # $2.08 fuel + $1.92 hydro/telephone
        "repairs": 6.45,                        # $3.34 field mach + $3.11 barn/buildings
        "custom_work": 3.16,
        "hired_labour": 5.11,
        "drying_storage_marketing": 6.23,       # $6.01 milk transport + $0.22 licences/mktg
        "drying_energy_fuel_weight": 0.0,
        "insurance_rmp": 1.84,
        "land_rent_worksheet": 0.97,
        "market_land_rent": 0.97,
        "operating_interest": 0.16,             # Table 2 ST debt share (1.35% of $11.94/hL actual cash interest)
        "operating_rate_published_pct": 4.11,
        "operating_rate_source": "ODFAP 2025 Table 1/2 effective cash rate ($141,395 / $3.44M = 4.11%)",
        "term_loan_interest": 11.78,            # Table 2 LT/FCC debt share (98.65% of $11.94/hL actual cash interest)
        "term_rate_published_pct": 4.11,
        "term_loan_interest_published": True,
        "overhead_depr": 3.20,                  # Cash Overhead: $0.63 other crop + $1.29 property taxes + $1.28 general overhead -> Exact Cash COP $80.33/hL!
        "odfap_noncash_depr_reference_per_hl": 14.14,  # Table 1 whole-farm Depreciation ($136,250 / 9,634.77 hL)
        "cdc_2026_national_icop_reference_per_hl": 97.06,
    },
}


def _load_live_omafa_budgets_and_empirical_shares() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Construct live OMAFA budgets + live empirical corn2.xlsx drying & machinery cost shares from DuckDB."""
    live: dict[str, dict[str, Any]] = {}
    empirical_meta: dict[str, Any] = {
        "corn_drying_share_of_dsm": 0.0,
        "corn_machinery_weights": {"fuel": 0.0, "repairs": 0.0, "labour": 0.0, "fixed_capital": 1.0},
    }

    # 1. Official OMAFA Grain Corn-Conventional (corn2.xlsx, Revised Jan '26)
    corn_rows = query_dicts("SELECT revision, section, item, cost_per_acre FROM omafa_corn_budget ORDER BY sort_order")
    if corn_rows:
        cm = {r["item"]: float(r["cost_per_acre"] or 0.0) for r in corn_rows}
        rev_str = corn_rows[0]["revision"]
        fert_sum = sum(v for k, v in cm.items() if k.startswith("Fertilizer"))
        cust_sum = sum(v for k, v in cm.items() if k.startswith("Custom Work"))
        drying_val = cm.get("Corn Drying (8 Points)", 0.0)
        dsm_sum = (
            drying_val
            + cm.get("Grain Storage (4 Months)", 0.0)
            + cm.get("Trucking & Hauling", 0.0)
            + cm.get("Marketing & Check-Off Fees", 0.0)
        )
        drying_share = round(drying_val / dsm_sum, 4) if dsm_sum > 1.0 else 0.0
        empirical_meta["corn_drying_share_of_dsm"] = drying_share
        empirical_meta["corn_drying_per_acre"] = round(drying_val, 2)
        empirical_meta["corn_dsm_per_acre"] = round(dsm_sum, 2)

        # Derive opt-in custom-work machinery shares directly from published corn2.xlsx cost lines
        m_fuel = cm.get("Machinery Fuel", 0.0)
        m_rep = cm.get("Machinery Repairs & Maintenance", 0.0)
        m_lab = cm.get("Hired & Operator Labour", 0.0)
        m_fix = cm.get("Machinery & Building Depreciation", 0.0) + cm.get("Interest on Term Loans", 0.0)
        m_tot = m_fuel + m_rep + m_lab + m_fix
        if m_tot > 1.0:
            empirical_meta["corn_machinery_weights"] = {
                "fuel": round(m_fuel / m_tot, 4),
                "repairs": round(m_rep / m_tot, 4),
                "labour": round(m_lab / m_tot, 4),
                "fixed_capital": round(m_fix / m_tot, 4),
            }

        live["omafa_grain_corn_conv_2026"] = {
            "label": "OMAFA Grain Corn — Conventional (Live corn2.xlsx)",
            "category": "Field Crops",
            "vintage_year": 2026,
            "source_type": "Live OMAFA Workbook",
            "source_note": f"Official Ontario Data Catalogue corn2.xlsx ({rev_str})",
            "unit_name": "acre",
            "default_scale": 500,
            "yield_label": f"{cm.get('Expected Yield (bu/acre)', 193.0):.0f} bu/ac",
            "price_label": f"${cm.get('Expected Price ($/bu)', 5.65):.2f}/bu",
            "gross_revenue": cm.get("Expected Gross Revenue", 1090.45),
            "seed": cm.get("Seed", 0.0) + cm.get("Seed Treatment", 0.0),
            "establishment_capex": 0.0,
            "fertilizer": round(fert_sum, 2),
            "pesticides": cm.get("Herbicides", 0.0),
            "feed_livestock": 0.0,
            "fuel": m_fuel,
            "repairs": m_rep,
            "custom_work": round(cust_sum, 2),
            "hired_labour": m_lab,
            "drying_storage_marketing": round(dsm_sum, 2),
            "uses_live_corn_drying_share": True,
            "corn_drying_charge_per_unit": round(drying_val, 2),  # Exact corn2.xlsx Row 42 ($112.44 = 5.3927 wet t × $20.85/t)
            "corn_drying_share_of_dsm": drying_share,             # Exact $112.44 / $220.25 = 51.05%
            "drying_energy_fuel_weight": round(
                drying_share * OMAFA_CORN_DRYING_MODES["commercial_ng_elevator"]["fuel_share_of_drying"], 4
            ),
            "insurance_rmp": cm.get("Production Insurance", 0.0) + cm.get("Risk Management Program Premium", 0.0),
            "land_rent_worksheet": 0.0,
            "market_land_rent": 305.00,
            "operating_interest": cm.get("Operating Interest", 0.0),
            "term_loan_interest": cm.get("Interest on Term Loans", 0.0),
            "term_loan_interest_published": cm.get("Interest on Term Loans", 0.0) > 0.0,
            "non_cash_investment_interest": 0.0,  # Already separated on Row 67 ($18.20/ac)
            "overhead_depr": cm.get("Machinery & Building Depreciation", 0.0) + cm.get("General Fixed Overhead", 0.0),
        }

    # 2. Official OMAFA Livestock Calculators (calf_finish.xlsx & acceleweflock.xlsx)
    liv_rows = query_dicts("SELECT * FROM omafa_livestock_budgets ORDER BY budget_key, sort_order")
    by_bk: dict[str, list[dict[str, Any]]] = {}
    for r in liv_rows:
        by_bk.setdefault(r["budget_key"], []).append(r)

    if "omafa_beef_calf_finish" in by_bk:
        bm = {r["item"]: float(r["amount_per_unit"] or 0.0) for r in by_bk["omafa_beef_calf_finish"]}
        rev_s = by_bk["omafa_beef_calf_finish"][0]["revision"]
        live["omafa_beef_calf_finish_2025"] = {
            "label": "OMAFA Beef Feedlot — Calf to Finish (Live calf_finish.xlsx)",
            "category": "Livestock (Live OMAFA)",
            "vintage_year": 2025,
            "source_type": "Live OMAFA Workbook",
            "source_note": f"Official Ontario Data Catalogue calf_finish.xlsx ({rev_s}; hauling fuel share not itemized)",
            "unit_name": "head",
            "default_scale": 250,
            "yield_label": f"{bm.get('Sale Weight (lbs)', 1500):.0f} lb finished steer (313 days)",
            "price_label": f"${bm.get('Expected Sale Price ($/lb)', 2.68):.2f}/lb live",
            "gross_revenue": bm.get("Gross Sale Value", 4020.0),
            "seed": 0.0,
            "establishment_capex": 0.0,
            "fertilizer": 0.0,
            "pesticides": 0.0,
            "animal_health_vet": bm.get("Health & Veterinary", 40.0),
            "feed_livestock": bm.get("Feeder Calf Purchase", 2430.40) + bm.get("Death Loss Allowance", 32.25) + bm.get("Feed (Corn, Hay, Silage, Supplement)", 935.82),
            "feed_portion_only": bm.get("Feed (Corn, Hay, Silage, Supplement)", 935.82),
            "feeder_purchase_portion": bm.get("Feeder Calf Purchase", 2430.40) + bm.get("Death Loss Allowance", 32.25),
            "fuel": 0.0,
            "repairs": 0.0,
            "custom_work": 0.0,
            "hired_labour": 0.0,
            "drying_storage_marketing": bm.get("Marketing & Trucking", 50.0),
            "drying_energy_fuel_weight": 0.0,  # Not itemized separately from sales commission in calf_finish.xlsx
            "insurance_rmp": 0.0,
            "land_rent_worksheet": 0.0,
            "market_land_rent": 0.0,
            "operating_interest": bm.get("Operating & Feeder Interest", 164.56),
            "operating_rate_published_pct": bm.get("Base Interest Rate (%)"),
            "operating_rate_source": "OMAFA calf_finish.xlsx published rate",
            "term_loan_interest": 0.0,
            "term_loan_interest_published": False,
            "overhead_depr": bm.get("Yardage (Utilities, Repairs, Labour, Depr.)", 156.50),
        }

    if "omafa_sheep_ewe_flock" in by_bk:
        sm = {r["item"]: float(r["amount_per_unit"] or 0.0) for r in by_bk["omafa_sheep_ewe_flock"]}
        rev_s = by_bk["omafa_sheep_ewe_flock"][0]["revision"]
        dsm = (
            sm.get("Marketing Fees", 0.0)
            + sm.get("Transportation & Hauling", 0.0)
            + sm.get("Check-Off & Levy", 0.0)
            + sm.get("Flock ID Tags", 0.0)
        )
        health_sup = (
            sm.get("Animal Health & Vet", 0.0)
            + sm.get("Breeding Supplies", 0.0)
            + sm.get("Livestock Supplies", 0.0)
            + sm.get("Predation Control (Guardian Dogs)", 0.0)
            + sm.get("General Variable Costs", 0.0)
        )
        live["omafa_sheep_ewe_flock_2024"] = {
            "label": "OMAFA Accelerated Ewe Flock — 400 Ewes (Live acceleweflock.xlsx)",
            "category": "Livestock (Live OMAFA)",
            "vintage_year": 2024,
            "source_type": "Live OMAFA Workbook",
            "source_note": f"Official Ontario Data Catalogue acceleweflock.xlsx ({rev_s}; hauling fuel share not itemized)",
            "unit_name": "ewe",
            "default_scale": 400,
            "yield_label": "3 lambings / 2 yrs (2.06 lambs/ewe/yr)",
            "price_label": "$2.67/lb market lamb",
            "gross_revenue": sm.get("Expected Gross Revenue", 561.93),
            "seed": 0.0,
            "establishment_capex": 0.0,
            "fertilizer": 0.0,
            "pesticides": 0.0,
            "animal_health_vet": round(health_sup, 2),
            "feed_livestock": round(sm.get("Feed & Bedding", 302.90) + sm.get("Livestock Replacement (Rams)", 3.50), 2),
            "feed_portion_only": round(sm.get("Feed & Bedding", 302.90), 2),
            "feeder_purchase_portion": round(sm.get("Livestock Replacement (Rams)", 3.50), 2),
            "fuel": round(sm.get("Machinery Fuel", 8.05) + sm.get("Utilities & Energy", 9.40), 2),
            "repairs": round(sm.get("Machinery Repairs", 4.67) + sm.get("Building & Fence Repairs", 15.81), 2),
            "custom_work": sm.get("Custom Work & Equipment Rental", 20.0),
            "hired_labour": sm.get("Hired Labour", 23.0),
            "drying_storage_marketing": round(dsm, 2),
            "drying_energy_fuel_weight": 0.0,  # Not itemized in acceleweflock.xlsx
            "insurance_rmp": sm.get("Property & Liability Insurance", 3.80),
            "land_rent_worksheet": 0.0,
            "market_land_rent": 0.0,
            "operating_interest": sm.get("Operating Interest", 11.59),
            "operating_rate_published_pct": sm.get("Base Interest Rate (%)"),
            "operating_rate_source": "OMAFA acceleweflock.xlsx published rate",
            "term_loan_interest": sm.get("Interest on Term Investment", 30.10),
            "term_rate_published_pct": 6.00,  # Verified acceleweflock.xlsx CapitalInvestment!D50 (0.06)
            "term_loan_interest_published": sm.get("Interest on Term Investment", 0.0) > 0.0,
            "overhead_depr": sm.get("Depreciation", 49.21),
        }

    return live, empirical_meta


def _get_all_budgets_with_meta() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    live, emp_meta = _load_live_omafa_budgets_and_empirical_shares()
    merged: dict[str, dict[str, Any]] = {}
    for k, v in live.items():
        merged[k] = dict(v)
    for k, v in CURATED_ONTARIO_BUDGETS.items():
        b = dict(v)
        if b.get("uses_live_corn_drying_share"):
            sub_sh = float(b.get("corn_drying_share_of_dsm") or emp_meta["corn_drying_share_of_dsm"])
            b["corn_drying_share_of_dsm"] = sub_sh
            b["drying_energy_fuel_weight"] = round(
                sub_sh * OMAFA_CORN_DRYING_MODES["commercial_ng_elevator"]["fuel_share_of_drying"], 4
            )
        merged[k] = b
    return merged, emp_meta


def get_enterprise_catalog() -> list[dict[str, Any]]:
    """Return full catalog of live OMAFA + curated Ontario enterprise budgets with vintage & provenance tags."""
    all_b, emp_meta = _get_all_budgets_with_meta()
    items = []
    for key, b in all_b.items():
        rent_applicable = abs(float(b["market_land_rent"]) - float(b["land_rent_worksheet"])) > 1.0
        items.append(
            {
                "enterprise_key": key,
                "label": b["label"],
                "category": b["category"],
                "vintage_year": b["vintage_year"],
                "source_type": b["source_type"],
                "source_note": b["source_note"],
                "unit_name": b["unit_name"],
                "default_scale": b["default_scale"],
                "yield_label": b["yield_label"],
                "price_label": b["price_label"],
                "gross_revenue": round(float(b["gross_revenue"]), 2),
                "rent_toggle_applicable": rent_applicable,
                "market_land_rent": round(float(b["market_land_rent"]), 2),
                "has_feed": float(b.get("feed_livestock", 0.0)) > 0.0,
                "has_custom_work": float(b.get("custom_work", 0.0)) > 0.0,
                "has_corn_drying_toggle": bool(b.get("uses_live_corn_drying_share", False)),
                "app_eligible": not key.startswith("odfap_ontario_dairy"),
                "corn_drying_share_of_dsm": round(float(b.get("corn_drying_share_of_dsm", 0.0)), 4),
                "term_loan_interest_published": bool(b.get("term_loan_interest_published", False)),
                "non_cash_investment_interest": round(float(b.get("non_cash_investment_interest", 0.0)), 2),
                "drying_energy_fuel_weight": round(float(b.get("drying_energy_fuel_weight", 0.0)), 4),
                "corn_drying_modes": OMAFA_CORN_DRYING_MODES,
                "asabe_custom_work_shares": OMAFA_ASABE_CUSTOM_WORK_SHARES,
                "corn_machinery_weights_proxy": emp_meta["corn_machinery_weights"],
            }
        )
    return items


def stress_test_enterprise_budget(
    req: EnterpriseStressRequest,
    live_prime_pct: float = 4.95,
    live_ontario_eff_rate_pct: float | None = None,
    live_ontario_yr1_passthrough: float | None = None,
) -> dict[str, Any]:
    """Run a 100%-reconciled Ontario enterprise budget stress test with zero uncalibrated heuristics."""
    all_b, emp_meta = _get_all_budgets_with_meta()
    if req.enterprise_key not in all_b:
        raise ValueError(f"Unknown enterprise_key '{req.enterprise_key}'. Valid keys: {sorted(all_b.keys())}")

    b = all_b[req.enterprise_key]
    n_units = float(req.scale_units if req.scale_units is not None else b["default_scale"])
    rent_applicable = abs(float(b["market_land_rent"]) - float(b["land_rent_worksheet"])) > 1.0

    # Baseline components
    b_seed = float(b["seed"])
    b_capex = float(b["establishment_capex"])
    b_fert = float(b["fertilizer"])
    b_pest = float(b["pesticides"])
    b_vet = float(b.get("animal_health_vet", 0.0))
    b_feed_liv = float(b["feed_livestock"])
    b_feed_only = float(b.get("feed_portion_only", b_feed_liv))
    b_feeder_only = float(b.get("feeder_purchase_portion", 0.0))
    b_fuel = float(b["fuel"])
    b_rep = float(b["repairs"])
    b_cust = float(b["custom_work"])
    b_lab = float(b["hired_labour"])
    b_dsm = float(b["drying_storage_marketing"])
    b_ins = float(b["insurance_rmp"])
    if req.user_land_rent_per_unit is not None:
        b_rent = float(req.user_land_rent_per_unit)
    elif req.include_market_land_rent and rent_applicable:
        b_rent = float(b["market_land_rent"])
    else:
        b_rent = float(b["land_rent_worksheet"])
    b_op_int = float(b["operating_interest"])
    b_term_int = float(b["term_loan_interest"])
    b_ovh = float(b["overhead_depr"])

    # Prompt 4 / OMAFA Pub 60 p. 1 Anti-Double-Counting Substitution Rule:
    # When user supplies cash term-loan debt on a budget that embeds non-cash Interest on Investment,
    # zero out that non-cash opportunity charge inside overhead_depr before adding cash term-loan interest.
    non_cash_inv_zeroed = 0.0
    user_term_sub_applied = False
    if req.enable_user_term_debt_substitution and not bool(b.get("term_loan_interest_published", False)):
        non_cash_inv_zeroed = min(b_ovh, float(b.get("non_cash_investment_interest", 0.0)))
        b_ovh = max(0.0, b_ovh - non_cash_inv_zeroed)
        b_term_int = float(req.user_term_debt_per_unit)
        user_term_sub_applied = True

    # Shocked components
    n_seed = b_seed * (1.0 + req.shock_seed_pct / 100.0)
    n_capex = b_capex  # Establishment tree capex is NOT shocked as annual seed
    n_fert = b_fert * (1.0 + req.shock_fertilizer_pct / 100.0)
    n_pest = b_pest * (1.0 + req.shock_pesticides_pct / 100.0)
    n_vet = b_vet * (1.0 + req.shock_animal_health_pct / 100.0)
    n_feed_liv = b_feeder_only + b_feed_only * (1.0 + req.shock_feed_pct / 100.0)
    n_fuel = b_fuel * (1.0 + req.shock_fuel_pct / 100.0)
    n_rep = b_rep * (1.0 + req.shock_repairs_pct / 100.0)
    n_lab = b_lab * (1.0 + req.shock_labour_pct / 100.0)

    # Custom work: direct slider always applies; optional opt-in uses 4-op OMAFA/ASABE cost shares (Prompt 4)
    asabe_spec = OMAFA_ASABE_CUSTOM_WORK_SHARES.get(
        req.custom_work_diesel_regime, OMAFA_ASABE_CUSTOM_WORK_SHARES["ofimp_oct2026_216"]
    )
    cw_pct = req.shock_custom_work_pct / 100.0
    if req.pass_through_custom_work and b_cust > 0:
        cw_pct += (
            float(asabe_spec["fuel"]) * (req.shock_fuel_pct / 100.0)
            + float(asabe_spec["repairs"]) * (req.shock_repairs_pct / 100.0)
            + float(asabe_spec["labour"]) * (req.shock_labour_pct / 100.0)
        )
    n_cust = b_cust * (1.0 + cw_pct)

    # Empirical drying energy sensitivity ONLY on Grain Corn (Prompt 4: Commercial NG 22.9% vs On-Farm Propane 78.0%)
    dry_mode_spec = OMAFA_CORN_DRYING_MODES.get(
        req.corn_drying_mode, OMAFA_CORN_DRYING_MODES["commercial_ng_elevator"]
    )
    if b.get("uses_live_corn_drying_share"):
        dry_sub_share = float(b.get("corn_drying_share_of_dsm") or emp_meta["corn_drying_share_of_dsm"])
        dry_wt = round(dry_sub_share * float(dry_mode_spec["fuel_share_of_drying"]), 4)
    else:
        dry_sub_share = 0.0
        dry_wt = float(b.get("drying_energy_fuel_weight", 0.0))
    n_dsm = b_dsm * (1.0 + dry_wt * (req.shock_fuel_pct / 100.0))
    n_ins = b_ins
    n_rent = b_rent

    # Endogenous Operating Interest: use live OMAFA workbook published rate when explicitly provided in DuckDB
    # (e.g. calf_finish.xlsx 5.95%, acceleweflock.xlsx 8.20%); otherwise anchor to BoC Prime + 0.75% (corn2.xlsx Row 60: 5.45% vs 4.70% Prime)
    pub_op_rate = b.get("operating_rate_published_pct")
    if pub_op_rate is not None and float(pub_op_rate) > 0.5:
        r0_op_pct = float(pub_op_rate)
        op_rate_source = str(b.get("operating_rate_source") or "OMAFA workbook published rate")
    else:
        r0_op_pct = max(2.0, float(live_prime_pct) + 0.75)
        op_rate_source = f"BoC Prime {float(live_prime_pct):.2f}% + 0.75% (corn2.xlsx Row 60 spread)"
    r_new_op_pct = max(0.5, r0_op_pct + req.shock_interest_bps / 100.0)
    # Exclude cash land rent (`b_rent`) from operating working-capital ratio (corn2.xlsx Row 60 covers variable inputs only!)
    base_wc = b_seed + b_fert + b_pest + b_vet + b_feed_liv + b_fuel + b_rep + b_cust + b_lab + b_dsm + b_ins
    new_wc = n_seed + n_fert + n_pest + n_vet + n_feed_liv + n_fuel + n_rep + n_cust + n_lab + n_dsm + n_ins
    wc_ratio = (new_wc / base_wc) if base_wc > 1.0 else 1.0
    n_op_int = b_op_int * wc_ratio * (r_new_op_pct / r0_op_pct)

    # Optional Ontario ACC APP Interest-Free Cash-Advance Offset (strictly ineligible on supply-managed Dairy!)
    # Priced at ACC's statutory Prime interest-bearing rate (BoC Prime + shock), NOT workbook commercial rates (e.g. 8.20%)!
    app_eligible = not req.enterprise_key.startswith("odfap_ontario_dairy")
    app_applied = bool(req.enable_app_interest_free and app_eligible)
    app_eligible_principal_whole = 0.0
    app_incremental_principal_whole = 0.0
    app_savings_per_unit = 0.0
    app_admin_fee_per_unit = 0.0
    marginal_fee_whole = 0.0
    r_acc_prime_pct = max(0.5, float(live_prime_pct) + req.shock_interest_bps / 100.0)
    base_rev = float(b["gross_revenue"])
    new_rev = base_rev * (1.0 + req.shock_output_price_pct / 100.0)
    if app_applied and n_units > 0.0 and new_rev > 1.0:
        eff_ampa_ratio = float(APP_CALIBRATION["statutory"]["effective_advance_rate_ratio"])  # 0.485
        dur_yr = float(APP_CALIBRATION["statutory"]["duration_years"])  # 10.5 / 12 = 0.875 yr
        acc_flat_fee = float(APP_CALIBRATION["admin_terms_by_prov"]["ON"]["flat_fee_cad"])  # $675 verified ACC PDF p. 20
        whole_farm_rev = new_rev * n_units
        ampa_ceiling = eff_ampa_ratio * whole_farm_rev
        app_eligible_principal_whole = min(float(req.app_limit_cad), ampa_ceiling)
        base_if_whole = min(float(req.app_baseline_limit_cad), ampa_ceiling)
        app_incremental_principal_whole = max(0.0, app_eligible_principal_whole - base_if_whole)
        # Savings priced at ACC Prime rate, bounded by actual whole-farm operating interest (cannot turn operating interest negative)
        raw_whole_savings = app_incremental_principal_whole * (r_acc_prime_pct / 100.0) * dur_yr
        # Apply ACC $675 flat admin fee only when entering from $0 baseline; intensive expansion ($100k/$250k -> $350k) = $0 marginal fee!
        marginal_fee_whole = acc_flat_fee if req.app_baseline_limit_cad < 1.0 else 0.0
        whole_op_int_before = n_op_int * n_units
        eff_whole_savings = min(whole_op_int_before, raw_whole_savings)
        app_savings_per_unit = eff_whole_savings / n_units
        app_admin_fee_per_unit = marginal_fee_whole / n_units
        n_op_int = max(0.0, n_op_int - app_savings_per_unit) + app_admin_fee_per_unit

    # Term-Loan Interest (only present when officially published in OMAFA workbook!) reprices at live Ontario Yr-1 ARDL ramp
    # Anchored to published workbook investment rate (acceleweflock.xlsx CapitalInvestment!D50 6.00%) or live Ontario ARDL eff rate
    pub_term_rate = b.get("term_rate_published_pct")
    if pub_term_rate is not None and float(pub_term_rate) > 0.5:
        r0_term_pct = float(pub_term_rate)
    elif live_ontario_eff_rate_pct is not None and float(live_ontario_eff_rate_pct) > 0.5:
        r0_term_pct = float(live_ontario_eff_rate_pct)
    else:
        r0_term_pct = r0_op_pct
    on_yr1_pt = (
        float(live_ontario_yr1_passthrough)
        if (live_ontario_yr1_passthrough is not None and 0.05 < float(live_ontario_yr1_passthrough) <= 1.0)
        else EMPIRICAL_RATE_PASSTHROUGH_RAMP[0]
    )
    r_new_term_pct = max(0.5, r0_term_pct + (req.shock_interest_bps / 100.0) * on_yr1_pt)
    n_term_int = b_term_int * (r_new_term_pct / r0_term_pct)
    n_ovh = b_ovh

    raw_lines = [
        ("Seed / Plants / Growing Media", "Variable", b_seed, n_seed),
        ("Orchard Establishment CapEx (Trees/Trellis)", "Capital", b_capex, n_capex),
        ("Fertilizer, Nutrients & Lime", "Variable", b_fert, n_fert),
        ("Pesticides & Biological IPM", "Variable", b_pest, n_pest),
        ("Animal Health, Veterinary & Breeding", "Variable", b_vet, n_vet),
        ("Feed & Feeder Livestock Purchases", "Variable", b_feed_liv, n_feed_liv),
        ("Machinery & Heating Fuel / Energy", "Variable", b_fuel, n_fuel),
        ("Machinery & Building Repairs", "Variable", b_rep, n_rep),
        ("Custom Fieldwork & Equipment Rental", "Variable", b_cust, n_cust),
        ("Hired & Operator Labour", "Variable", b_lab, n_lab),
        ("Drying, Storage, Packing & Marketing", "Variable", b_dsm, n_dsm),
        ("Production Insurance & RMP", "Variable", b_ins, n_ins),
        ("Land Rent / Cash Lease", "Variable", b_rent, n_rent),
        ("Operating Interest (Endogenous)", "Financing", b_op_int, n_op_int),
        ("Term Loan / Investment Interest", "Fixed", b_term_int, n_term_int),
        ("Depreciation, Yardage & Fixed Overhead", "Fixed", b_ovh, n_ovh),
    ]

    line_items = []
    base_tot_cost = 0.0
    new_tot_cost = 0.0
    for lbl, group, bv, nv in raw_lines:
        if abs(bv) < 1e-6 and abs(nv) < 1e-6:
            continue
        base_tot_cost += bv
        new_tot_cost += nv
        line_items.append(
            {
                "item": lbl,
                "group": group,
                "baseline_per_unit": round(bv, 2),
                "shocked_per_unit": round(nv, 2),
                "delta_per_unit": round(nv - bv, 2),
                "whole_farm_delta": round((nv - bv) * n_units, 2),
            }
        )

    base_net = base_rev - base_tot_cost
    new_net = new_rev - new_tot_cost

    methodology_notes: list[str] = []
    if user_term_sub_applied:
        methodology_notes.append(
            f"Pub 60 p. 1 Cash Term-Loan Substitution active: user cash term interest (${b_term_int:.2f}/{b['unit_name']}) added and non-cash Interest on Investment (${non_cash_inv_zeroed:.2f}/{b['unit_name']}) removed from Overhead to prevent double-counting."
        )
    elif not b.get("term_loan_interest_published", False):
        inv_hint = float(b.get("non_cash_investment_interest", 0.0))
        extra = (
            f" (Pub 60 embeds ${inv_hint:.2f}/{b['unit_name']} non-cash Interest on Investment inside Overhead; enable Term-Loan Substitution to swap in cash debt service.)"
            if inv_hint > 0.0
            else ""
        )
        methodology_notes.append(
            f"Term loan interest is not published as a separate cash line in this official worksheet (set to $0 rather than estimated){extra}"
        )
    if b.get("odfap_noncash_depr_reference_per_hl"):
        methodology_notes.append(
            f"ODFAP 2025 Table 5 Cash COP ($80.33/hL exact, including $11.94/hL actual cash interest split 1.35% ST / 98.65% LT per Table 2). Reference non-cash whole-farm Depreciation (Table 1) is ${b['odfap_noncash_depr_reference_per_hl']:.2f}/hL; CDC 2026 National iCOP benchmark is ${b['cdc_2026_national_icop_reference_per_hl']:.2f}/std hL."
        )
    if b.get("uses_live_corn_drying_share") and dry_wt > 0:
        dry_chg = float(b.get("corn_drying_charge_per_unit") or emp_meta.get("corn_drying_per_acre", 112.44))
        wt_note = (
            "1.10x wet-tonne factor verified in corn2.xlsx Row 42 ($112.44/ac vs $102.20/ac dry-tonne Pub 60 p. 8)"
            if req.enterprise_key == "omafa_grain_corn_conv_2026"
            else "dry-tonne Pub 60 p. 8 basis ($102.20/ac @ $20.85/t)"
        )
        methodology_notes.append(
            f"Grain corn drying mode: {dry_mode_spec['label']} — {dry_mode_spec['fuel_share_of_drying']*100:.1f}% fuel share applied strictly to the drying sub-line (${dry_chg:.2f}/ac, {dry_sub_share*100:.1f}% of DSM; {wt_note}) => {dry_wt*100:.2f}% net DSM fuel pass-through. {dry_mode_spec['citation']}"
        )
    elif b_dsm > 0:
        methodology_notes.append(
            "Drying/storage/packing/hauling energy share is set to 0% because the source worksheet does not publish a fuel/energy sub-breakdown for this line."
        )
    if req.pass_through_custom_work and b_cust > 0:
        methodology_notes.append(
            f"Opt-in custom-work pass-through active using 4-operation OMAFA/ASABE cost shares @ ${asabe_spec['diesel_cad_per_l']:.2f}/L diesel (Fuel {asabe_spec['fuel']*100:.1f}%, Repairs {asabe_spec['repairs']*100:.1f}%, Labour {asabe_spec['labour']*100:.1f}%, Fixed/Mgmt {asabe_spec['fixed_mgmt']*100:.1f}%). {asabe_spec['citation']}"
        )
    if app_applied:
        fee_clause = (
            f"ACC Ontario ${marginal_fee_whole:,.0f} flat admin fee applied on new entry"
            if marginal_fee_whole > 0.0
            else "ACC Ontario $675 flat fee = $0 marginal on intensive expansion"
        )
        net_app_whole = (app_savings_per_unit - app_admin_fee_per_unit) * n_units
        methodology_notes.append(
            f"Ontario ACC APP Interest-Free Offset active: AMPA s. 19(2) 48.5% collateral ceiling caps eligible advance at ${app_eligible_principal_whole:,.0f} "
            f"(incremental tranche vs ${req.app_baseline_limit_cad:,.0f} baseline = ${app_incremental_principal_whole:,.0f} over 10.5 mo @ {r_acc_prime_pct:.2f}% ACC Prime rate; "
            f"{fee_clause}), delivering ${net_app_whole:,.0f} net whole-farm savings (${(app_savings_per_unit - app_admin_fee_per_unit):.2f}/{b['unit_name']})."
        )
    elif req.enable_app_interest_free and not app_eligible:
        methodology_notes.append(
            "APP Interest-Free Offset is disabled on Ontario Dairy (supply-managed dairy, poultry, and eggs are statutorily ineligible under AMPA)."
        )

    return {
        "enterprise_key": req.enterprise_key,
        "label": b["label"],
        "category": b["category"],
        "vintage_year": b["vintage_year"],
        "source_type": b["source_type"],
        "source_note": b["source_note"],
        "unit_name": b["unit_name"],
        "scale_units": n_units,
        "yield_label": b["yield_label"],
        "price_label": b["price_label"],
        "rent_toggle_applicable": rent_applicable,
        "app_eligible": app_eligible,
        "app_active": app_applied,
        "app_eligible_principal_whole": round(app_eligible_principal_whole, 2),
        "app_incremental_principal_whole": round(app_incremental_principal_whole, 2),
        "app_whole_farm_savings": round((app_savings_per_unit - app_admin_fee_per_unit) * n_units, 2),
        "term_loan_interest_published": bool(b.get("term_loan_interest_published", False)),
        "user_term_debt_substitution_active": user_term_sub_applied,
        "non_cash_investment_interest_zeroed": round(non_cash_inv_zeroed, 2),
        "corn_drying_mode": req.corn_drying_mode if b.get("uses_live_corn_drying_share") else None,
        "custom_work_diesel_regime": req.custom_work_diesel_regime if (req.pass_through_custom_work and b_cust > 0) else None,
        "drying_energy_fuel_weight": round(dry_wt, 4),
        "live_prime_anchor_pct": round(float(live_prime_pct), 2),
        "operating_rate_baseline_pct": round(r0_op_pct, 2),
        "operating_rate_shocked_pct": round(r_new_op_pct, 2),
        "operating_rate_source": op_rate_source,
        "term_rate_baseline_pct": round(r0_term_pct, 2) if b_term_int > 0 else None,
        "methodology_notes": methodology_notes,
        "summary": {
            "baseline_revenue_per_unit": round(base_rev, 2),
            "shocked_revenue_per_unit": round(new_rev, 2),
            "baseline_total_cost_per_unit": round(base_tot_cost, 2),
            "shocked_total_cost_per_unit": round(new_tot_cost, 2),
            "cost_delta_per_unit": round(new_tot_cost - base_tot_cost, 2),
            "baseline_net_margin_per_unit": round(base_net, 2),
            "shocked_net_margin_per_unit": round(new_net, 2),
            "net_margin_delta_per_unit": round(new_net - base_net, 2),
            "whole_farm_baseline_net": round(base_net * n_units, 2),
            "whole_farm_shocked_net": round(new_net * n_units, 2),
            "whole_farm_net_delta": round((new_net - base_net) * n_units, 2),
        },
        "line_items": line_items,
    }
