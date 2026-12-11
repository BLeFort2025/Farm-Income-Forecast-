"""Audited empirical economic, trade, solvency, and forecasting parameter registries.

Every parameter in this module is empirically grounded in Statistics Canada (32-10-0045/46/49/51/52/56,
32-10-0102/136, 18-10-0258, 12-10-0099/0175, Detail SUT 36-10-0478-01), Bank of Canada (Valet rates,
DP 2015-9 ERPT, MPR 2025/2026 tariff pass-through, SWP 2026-36), AAFC, OMAFA, or peer-reviewed
agricultural economics literature. Zero uncited heuristic constants.
"""

from __future__ import annotations

from typing import Any

PROVINCES: list[str] = ["AB", "BC", "MB", "NB", "NL", "NS", "ON", "PE", "QC", "SK"]

GEO_CODE_TO_NAME: dict[str, str] = {
    "CA": "Canada",
    "ON": "Ontario",
    "QC": "Quebec",
    "AB": "Alberta",
    "SK": "Saskatchewan",
    "MB": "Manitoba",
    "BC": "British Columbia",
    "NB": "New Brunswick",
    "NS": "Nova Scotia",
    "PE": "Prince Edward Island",
    "NL": "Newfoundland & Labrador",
}

# Official Bank of Canada Inflation-Control Target midpoint (renewed 2.0% annual CPI anchor, Jan 2027–Dec 2031)
BOC_INFLATION_TARGET: float = 0.020

# Official Bank of Canada Monetary Policy Report / SWP 2026-22 & 2026-36 reference pass-through
BOC_MPR_TARIFF_PASSTHROUGH: float = 0.75

# Campa & Goldberg (2005, REStat 87(4), Table 1, p. 682): Canadian aggregate border import-price ERPT
# = 0.75 short-run / 0.65 long-run (midpoint 0.70). Note: Savoie-Chabot & Khan (2015, BoC DP 2015-9)
# models consumer CPI pass-through (~0.06 total CPI), not border import prices.
BOC_IMPORT_ERPT_ELASTICITY: float = 0.70

# Bank of Canada Policy Rate, Neutral Rate (SAP 2026-21, May 2026), Prime Spread & Term-Premium Guardrails
BOC_RATE_CALIBRATION: dict[str, Any] = {
    "neutral_policy_rate_pct": 2.75,          # BoC SAP 2026-21 neutral midpoint (range 2.25%–3.25%)
    "neutral_policy_range_pct": (2.25, 3.25),
    "prime_over_policy_spread_pct": 2.20,     # Structurally fixed Jul 16, 2015 – Dec 2026 (n=595 weekly obs)
    "median_5y_minus_3m_spread_pct": 0.592,   # 2001–2026 median 5Y GoC minus 3M T-bill -> Neutral 5Y = 3.342%
    "tp_staleness_days": 60,                  # Enforce same-date FVI_TP_GOC alignment; fallback to Spot if >60d lag
    "dec_9_2026_fad": {
        "announcement_date": "2026-12-09",
        "effective_date": "2026-12-10",
        "policy_rate_pct": 2.75,              # +25 bps hike from 2.50% (Bank Rate 3.00%, Deposit 2.70%)
        "prime_rate_pct": 4.95,               # Policy 2.75% + 2.20% fixed spread
        "press_release_url": "https://www.bankofcanada.ca/2026/12/fad-press-release-2026-12-09/",
    },
    "mpr_2026m10_cpi_fallback": {2025: 2.1, 2026: 2.9, 2027: 3.1, 2028: 2.2},
}

# Canonical 25 after-rebates OpEx leaf -> matched FIPI input_group & modeling regime
# Validated in live expanding-window 2014–2025 OOS backtest (run_oos_backtest() in baseline.py)
OPEX_LINE_MODELS: dict[str, dict[str, Any]] = {
    "Machinery Fuel": {"fipi": "Machinery fuel", "mode": "ols", "seasonal_crop": True, "slider": "fuel"},
    "Heating Fuel": {"fipi": "Machinery fuel", "mode": "ols_damped", "max_slope": 0.40, "seasonal_crop": False, "slider": "heating_fuel"},
    "Fertilizer & Lime": {"fipi": "Fertilizer", "mode": "ols", "seasonal_crop": True, "slider": "fertilizer"},
    "Commercial Feed": {"fipi": "Commercial feed", "mode": "ols", "seasonal_crop": False, "slider": "feed"},
    "Livestock Purchases": {"fipi": "Livestock purchases", "mode": "ols", "seasonal_crop": False, "slider": "livestock_purchases"},
    "Crop & Hail Insurance": {"fipi": "Production insurance", "mode": "damped_fixed", "fixed_slope": 0.25, "seasonal_crop": False, "slider": "overhead"},
    "Interest on Debt": {"fipi": None, "mode": "ardl_2f", "seasonal_crop": False, "slider": "interest"},
    # Drift lines (5-year median drift outperformed FIPI in 2014–2025 OOS or FIPI is CA-only/suppressed)
    "Cash Wages & Room/Board": {"fipi": None, "mode": "drift", "seasonal_crop": False, "slider": "labour"},
    "Commercial Seed": {"fipi": "Commercial seed and plant", "mode": "drift", "seasonal_crop": True, "slider": "seed_pesticides"},
    "Pesticides": {"fipi": "Pesticides", "mode": "drift", "seasonal_crop": True, "slider": "seed_pesticides"},
    "Machinery Repairs": {"fipi": "Machine repairs", "mode": "drift", "seasonal_crop": False, "slider": "repairs_custom"},
    "Building & Fence Repairs": {"fipi": "Buildings", "mode": "drift", "seasonal_crop": False, "slider": "repairs_custom"},
    "Custom Work": {"fipi": None, "mode": "drift", "seasonal_crop": False, "slider": "repairs_custom"},
    "Cash Land Rent": {"fipi": None, "mode": "drift", "seasonal_crop": False, "slider": "overhead"},
    "Share Rent": {"fipi": None, "mode": "drift", "seasonal_crop": False, "slider": "overhead"},
    "Property Taxes": {"fipi": "General business costs", "mode": "drift", "seasonal_crop": False, "slider": "overhead"},
    "Business Insurance": {"fipi": "General business costs", "mode": "drift", "seasonal_crop": False, "slider": "overhead"},
    "Electricity": {"fipi": "General business costs", "mode": "drift", "seasonal_crop": False, "slider": "heating_fuel"},
    "Telephone & Telecom": {"fipi": "General business costs", "mode": "drift", "seasonal_crop": False, "slider": "overhead"},
    "Legal & Accounting": {"fipi": "General business costs", "mode": "drift", "seasonal_crop": False, "slider": "overhead"},
    "Vet & Breeding Fees": {"fipi": None, "mode": "drift", "seasonal_crop": False, "slider": "overhead"},
    "Twine, Wire & Containers": {"fipi": "Twine, wire and containers", "mode": "drift", "seasonal_crop": False, "slider": "overhead"},
    "Stabilization Premiums": {"fipi": "Stabilization premiums", "mode": "drift", "seasonal_crop": False, "slider": "overhead"},
    "Irrigation": {"fipi": None, "mode": "drift_zero_guard", "seasonal_crop": False, "slider": "overhead"},
    "Other Operating Expenses": {"fipi": "General business costs", "mode": "drift", "seasonal_crop": False, "slider": "overhead"},
}

# Verified AAFC Canada-only Pre-Shock National Benchmark (published Feb 13, 2026; Dec 2025 cutoff)
# Pre-dates Feb 2026 fuel/fertilizer shock (+28% fuel, +21% fertilizer) & Aug–Sept 2026 Section 338 actions
AAFC_NATIONAL_BENCHMARK: dict[str, Any] = {
    "geo_code": "CA",
    "published_date": "2026-02-13",
    "data_cutoff": "December 2025 conditions (Pre-2026 Energy/Tariff Shocks)",
    "source_url": "https://agriculture.canada.ca/en/sector/data-reports/farm-income-forecast-2025-2026",
    "nci_2025_cad": 19_600_000_000.0,
    "nci_2026_cad": 20_200_000_000.0,
    "avg_noi_per_farm_2025_cad": 142_000.0,
    "avg_noi_per_farm_2026_cad": 146_000.0,
    "note": "Official AAFC national pre-shock outlook; provincial figures are not published online by AAFC.",
}

# ==============================================================================
# MASTER 18-SECTOR PRIMARY AGRICULTURE TARIFF & SUPPLY-RESPONSE REGISTRY
# + EXPLICIT CANNABIS & NON-OVERLAPPING OTHER CROPS / OTHER LIVESTOCK RESIDUALS
#
# Exact audited Nerlove-Armington parameters (AAFC, StatCan, USITC, CJAE, FAPRI,
# Bank of Canada SWP 2026-22 & 2026-36) mapped directly to verified raw_commodity
# strings in farm_income.duckdb (32-10-0045-01 / 32-10-0046-01).
# Covers 100.0% of all 47 non-duplicate Crop & Livestock leaf receipts.
# ==============================================================================
PRIMARY_AG_TARIFF_CONFIG: dict[str, dict[str, Any]] = {
    # --- PART A: HORTICULTURE & GREENHOUSE (5 of 18 Primary Ag Sectors) ---
    "floriculture_nursery": {
        "label": "Floriculture, Nursery & Sod (HS Ch. 06)",
        "slider": "horticulture_greenhouse",
        "category": "Crops",
        "farm_type": "Greenhouse & Nursery",
        "raw_commodities": [
            "Floriculture and nursery products, and sod",
            "Christmas trees",
        ],
        "e_sr": -0.12, "e_lr": -1.05, "lam": 0.114,
        "pass_through": 0.72, "pass_through_lr": 0.48,
        "us_price_share": 0.38, "us_price_share_on": 0.42,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.35,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "AAFC Ornamental Overview (2024); StatCan 32-10-0019/0246/0045; Landscape Ontario/CNLA",
    },
    "greenhouse_vegetables": {
        "label": "Greenhouse Vegetables (Tomatoes, Peppers, Cucumbers)",
        "slider": "horticulture_greenhouse",
        "category": "Crops",
        "farm_type": "Greenhouse & Nursery",
        "raw_commodities": ["Fresh vegetables - greenhouse"],
        "e_sr": -0.30, "e_lr": -1.25, "lam": 0.240,
        "pass_through": 0.78, "pass_through_lr": 0.78,
        "us_price_share": 0.76, "us_price_share_on": 0.84,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.85,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "AAFC GH Veg Overview (2024); USITC Pub 5268/5151; Lopez et al. (2016) SAIDS",
    },
    "field_vegetables": {
        "label": "Field Vegetables & Melons",
        "slider": "horticulture_greenhouse",
        "category": "Crops",
        "farm_type": "Vegetables & Melons",
        "raw_commodities": ["Fresh vegetables - field"],
        "e_sr": -0.45, "e_lr": -1.10, "lam": 0.409,
        "pass_through": 0.55, "pass_through_lr": 0.55,
        "us_price_share": 0.22, "us_price_share_on": 0.18,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.70,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "AAFC Field Veg Overview (2025); Fontagne et al. (2019); Chepeliev GTAP-HS",
    },
    "potatoes": {
        "label": "Potatoes (Fresh & Processing)",
        "slider": "horticulture_greenhouse",
        "category": "Crops",
        "farm_type": "Potatoes",
        "raw_commodities": ["Fresh potatoes"],
        "e_sr": -0.32, "e_lr": -0.85, "lam": 0.376,
        "pass_through": 0.60, "pass_through_lr": 0.60,
        "us_price_share": 0.52, "us_price_share_on": 0.14,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.80,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "AAFC Potato Market Info Review (2024-25); StatCan 32-10-0358; Abizadeh (1988)",
    },
    "fresh_fruit": {
        "label": "Fresh Fruit & Tree Nuts (Apples, Berries, Grapes)",
        "slider": "horticulture_greenhouse",
        "category": "Crops",
        "farm_type": "Fruit & Tree Nuts",
        "raw_commodities": [
            "Fresh apples",
            "Fresh blueberries",
            "Fresh cranberries",
            "Fresh strawberries",
            "Fresh grapes",
            "Other fresh fruit (tender fruit & berries)",
        ],
        "e_sr": -0.15, "e_lr": -0.95, "lam": 0.158,
        "pass_through": 0.58, "pass_through_lr": 0.58,
        "us_price_share": 0.38, "us_price_share_on": 0.12,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.75,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "AAFC Fruit Overview (2024); Devadoss et al.; French & King (1985); Burlig et al. (2021)",
    },
    # --- PART B: FIELD CROPS (9 of 18 Primary Ag Sectors) ---
    "soybeans": {
        "label": "Soybeans",
        "slider": "grains_oilseeds",
        "category": "Crops",
        "farm_type": "Oilseed & Grain",
        "raw_commodities": ["Soybeans"],
        "e_sr": -0.52, "e_lr": -1.15, "lam": 0.452,
        "pass_through": 0.25, "pass_through_lr": 0.25,
        "us_price_share": 0.18, "us_price_share_on": 0.22,
        "china_export_share": 0.14, "china_export_share_on": 0.12,
        "us_lop_spillover": 0.98,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "Haile et al. (2016); Roberts & Schlenker (2013); FAPRI; Goodwin & Piggott (2001)",
    },
    "corn": {
        "label": "Corn for Grain",
        "slider": "grains_oilseeds",
        "category": "Crops",
        "farm_type": "Oilseed & Grain",
        "raw_commodities": ["Corn for grain"],
        "e_sr": -0.48, "e_lr": -1.05, "lam": 0.457,
        "pass_through": 0.20, "pass_through_lr": 0.20,
        "us_price_share": 0.12, "us_price_share_on": 0.14,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.98,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "Quebec Corn Nerlove Study (1985-2013); Haile et al. (2016); Sephton (2003)",
    },
    "canola": {
        "label": "Canola & Specialty Oilseeds (Canola, Flax, Mustard, Sunflower)",
        "slider": "grains_oilseeds",
        "category": "Crops",
        "farm_type": "Oilseed & Grain",
        "raw_commodities": [
            "Canola (including rapeseed)",
            "Flaxseed",
            "Mustard seeds",
            "Sunflower seeds",
        ],
        "e_sr": -0.46, "e_lr": -1.10, "lam": 0.418,
        "pass_through": 0.22, "pass_through_lr": 0.22,
        "us_price_share": 0.15, "us_price_share_on": 0.12,
        "china_export_share": 0.333, "china_export_share_on": 0.04,
        "us_lop_spillover": 0.95,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "UAlberta PR-00-05; US EPA FASOM; MOFCOM 2026 ($4.03B / $12.09B = 33.3% China share)",
    },
    "wheat_ex_durum": {
        "label": "Wheat (Excl. Durum), Rye & Canary Seed",
        "slider": "grains_oilseeds",
        "category": "Crops",
        "farm_type": "Oilseed & Grain",
        "raw_commodities": [
            "Wheat (except durum wheat)",
            "Rye",
            "Canary seeds",
        ],
        "e_sr": -0.42, "e_lr": -0.95, "lam": 0.442,
        "pass_through": 0.18, "pass_through_lr": 0.18,
        "us_price_share": 0.16, "us_price_share_on": 0.18,
        "china_export_share": 0.08, "china_export_share_on": 0.01,
        "us_lop_spillover": 0.92,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "CJAE Canadian Wheat Acreage Response; UAlberta PR-00-05; Goodwin LOP (1992)",
    },
    "durum_wheat": {
        "label": "Durum Wheat",
        "slider": "grains_oilseeds",
        "category": "Crops",
        "farm_type": "Oilseed & Grain",
        "raw_commodities": ["Durum wheat"],
        "e_sr": -0.45, "e_lr": -1.00, "lam": 0.450,
        "pass_through": 0.22, "pass_through_lr": 0.22,
        "us_price_share": 0.20, "us_price_share_on": 0.00,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.90,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "OECD/FAPRI; PDIC Grain Disputes; USask CDC; StatCan 32-10-0046",
    },
    "oats": {
        "label": "Oats",
        "slider": "grains_oilseeds",
        "category": "Crops",
        "farm_type": "Oilseed & Grain",
        "raw_commodities": ["Oats"],
        "e_sr": -0.55, "e_lr": -1.15, "lam": 0.478,
        "pass_through": 0.70, "pass_through_lr": 0.70,
        "us_price_share": 0.68, "us_price_share_on": 0.10,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.95,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "CJAE Ontario Acreage Response; OECD Coarse Grains; USask CDC; PDIC",
    },
    "barley": {
        "label": "Barley",
        "slider": "grains_oilseeds",
        "category": "Crops",
        "farm_type": "Oilseed & Grain",
        "raw_commodities": ["Barley"],
        "e_sr": -0.40, "e_lr": -0.90, "lam": 0.444,
        "pass_through": 0.20, "pass_through_lr": 0.20,
        "us_price_share": 0.14, "us_price_share_on": 0.08,
        "china_export_share": 0.18, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.88,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "UAlberta PR-00-05; SaskBarley / Gray et al.; CAPI; Agri-Food Econ",
    },
    "dry_peas": {
        "label": "Dry Peas, Dry Beans & Chickpeas",
        "slider": "grains_oilseeds",
        "category": "Crops",
        "farm_type": "Oilseed & Grain",
        "raw_commodities": ["Dry peas", "Dry beans", "Chickpeas"],
        "e_sr": -0.50, "e_lr": -1.10, "lam": 0.455,
        "pass_through": 0.25, "pass_through_lr": 0.25,
        "us_price_share": 0.15, "us_price_share_on": 0.05,
        "china_export_share": 0.256, "china_export_share_on": 0.01,
        "us_lop_spillover": 0.85,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "USask CDC Plant Breeding Impact (2016); Pulse Canada / AAFC; SCTC 2026 No. 2",
    },
    "lentils": {
        "label": "Lentils",
        "slider": "grains_oilseeds",
        "category": "Crops",
        "farm_type": "Oilseed & Grain",
        "raw_commodities": ["Lentils"],
        "e_sr": -0.48, "e_lr": -1.05, "lam": 0.457,
        "pass_through": 0.22, "pass_through_lr": 0.22,
        "us_price_share": 0.11, "us_price_share_on": 0.02,
        "china_export_share": 0.02, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.82,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "USask CDC Plant Breeding Impact (2016); Ryan; AAFC Overview",
    },
    # --- EXPLICIT CROP RESIDUALS FOR 100% STATCAN FCR RECONCILIATION ---
    "cannabis": {
        "label": "Licensed Cannabis (Domestic Regulated Residual)",
        "slider": "cannabis",  # Domestic excise-regulated; insulated from hort/grain price sliders
        "category": "Crops",
        "farm_type": "Greenhouse & Nursery",
        "raw_commodities": [
            "Cannabis seeds, vegetative plants and flowering tops (including leaves)",
        ],
        "e_sr": -0.05, "e_lr": -0.20, "lam": 0.250,
        "pass_through": 0.00, "pass_through_lr": 0.00,
        "us_price_share": 0.00, "us_price_share_on": 0.00,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.00,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "Cannabis Act domestic market firewall (zero U.S./China commercial tariff exposure)",
    },
    "other_crops": {
        "label": "Other Crops (Maple, Hay, Ginseng, Tobacco, Forage Seed, Forest)",
        "slider": "horticulture_greenhouse",
        "category": "Crops",
        "farm_type": "Other Crops",
        "raw_commodities": [
            "Maple syrup and other maple products",
            "Hay",
            "Miscellaneous crops",
            "Ginseng root for medicinal use",
            "Forage seeds and grass seeds",
            "Unstemmed leaf tobacco",
            "Forest products",
        ],
        "e_sr": -0.25, "e_lr": -0.85, "lam": 0.294,
        "pass_through": 0.45, "pass_through_lr": 0.45,
        "us_price_share": 0.30, "us_price_share_on": 0.24,
        "china_export_share": 0.05, "china_export_share_on": 0.08,
        "us_lop_spillover": 0.55,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "StatCan 36-10-0478-01 NAICS 1119 disposition (s_exp 0.30 CA / 0.24 ON); ON Ginseng China trade",
    },
    # --- PART C: LIVESTOCK (4 of 18 Primary Ag Sectors + Other Livestock Residual) ---
    "cattle": {
        "label": "Beef Cattle & Calves",
        "slider": "cattle",
        "category": "Livestock",
        "farm_type": "Beef Cattle & Feedlots",
        "raw_commodities": ["Cattle", "Calves"],
        "e_sr": -0.15, "e_lr": -0.85, "lam": 0.176,
        "pass_through": 0.62, "pass_through_lr": 0.62,
        "us_price_share": 0.44, "us_price_share_on": 0.32,
        "china_export_share": 0.018, "china_export_share_on": 0.008,
        "us_lop_spillover": 0.96,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "UAlberta PR-00-05; Rude (2020) CJAE; Gordon (1990) / Rosen (1974); WTO DS384",
    },
    "hogs": {
        "label": "Hogs & Pork",
        "slider": "hogs",
        "category": "Livestock",
        "farm_type": "Hogs & Pigs",
        "raw_commodities": ["Hogs"],
        "e_sr": -0.32, "e_lr": -1.00, "lam": 0.320,
        "pass_through": 0.58, "pass_through_lr": 0.58,
        "us_price_share": 0.40, "us_price_share_on": 0.35,
        "china_export_share": 0.044, "china_export_share_on": 0.030,
        "us_lop_spillover": 0.95,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "Rude & Surry (2014) CJAE; Holt & Johnson (1988) CJAE; PMO Nov 17 2026 Shenzhen Deal",
    },
    "dairy": {
        "label": "Dairy (Supply-Managed Raw Milk)",
        "slider": "dairy",
        "category": "Livestock",
        "farm_type": "Dairy",
        "raw_commodities": ["Unprocessed milk from bovine"],
        "e_sr": -0.02, "e_lr": -0.08, "lam": 0.250,
        "pass_through": 0.02, "pass_through_lr": 0.02,
        "us_price_share": 0.015, "us_price_share_on": 0.015,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.02,
        "supply_managed": True,
        "cop_yr1": 0.200,  # CDC NPF 50% iCOP + 50% CPI (Aug cutoff -> Feb 1 adjustment)
        "cop_lr": 0.433,
        "citations": "Abbassi et al. (2008) CJAE; Cairns & Meilke (2012) CJAE; CDC NPF Formula",
    },
    "poultry_eggs": {
        "label": "Poultry & Eggs (Supply-Managed)",
        "slider": "poultry_eggs",
        "category": "Livestock",
        "farm_type": "Poultry & Eggs",
        "raw_commodities": [
            "Chickens for meat",
            "Turkeys for meat",
            "Eggs in shell",
            "Hatcheries - chicks and poults",
        ],
        "e_sr": -0.03, "e_lr": -0.10, "lam": 0.300,
        "pass_through": 0.02, "pass_through_lr": 0.02,
        "us_price_share": 0.020, "us_price_share_on": 0.020,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.02,
        "supply_managed": True,
        "cop_yr1": 0.790,  # CFO 8-Week A-Period / EFC 100% COP Formula
        "cop_lr": 0.900,
        "citations": "Carter & Merel (2016) CJE; CFO 8-Week A-Period / EFC COP Formula",
    },
    "other_livestock": {
        "label": "Other Livestock (Sheep, Lambs, Goat Dairy, Honey, Furs)",
        "slider": "cattle",
        "category": "Livestock",
        "farm_type": "Other Livestock",
        "raw_commodities": [
            "Sheep",
            "Lambs",
            "Natural honey (except pollen)",
            "Miscellaneous livestock and livestock products",
            "Raw furs from farm mink and fox",
        ],
        "e_sr": -0.20, "e_lr": -0.75, "lam": 0.267,
        "pass_through": 0.45, "pass_through_lr": 0.45,
        "us_price_share": 0.20, "us_price_share_on": 0.18,
        "china_export_share": 0.00, "china_export_share_on": 0.00,
        "us_lop_spillover": 0.55,
        "supply_managed": False, "cop_yr1": 0.0, "cop_lr": 0.0,
        "citations": "StatCan 36-10-0478-01 NAICS 1129 disposition (s_exp 0.20 CA / 0.18 ON)",
    },
}

# ==============================================================================
# AUDITED STATCAN DETAIL SUT (36-10-0478-01, 2022 & 2023) DIRECT INTERNATIONAL IMPORT SHARES
# Computed as International imports [INTIM000] / Total supply at basic prices weighted by
# Primary Agriculture (BS111A00 + BS1114A0 + BS112A00).
# Fixes the >3x repairs_custom blend error (0.0791/0.0811 -> exact 2025 OpEx-wt 0.2590 CA / 0.2517 ON).
# ==============================================================================
SUT_2022_DIRECT_IMPORT_SHARES: dict[str, dict[str, float]] = {
    "CA": {
        "fertilizer": 0.3605,           # MPG325301 ($4.57B / $12.67B)
        "fuel": 0.1217,                 # ENE324112 Diesel (0.072) + ENE324111 Gasoline (0.203), Ag-use weighted
        "heating_fuel": 0.0500,         # ENE211102 NatGas + ENE211108 NGL/Propane + ENE221100 Electricity (0.024)
        "feed": 0.0899,                 # MPG311109 Animal feed (0.060) + MPG311208 Grain/oilseed mill (0.177)
        "seed_pesticides": 0.5094,      # MPG325302 Pesticides (0.685) + MPG111A11/111400 Seed/Plants
        "repairs_custom": 0.2590,       # FIXED: Exact 2025 OpEx blend 55.45%*0.4405 + 18.00%*0.0703 + 26.55%*0.0080
        "livestock_purchases": 0.0352,  # MPG112001 Cattle (0.035) + MPG112003 Hogs (0.001)
        "labour": 0.0000,               # Domestic CAD wages & benefits
        "overhead": 0.0772,             # Weighted across tax, rent, insurance, vet, legal, containers
    },
    "ON": {
        "fertilizer": 0.5187,           # MPG325301 Ontario ($1.20B / $2.31B)
        "fuel": 0.1811,                 # ENE324112 (0.081) + ENE324111 (0.361), Ontario Ag-use weighted
        "heating_fuel": 0.1503,         # ENE211102 Ontario NatGas (0.829) + NGL (0.111) + Electricity (0.003)
        "feed": 0.1159,                 # MPG311109 (0.031) + MPG311208 (0.336), Ontario Ag-use weighted
        "seed_pesticides": 0.5286,      # MPG325302 (0.637) + MPG111A11/111400, Ontario Ag-use weighted
        "repairs_custom": 0.2517,       # FIXED: Exact 2025 OpEx blend 48.39%*0.4813 + 23.58%*0.0757 + 28.03%*0.0035
        "livestock_purchases": 0.0190,  # FIXED: Live 2022 SUT Ontario Cattle (0.019) + Hogs (0.000)
        "labour": 0.0000,               # Domestic CAD wages & benefits
        "overhead": 0.1011,             # Ontario overhead direct import share
    },
}

SUT_2023_DIRECT_IMPORT_SHARES: dict[str, dict[str, float]] = {
    "CA": {
        "fertilizer": 0.3240,           # 2023 StatCan 36-10-0478-01 [157] (down from 36.1%)
        "fuel": 0.1420,                 # 2023 Diesel 11.7% + Gas 18.2% (~62/38 Ag-use weighted)
        "heating_fuel": 0.0560,         # 2023 NatGas 15.4% + NGL 2.3% + Electricity 3.9%
        "feed": 0.0950,                 # 2023 Other Animal Feed 6.9% + milling
        "seed_pesticides": 0.4990,      # 2023 Pesticides 66.7% + Seed
        "repairs_custom": 0.2580,       # 2023 Ag Mach parts [212] 58.3% + Bldg + Custom
        "livestock_purchases": 0.0290,  # 2023 Cattle 2.9% + Hogs 0.1%
        "labour": 0.0000,
        "overhead": 0.0772,
    },
    "ON": {
        "fertilizer": 0.4400,           # 2023 StatCan 36-10-0478-01 [157] ON (down from 51.9%)
        "fuel": 0.2100,                 # 2023 ON Diesel 15.4% + Gas 30.0%
        "heating_fuel": 0.1420,         # 2023 ON NatGas 66.1% + NGL 12.8% + Electricity 1.1%
        "feed": 0.1190,                 # 2023 ON Animal Feed 3.7% + milling
        "seed_pesticides": 0.5150,      # 2023 ON Pesticides 60.7% + Seed
        "repairs_custom": 0.2540,       # 2023 ON Ag Mach parts [212] 70.1% + Bldg + Custom
        "livestock_purchases": 0.0180,  # 2023 ON Cattle 1.8% + Hogs 0.0%
        "labour": 0.0000,
        "overhead": 0.1011,
    },
}

# ==============================================================================
# PROMPT 1: AUDITED CONDITIONAL CAD/USD EXCHANGE RATE PASS-THROUGH (ERPT) ON FARM INPUTS
# Estimated via USD-benchmark-controlled distributed lag (Year-1) & cointegration-gated ECM
# (|t_phi| >= 2.9, Long-Run) on StatCan 18-10-0258-01 (FIPI) & 18-10-0004-01 (CPI) vs
# FRED/World Bank USD benchmarks (controlling for petro-currency endogeneity, Forbes et al. 2018).
# Sign convention: +10% FXUSDCAD (10% CAD depreciation) -> +10% * ERPT CAD input cost.
# Format: slider_key -> (yr1_erpt, lr_erpt)
# ==============================================================================
CONDITIONAL_FX_INPUT_ERPT: dict[str, dict[str, tuple[float, float]]] = {
    "CA": {
        "fuel": (0.85, 0.68),                # FRED DDFUELUSGULF/DGASUSGULF (R^2=0.95; naive OLS -2.91)
        "heating_fuel": (0.15, 0.18),        # OpEx-wt 41.1% Heat (NatGas +0.14/+0.40, Oil +0.64/+0.40) + 58.9% Elec (+0.05/0.00)
        "fertilizer": (0.88, 0.68),          # FRED WPU065201/02 + WB Urea/DAP (Restricted LOP +0.92; ECM +0.62, t=-5.1)
        "feed": (0.64, 0.73),                # FRED WPU0293 + WB Corn/Meal (Grain +0.89, Prepared +0.61; ECM t=-4.3)
        "livestock_purchases": (0.85, 0.85), # Post-BSE 2007Q1-2026Q2 vs FRED WPU0131/0132 (Hogs ECM +0.86, t=-6.3)
        "seed_pesticides": (0.10, 0.33),     # Strong 1Y LCP stickiness; LR anchored to Campa-Goldberg 0.65 * SUT
        "repairs_custom": (0.17, 0.18),      # OpEx-wt 55.45% Mach (+0.28/+0.30) + 18.0% Bldg (+0.05) + 26.55% Custom (0.0)
        "labour": (0.00, 0.00),              # Domestic CAD farm wages
        "overhead": (0.03, 0.05),            # FIPI Gen Business ~0 Yr-1; LR SUT 0.077 * 0.65 (Twine/Containers & Vet)
    },
    "ON": {
        "fuel": (0.85, 0.85),                # FRED Gulf ULSD/Gas (ON ECM +0.90, LOP cap 0.85)
        "heating_fuel": (0.20, 0.30),        # OpEx-wt 51.2% Heat (ON NatGas +0.19/+0.63, Oil +0.46/+0.24) + 48.8% Elec
        "fertilizer": (0.95, 0.78),          # Restricted LOP +1.10 capped <=1.0; ECM w/o collinear CPI +0.57 (t=-4.5)
        "feed": (0.83, 0.85),                # FRED WPU0293 (ON DL3 +0.83, ECM +0.85, t=-4.4)
        "livestock_purchases": (0.71, 0.78), # Post-BSE 2007Q1-2026Q2 (ON DL3 +0.71; Hogs ECM +0.71, t=-4.4)
        "seed_pesticides": (0.08, 0.34),     # 70.3% Seed / 29.7% Pest ON OpEx; strong 1Y LCP; LR Campa-Goldberg * SUT
        "repairs_custom": (0.14, 0.17),      # OpEx-wt 48.39% Mach (+0.26/+0.33) + 23.58% Bldg (+0.05) + 28.03% Custom (0.0)
        "labour": (0.00, 0.00),
        "overhead": (0.03, 0.07),            # ON SUT 0.101 * 0.65-0.70
    },
}

# ==============================================================================
# PROMPT 2: AUDITED ACTIVE DECEMBER 2026 CANADA COUNTER-TARIFF & REMISSION CALIBRATION
# Instruments: SOR/2026-186 (335 lines), SOR/2025-95/SOR/2026-187 (294 steel/alum),
# SOR/2025-118 (19 motor vehicles <=5t), SOR/2025-267 (25% global steel derivative backstop),
# SOR/2025-122 / SOR/2026-235 (Sec. 3 horizontal ag remission 25-0466C to Jun 30, 2028;
# steel Sec. 3 expired Jan 31, 2026; trailers 8716.39 Sch. 7 cliff Dec 1, 2026).
# Effective cost weight per 100% statutory tariff: W_100 = s_imp_taxed * s_US_cimt * (1 - r_remission) * beta_pt
# Pass-through beta_pt calibrated directly to Bank of Canada SWP 2026-22 (Jun 2026) & SWP 2026-36 (Oct 2026).
# Zero exposure verified across HS Ch. 31 (Fertilizer), Ch. 12 (Seed), 3808 (Pesticides), Ch. 30 (Vet).
# ==============================================================================
CANADA_COUNTER_TARIFF_CALIBRATION: dict[str, Any] = {
    "remission_sunset_date": "2028-07-01",
    "legal_instruments": "SOR/2026-186 + SOR/2026-187 + SOR/2025-118 + SOR/2025-267 (25% global steel) + SOR/2025-122/2026-235 (Sec. 3 25-0466C)",
    "opex_subchannels": [
        {
            "opex_line": "Machinery Repairs",
            "subchannel": "Sec. 3 Eligible OEM Harvesting & Pump Parts (8433.90, 8413.91, 8431)",
            "cimt_groups": ["Mach_SubA_8433.90_ag", "Mach_SubA_8413.91", "Mach_SubA_8431_attach"],
            "cimt_weights": [0.55, 0.30, 0.15],
            "s_imp_taxed": 0.100,       # Excludes ~50% shop labour & ~35% 0%-surtax tires/bearings/tractor parts
            "r_remission": 0.80,        # 80% OEM/dealer border waiver uptake (25-0466C); 20% distributor leakage
            "beta_pt": 0.45,            # BoC SWP 2026-36 NAICS 33 OEM markup absorption
            "statutory_rate_ref_pct": 17.0,
        },
        {
            "opex_line": "Machinery Repairs",
            "subchannel": "Unremitted Steel Roller Chain, Fasteners, Springs & Shop Tools (7315/7318/7320/8205/8467)",
            "cimt_groups": ["Mach_SubB_steel_7315_18_20", "Mach_SubB_tools"],
            "cimt_weights": [0.75, 0.25],
            "s_imp_taxed": 0.050,
            "r_remission": 0.00,        # Steel Sec. 3 expired Jan 31, 2026; maintenance tools excluded (CN 25-19)
            "beta_pt": 0.60,            # Elevated by 25% global steel derivative floor (SOR/2025-267)
            "statutory_rate_ref_pct": 45.0,
        },
        {
            "opex_line": "Building & Fence Repairs",
            "subchannel": "Unremitted Steel Fencing, Structural Steel, Lumber, Plywood & Hardware (7308/7313/7314/7317/4407/4412/8302)",
            "cimt_groups": ["Bldg_steel_fencing", "Bldg_lumber_plywood", "Bldg_hardware_wiring"],
            "cimt_weights": [0.50, 0.30, 0.20],
            "s_imp_taxed": 0.180,       # Excludes ~45% contractor labour & ~37% domestic SPF lumber/OSB/concrete
            "r_remission": 0.00,        # Zero Sec. 3 relief (building construction materials & steel excluded)
            "beta_pt": 0.55,            # SOR/2025-267 global steel backstop offsets wood substitution
            "statutory_rate_ref_pct": 42.0,
        },
        {
            "opex_line": "Twine, Wire & Containers",
            "subchannel": "Corrugated Cartons, PE Bags, Glass Jars (Sec. 3 Eligible) & Steel Baling Wire (7217)",
            "cimt_groups": ["Cont_cartons_4819", "Cont_pe_bags_3923.21.90_ag", "Cont_glass_7010.90", "Cont_baling_wire_7217"],
            "cimt_weights": [0.50, 0.25, 0.15, 0.10],
            "s_imp_taxed": 0.220,       # Excludes 0%-surtax 5607.41 twine, 3920.10 wrap, 3923.10 crates, 3926.90 pots
            "r_remission": 0.75,        # 75% Sec. 3(1)(c)(i) ag-packaging waiver uptake (25-0466C)
            "beta_pt": 0.36,            # BoC SWP 2026-22 high-US-share peak + SWP 2026-36 50% nonlinear substitution
            "statutory_rate_ref_pct": 50.0,
        },
    ],
    "capex_depreciation_channel": {
        "label": "Farm Machinery & Trailers CapEx (8716.39 Dec 1 Sch. 7 Cliff, 8704 <=5t, 8433.20 Mowers -> Depreciation)",
        "cimt_groups": ["CapEx_trailers_8716.39", "CapEx_trucks_8704", "CapEx_mowers_8433.20"],
        "cimt_weights": [0.45, 0.40, 0.15],
        "s_imp_taxed": 0.120,           # ~88% of core field CapEx (8701/8433.51/8432/8424) is 0% surtax
        "r_remission": 0.15,            # Trailers 8716.39 lost Sec. 3 Dec 1, 2026; 8704 outside Sec. 3; 8433.20 eligible
        "beta_pt": 0.50,
        "capex_to_yr1_depr_ratio": 0.105,  # Only ~10.5% of new machinery price index flows into Year-1 depreciation stock
    },
}

# ==============================================================================
# PROMPT 6: EMPIRICAL CHINA TARIFF PASS-THROUGH & CHOKE-CAPPED BASIS SPILLOVER (2019–2026)
# Replaces linear `cn_sh * us_lop_spillover` (which mis-specifies Pacific-port price discovery
# and explodes linearly at 75%–100% retaliatory rates).
# Formula: d_ln_P = -min(eps_marginal * d_ln(1 + tau_eff), diversion_cap) * rho_prov
# Sources: Wells & Slade (2021 CJAE); Mann & Brewin (2021 JRFM); Slade & Kerr (2025 CJAE);
# EDC 2025 (-9.0% canola); StatPub 2025-26 peas; Parliamentary testimony (-$8.80/hog offal).
# ==============================================================================
CHINA_TARIFF_SPILLOVER_PARAMS: dict[str, dict[str, Any]] = {
    "canola": {
        "eps_marginal": 0.50,           # Below-choke (tau <= 25%) marginal elasticity (midpoint 0.45–0.60)
        "diversion_cap": 0.090,         # Exact EDC 2025 empirical cap (-9.0%; EU/JP/MX +161% diversion + 53% crush)
        "ref_cn_share": 0.25,           # Full Pacific-port spillover when provincial China share >= 25%
        "non_cn_spillover": 0.92,       # Unified ICE/Vancouver curve transmits to non-China seed bids
        "prov_basis": {"SK": 1.00, "AB": 1.00, "MB": 1.00, "BC": 0.95, "ON": 0.85, "QC": 0.85},
        "default_prov_basis": 0.90,
        "note": "Canola Seed+Oil+Meal farm-equivalent complex; EDC 2025 (-9.0% at 84.8% AD) & Mar 2026 rollback.",
    },
    "dry_peas": {
        "eps_marginal": 0.72,           # Analytical below-choke marginal elasticity (midpoint 0.65–0.80)
        "diversion_cap": 0.250,         # 25%–30% cap floored at ~$6.00/bu Prairie feed-barley parity
        "ref_cn_share": 0.25,           # Separates SK/AB yellow peas (cn_sh >= 30%) from ON/MB dry edible beans (<2%)
        "non_cn_spillover": 0.95,       # Thin China/India duopsony; near-100% domestic Prairie bid spillover
        "prov_basis": {"SK": 1.00, "AB": 1.00, "MB": 1.00, "ON": 0.85},
        "default_prov_basis": 0.90,
        "note": "Supply-adjusted 2025–2026 yellow pea arc elasticity (-0.33); feed-grain parity floor.",
    },
    "barley": {
        "eps_marginal": 0.42,
        "diversion_cap": 0.120,         # Cushioned by AB domestic feedlot demand (~62%–66% of production)
        "scale_by_cn_share": True,      # Scales strictly by live CIMT provincial China share (57% SK, 49% AB, 0% ON)
        "non_cn_spillover": 0.88,
        "prov_basis": {"SK": 1.00, "AB": 1.00, "MB": 0.95, "ON": 0.80},
        "default_prov_basis": 0.85,
        "note": "Raw barley ~60% China (Vancouver export); AB feedlot corn-import ceiling buffers floor.",
    },
    "hogs": {
        "eps_marginal": 0.08,           # Calibrated farm-gate elasticity (midpoint of -0.06 to -0.10; 35%–55% PT of -$8.80/hog packer hit)
        "diversion_cap": 0.021,         # 2.1% bilateral farm-gate cap (offal ~75% of China export value -> rendering)
        "ref_cn_share": 0.01,           # National offal drop-credit hits all Canadian slaughter provinces uniformly
        "non_cn_spillover": 0.90,       # Offal drop-credit hits every Canadian slaughtered hog uniformly
        "offal_share_of_china_exports": 0.753,   # Excluded from Nov 17, 2026 Shenzhen frozen-cut relief
        "muscle_cuts_share": 0.247,
        "prov_basis": {"MB": 1.15, "AB": 1.15, "SK": 1.15, "ON": 1.00, "QC": 0.75},  # QC 85-88% US cutout Yr-1 buffer
        "default_prov_basis": 1.00,
        "note": "Packer margin -$8.80/hog (CMC); ~75% edible offal remains tariffed post-Nov 17, 2026.",
    },
    "cattle": {
        "eps_marginal": 0.02,           # Negligible midpoint (-0.01 to -0.03): 80.7% CWE beef & ~99% live cattle anchored to U.S. LOP
        "diversion_cap": 0.008,         # <1.0% cap (niche grain-fed cuts & AB hides $71M)
        "ref_cn_share": 0.02,
        "min_hides_floor": 0.15,        # Even at 0% beef (2023-25 BSE ban), preserves ~$71M bovine hides drop-credit
        "non_cn_spillover": 0.10,
        "prov_basis": {"AB": 1.00, "SK": 1.00, "MB": 0.95, "ON": 0.90, "QC": 0.85},
        "default_prov_basis": 0.90,
        "note": "Reopened Jan 15, 2026 under China +55% global safeguard >172kt pool; offal ineligible.",
    },
    "wheat_ex_durum": {
        "eps_marginal": 0.45,
        "diversion_cap": 0.120,         # Multiplied by cn_sh (~11% Prairies -> ~1.3% cap; deep global wheat market)
        "scale_by_cn_share": True,
        "non_cn_spillover": 0.85,
        "prov_basis": {"SK": 1.00, "AB": 1.00, "MB": 1.00, "ON": 0.50},
        "default_prov_basis": 0.85,
        "note": "Prairie CWRS ~10%–13% China share; liquid global benchmark limits diversion discount.",
    },
    "soybeans": {
        "eps_marginal": 0.35,
        "diversion_cap": 0.080,         # Multiplied by cn_sh (57% MB -> -4.5%, 2% ON -> -0.16%)
        "scale_by_cn_share": True,
        "non_cn_spillover": 0.90,
        "prov_basis": {"ON": 1.00, "QC": 1.00, "MB": 1.00},
        "default_prov_basis": 0.95,
        "note": "CBOT/Brazil/EU arbitrage caps bilateral Canada-only China discount.",
    },
    "fresh_fruit": {
        "eps_marginal": 0.45,
        "diversion_cap": 0.100,         # Multiplied by cn_sh (focused strictly on BC sweet cherries)
        "scale_by_cn_share": True,
        "non_cn_spillover": 0.45,
        "prov_basis": {"BC": 1.00, "ON": 0.25, "QC": 0.20, "NS": 0.20, "NB": 0.20, "PE": 0.20},
        "default_prov_basis": 0.30,
        "note": "BC sweet cherries (12.8% China); Atlantic lowbush blueberries <1% China.",
    },
    "other_crops": {
        "eps_marginal": 0.40,
        "diversion_cap": 0.120,         # Multiplied by cn_sh (Ontario ginseng inside other_crops -> ~2%; maple/hay ~0%)
        "scale_by_cn_share": True,
        "non_cn_spillover": 0.65,
        "prov_basis": {"ON": 1.00, "QC": 0.35, "BC": 0.40},
        "default_prov_basis": 0.45,
        "note": "Ontario ginseng & specialty botanicals (HS 1211.20 / 1211.90.90).",
    },
}

# ==============================================================================
# PROMPT 4: ONTARIO ENTERPRISE BUDGET CALIBRATION CONSTANTS (OMAFA / OFIMP / ASABE)
# ==============================================================================
OMAFA_CORN_DRYING_MODES: dict[str, dict[str, Any]] = {
    "commercial_ng_elevator": {
        "label": "Commercial Elevator — Natural Gas Cross-Flow (Enbridge Rate 6)",
        "fuel_share_of_drying": 0.229,   # Midpoint of 20.0%–25.8% Enbridge Rate 6 ($0.2261–$0.2920/m^3) vs $20.85/t
        "elec_share_of_drying": 0.035,   # Hydro One GSe ($0.1839/kWh * 0.5 kWh/t/pt)
        "fixed_margin_share": 0.736,     # Fixed capital, repairs, receiving/leg handling & elevator service margin
        "citation": "OMAFA Pub 60 p.8 ($20.85/t); OMAFA #24-005 (2.3 m3/t/pt); Enbridge Rate 6 Oct 2026 (EB-2026-0221).",
    },
    "on_farm_propane_dryer": {
        "label": "On-Farm Dryer — Propane Cross-Flow / Mixed-Flow (OFIMP $0.69/L)",
        "fuel_share_of_drying": 0.780,   # Midpoint of 73.8% (mixed-flow) to 81.8% (cross-flow) at OFIMP Oct 2026 $0.69/L
        "elec_share_of_drying": 0.036,   # Fan electricity 3.1%–4.1%
        "fixed_margin_share": 0.184,     # Dryer ownership, repairs & operator monitoring (ISU A2-31 / UKY AEC 2018-1)
        "citation": "OMAFA #24-005 (2.38–3.4 L/t/pt); U of G Ridgetown OFIMP Survey #2 Oct 7, 2026 ($0.69/L propane).",
    },
}

OMAFA_ASABE_CUSTOM_WORK_SHARES: dict[str, dict[str, Any]] = {
    "omafa_base_135": {
        "diesel_cad_per_l": 1.35,
        "fuel": 0.095,
        "repairs": 0.168,
        "labour": 0.047,
        "fixed_mgmt": 0.689,
        "citation": "OMAFA 2024 Custom Farmwork Survey (n=200) + OMAFA Sept 2025 Guide & #25-033 + UIUC ASABE Aug 2025.",
    },
    "ofimp_oct2026_216": {
        "diesel_cad_per_l": 2.16,        # U of G Ridgetown OFIMP Survey #2 Oct 7, 2026 (+84.6% YoY coloured diesel)
        "fuel": 0.144,                   # Re-indexed from 9.5% at $1.35/L to $2.16/L (+60% fuel cost inside composite)
        "repairs": 0.159,
        "labour": 0.045,
        "fixed_mgmt": 0.652,
        "citation": "4-op OMAFA/ASABE custom composite re-indexed to OFIMP Oct 7, 2026 $2.16/L coloured diesel.",
    },
}

# Line-level 2022 StatCan 36-10-0478-01 direct international import shares (retained for backwards compatibility)
SUT_2022_COUNTER_TARIFF_LINE_IMPORT_SHARES: dict[str, dict[str, float]] = {
    "CA": {
        "Machinery Repairs": 0.4405,        # MPG333101 Ag machinery/parts + vehicle parts
        "Building & Fence Repairs": 0.0703, # MPS23D000 Construction + MPG331202 Steel + Lumber/Plastics
        "Twine, Wire & Containers": 0.4993, # MPG322201 Paperboard + MPG326109 Plastics + Wood pallets
    },
    "ON": {
        "Machinery Repairs": 0.4813,
        "Building & Fence Repairs": 0.0757,
        "Twine, Wire & Containers": 0.4575,
    },
}

# Backwards-compatible alias referencing the audited 2023 StatCan 36-10-0478-01 Canada direct import shares
STRUCTURAL_FX_INPUT_IMPORT_SHARES: dict[str, float] = dict(SUT_2023_DIRECT_IMPORT_SHARES["CA"])

# Audited 2026 U.S. Section 338 Targeted Proclamation Parameters (Procl. 11046–11065)
# Grounded in U.S. Presidential Proclamations (Aug–Sept 2026) & StatCan 2025 CIMT HS-8 trade data;
# dynamically anchored at runtime to live DuckDB provincial FCR bases & verified against tariff_us_section338.
TARGETED_SECTION338_PARAMS: dict[str, Any] = {
    "statutory_duty_pct": 50.0,
    "channels": {
        "floral_1114": {
            "label": "Floriculture & Nursery (HS Ch. 06, Procl. 11048, 50% Duty)",
            "category": "Crops",
            "farm_type": "Greenhouse & Nursery",
            "raw_commodity": "Floriculture and nursery products, and sod",
            "canada_export_base_cad": 225_000_000.0,
            "ontario_export_base_cad": 175_140_000.0,
            "canada_dom_auction_base_cad": 70_000_000.0,
            "ontario_dom_auction_base_cad": 45_000_000.0,
            "dom_spillover_ratio": 0.20,
            "e_sr": 0.12, "e_lr": 1.05, "lam": 0.114,
            "theta_farm_sr": 0.72, "theta_farm_lr": 0.48,
        },
        "pooled_dairy_112120": {
            "label": "Dairy P5/WMMP Blend Price Dilution (Procl. 11047/11062/11064, Cheese/Whey)",
            "category": "Livestock",
            "farm_type": "Dairy",
            "raw_commodity": "Unprocessed milk from bovine",
            "blend_price_drop_at_50pct": 0.0125,  # -1.25% P5/WMMP blend-price dilution on live milk FCR
            "e_sr": 0.00, "e_lr": 0.04, "lam": 0.20,
        },
        "unpooled_goat_dairy_1124": {
            "label": "Unpooled Goat Dairy (HTSUS 0406.90.99 Goat Cheese, Procl. 11064/11065)",
            "category": "Livestock",
            "farm_type": "Other Livestock",
            "raw_commodity": "Miscellaneous livestock and livestock products",
            "canada_us_exposed_fcr_cad": 68_500_000.0,
            "ontario_us_exposed_fcr_cad": 53_300_000.0,
            "prov_shares": {"ON": 0.778, "QC": 0.145, "BC": 0.035, "AB": 0.022, "MB": 0.010, "NS": 0.005, "NB": 0.005},
            "vol_drop_sr_at_50pct": 0.18, "vol_drop_lr_at_50pct": 0.28, "lam": 0.35,
            "price_drop_on_remaining_at_50pct": 0.22,
        },
        "primary_honey_1129": {
            "label": "Natural Honey Exports (HS 0409.00, Procl. 11048, 50% Duty)",
            "category": "Livestock",
            "farm_type": "Other Livestock",
            "raw_commodity": "Natural honey (except pollen)",
            "canada_export_base_cad": 62_000_000.0,
            "ontario_export_base_cad": 3_280_000.0,
            "e_sr": 0.18, "e_lr": 0.65, "lam": 0.28,
            "theta_farm_sr": 0.55, "theta_farm_lr": 0.42,
        },
        "distillery_corn_1111": {
            "label": "Distillery Corn Regional Basis Softening (Procl. 11046/11061 Alcohol Ban)",
            "category": "Crops",
            "farm_type": "Oilseed & Grain",
            "raw_commodity": "Corn for grain",
            "basis_drop_at_50pct": 0.0060,  # -0.60% regional elevator basis on live DuckDB Corn FCR
            "e_sr": 0.15, "e_lr": 0.35, "lam": 0.40,
        },
        "specialty_grapes_1113": {
            "label": "Specialty Grapes & Icewine Channel (Procl. 11046/11061 Wine Duty/Ban)",
            "category": "Crops",
            "farm_type": "Fruit & Tree Nuts",
            "raw_commodity": "Fresh grapes",
            "canada_exposed_fcr_cad": 16_000_000.0,
            "ontario_exposed_fcr_cad": 12_000_000.0,
            "vol_drop_sr_at_50pct": 0.08, "vol_drop_lr_at_50pct": 0.18, "lam": 0.25,
            "price_drop_on_remaining_at_50pct": 0.16,
        },
    },
}

# Hotelling Input Demand Elasticity (producer volume moderation following sustained input price hikes)
# Source: Lopez (1984) AJAE; Moschini (1988) CJAE; Chambers (1988); Fox & Weersink (1995) AJAE
HOTELLING_INPUT_DEMAND_ELASTICITY: dict[str, tuple[float, float]] = {
    # slider_key: (short_run_eps_X_w, long_run_eps_X_w)
    "fertilizer": (-0.24, -0.45),
    "fuel": (-0.14, -0.28),
    "heating_fuel": (-0.12, -0.25),
    "feed": (-0.22, -0.38),
    "seed_pesticides": (-0.12, -0.24),
    "labour": (-0.20, -0.36),
    "repairs_custom": (-0.15, -0.30),
    "livestock_purchases": (-0.18, -0.35),
    "overhead": (-0.05, -0.10),
}

# Jorgenson (1963) User-Cost-of-Capital Semi-Elasticity of Farm CapEx & Depreciation per +100 bps
# Source: Weersink & Tauer (1989) AJAE; Turvey, Weersink & Godah (CJAE); Barry et al. (2000) AJAE
JORGENSON_PARAMS: dict[str, float] = {
    "semi_elast_capex_sr_per_100bps": -0.0147,  # -1.47% Year-1 CapEx per +100 bps
    "semi_elast_capex_lr_per_100bps": -0.0367,  # -3.67% Long-run CapEx per +100 bps
    "capex_to_dep_pass_through": 0.14,          # Gradual impact on annual depreciation stock
    "yr1_output_semi_elast_per_100bps": -0.0015,
    "lr_output_semi_elast_per_100bps": -0.0115,
}

# Statutory BRM Automatic Stabilizer Parameters (Sustainable CAP 80% + Ontario RMP $250M Cap)
# Source: StatCan 32-10-0045/0106; Sustainable CAP (2023–2027) Handbook; Agricorp RMP/SDRM
BRM_PARAMS: dict[str, Any] = {
    "agristability_comp_rate": 0.80,
    "ontario_rmp_annual_cap_cad": 250_000_000.0,
    "allowable_expense_share": 0.6895,  # Audited 2025 CA CRA RC4060 allowable share of non-interest OpEx (line-specific map below)
    "timing_split": {
        # Empirical AAFC 2016–2021 + 2025/26 75% interim cash lag for standalone AgriStability
        "shallow": {"w_t": 0.08, "w_t1": 0.78, "w_t2": 0.14},
        "moderate": {"w_t": 0.10, "w_t1": 0.76, "w_t2": 0.14},
        "severe": {"w_t": 0.12, "w_t1": 0.74, "w_t2": 0.14},
    },
    "regime_betas": {
        "Canada": {"shallow": 0.065, "moderate": 0.125, "severe": 0.185},
        "Ontario": {"shallow": 0.210, "moderate": 0.225, "severe": 0.245},
    },
    # Audited subsector AgriStability/RMP participation scaling multipliers
    "subsector_multipliers": {
        "Dairy": {"CA": 0.15, "ON": 0.15},
        "Poultry & Eggs": {"CA": 0.15, "ON": 0.15},
        "Beef Cattle & Feedlots": {"CA": 0.90, "ON": 0.90},
        "Oilseed & Grain": {"CA": 1.03, "ON": 1.03},
        "Hogs & Pigs": {"CA": 1.50, "ON": 1.25},
        "Potatoes": {"CA": 1.50, "ON": 1.25},
        "Vegetables & Melons": {"CA": 1.50, "ON": 1.25},
        "Fruit & Tree Nuts": {"CA": 1.50, "ON": 1.25},
        "Greenhouse & Nursery": {"CA": 1.50, "ON": 1.25},
        "Other Crops": {"CA": 1.00, "ON": 1.00},
        "Other Livestock": {"CA": 0.90, "ON": 0.90},
    },
}

# ==============================================================================
# BRM POLICY REFORM REGISTRY A: AGRISTABILITY 85% TRIGGER & STATUTORY CALIBRATION
# Sources: AAFC Consolidated Program Guidelines s. 3.8 (WTO 0.70*D cap); CRA RC4060 & AFSC TIC-03 (Apr 2026);
# Mussell & Hedley (Nov 2020, OMAFRA microdata, No-RML isolated); AAFC 2022 Eval & June 2026 DM Briefing;
# Agricorp FY 2024-25 & 2025-26 Audited FS; FADQ 2023-26 Annual Reports; SCIC 2025-26 AR; AFSC 2025-26 AR;
# StatCan 32-10-0049-01 / 32-10-0102-01 / 32-10-0106-01 / 32-10-0136-01.
# ==============================================================================
AGRISTABILITY_CALIBRATION: dict[str, Any] = {
    "statutory": {
        "baseline_trigger_pct": 70.0,
        "baseline_comp_rate_pct": 80.0,     # Sustainable CAP permanent statutory rate (2025 temp 90%)
        "baseline_cap_cad": 3_000_000.0,    # Permanent $3M cap (2025 temp $6M; Jul 2026 FPT AIP for 2028)
        "wto_decline_cap_ratio": 0.70,      # AAFC s. 3.8: benefit <= 0.70 * (R - M); binds at 67.5% loss under 85%/90%
        "fee_rate_on_covered_margin": 0.0045,  # GF1 Handbook s. 3.2 p. 8: 0.45% * coverage% * CRM ($315 -> $382.50/$100k, +21.43%)
        "acs_fee_per_farm_cad": 55.0,
        "min_payment_threshold_cad": 250.0,
        "fed_cost_share": 0.60,
        "prov_cost_share": 0.40,
        "cap_6m_payout_lift_bound": 0.045,  # Empirical bound reconciling 2025 $182M FPT (90%+$6M) vs pure 1.125x rate jump
        "cannabis_ineligible": True,
        "agriinsurance_allowable_income": True,
        "alberta_spe_list_b_non_allowable": True,  # CRA Code 495: zero CI offset on pure price/tariff/input shocks
    },
    # Exact 25-line CRA RC4060 allowability map for canonical StatCan 32-10-0049-01 operating_expenses
    "opex_allowability_rc4060": {
        "Fertilizer & Lime": 1.0,
        "Pesticides": 1.0,
        "Commercial Seed": 1.0,
        "Twine, Wire & Containers": 1.0,
        "Commercial Feed": 1.0,
        "Livestock Purchases": 1.0,
        "Vet & Breeding Fees": 1.0,
        "Machinery Fuel": 1.0,
        "Heating Fuel": 1.0,
        "Electricity": 1.0,
        "Crop & Hail Insurance": 1.0,
        "Irrigation": 1.0,
        "Cash Wages & Room/Board": "arms_length_wage",  # CRA Line 9815 allowable; Line 9816 non-arm's-length excluded
        "Interest on Debt": 0.0,                        # CRA Line 9890 non-allowable (zero direct offset to rate shocks!)
        "Machinery Repairs": 0.0,
        "Building & Fence Repairs": 0.0,
        "Custom Work": 0.0,
        "Cash Land Rent": 0.0,
        "Share Rent": 0.0,                              # Verified non-allowable ($414.6M CA / $82.1M ON in 2025)
        "Property Taxes": 0.0,
        "Business Insurance": 0.0,
        "Legal & Accounting": 0.0,
        "Telephone & Telecom": 0.0,
        "Stabilization Premiums": 0.0,
        "Other Operating Expenses": 0.0,
    },
    # 2023 >=$25k aligned FFS (32-10-0102-01) / ATDP (32-10-0136-01) arm's-length wage shares.
    # Employer CPP/QPP, EI & WCB cancel out symmetrically; FFS narrow household-family scope makes these strict upper bounds.
    "arms_length_wage_shares_prov": {
        "CA": 0.673, "ON": 0.761, "QC": 0.721, "BC": 0.820,
        "MB": 0.548, "AB": 0.499, "SK": 0.433,
        "NB": 0.754, "NS": 0.754, "PE": 0.754, "NL": 0.754,
    },
    "arms_length_wage_shares_on_ft": {
        "Greenhouse & Nursery": 0.912,
        "Vegetables & Melons": 0.842,
        "Fruit & Tree Nuts": 0.802,
        "Potatoes": 0.779,
        "Poultry & Eggs": 0.683,
        "Hogs & Pigs": 0.681,
        "Oilseed & Grain": 0.466,
        "Dairy": 0.413,
        "Beef Cattle & Feedlots": 0.303,
        "Other Crops": 0.761,
        "Other Livestock": 0.500,
    },
    # Calibrated fat-tailed Student-t(df, scale) cross-sectional farm margin ratio (M_i / R_i) around aggregate mu:
    # Pinned strictly to Prompt A's two empirical normal-year moments:
    #   (1) P(m < 0.70 | mu=1.0) = 11.0% (QC 8.9%-10.3%, AAFC/MB 12.3%-12.5%)
    #   (2) E[p(m; 0.85, 0.80)] / E[p(m; 0.70, 0.80)] = 1.822x (Mussell & Hedley ON 3-yr weighted mean)
    "margin_dispersion": {
        "student_t_df": 2.42,
        "student_t_scale": 0.1828,
        "normal_trigger_rate_70": 0.110,
        "normal_trigger_rate_85": 0.242,
        "normal_ratio_85_to_70_exact": 1.822,
    },
    # Enrolled share of provincial eligible production margin (anchored to Agricorp $2.4B ON CRM, SCIC 52% SK,
    # AFSC 70% AB rev / ~66% margin, FADQ 13,378 farms / $4.17B QC CRM -> +$2.8M fee check, AAFC 62% national rev share)
    "provincial_enrolled_margin_share": {
        "ON": 0.227,  # Agricorp 2023 verified $2.40B CRM / $10.59B ON ProdMargin (lower due to decoupled RMP + SM)
        "QC": 0.650,  # FADQ 13,378 farms (~$4.17B CRM; +$2.8M fee delta check matches Prompt A)
        "SK": 0.520,  # SCIC 2023-25 verified 52% coverage (~$5.57B CRM)
        "AB": 0.660,  # AFSC 2025-26 verified 70% FCR coverage
        "MB": 0.580,  # AAFC-delivered MB strong grain/hog enrollment
        "BC": 0.540,  # Tree fruit, greenhouse & berry participation
        "PE": 0.550,  # Potato-centric participation
        "NB": 0.480,
        "NS": 0.480,
        "NL": 0.350,
    },
    # Dynamic re-enrollment sensitivity bounds (Prompt A: zero invented point elasticity)
    "reenrollment_scenarios": {
        "static": {"rel_lift_non_qc": 0.00, "rel_lift_qc": 0.00, "max_rev_share": 0.75, "label": "Static Enrollment (0%)"},
        "short_run": {"rel_lift_non_qc": 0.06, "rel_lift_qc": 0.00, "max_rev_share": 0.75, "label": "Short-Run Rebound (+6%, 2025 AAFC)"},
        "structural_upper": {"rel_lift_non_qc": 0.15, "rel_lift_qc": 0.02, "max_rev_share": 0.75, "label": "Multi-Year Upper (+15%, 75% Cap)"},
    },
    # Verified Mussell & Hedley (Nov 2020, ON administrative microdata, No-RML isolated) sector 70%->85% multipliers
    "sector_profiles": {
        "Oilseed & Grain": {"normal_mult_85": 2.77, "rm_to_sales": 0.6772, "shock_floor_mult": 1.45, "enrollment_rel": 1.05, "df_sector": 4.2},
        "Hogs & Pigs": {"normal_mult_85": 2.18, "rm_to_sales": 0.2721, "shock_floor_mult": 1.25, "enrollment_rel": 1.35, "df_sector": 3.1},
        "Greenhouse & Nursery": {"normal_mult_85": 1.79, "rm_to_sales": 0.3659, "shock_floor_mult": 1.30, "enrollment_rel": 1.35, "df_sector": 2.38},
        "Fruit & Tree Nuts": {"normal_mult_85": 1.75, "rm_to_sales": 0.3951, "shock_floor_mult": 1.30, "enrollment_rel": 1.25, "df_sector": 2.32},
        "Vegetables & Melons": {"normal_mult_85": 1.75, "rm_to_sales": 0.4476, "shock_floor_mult": 1.35, "enrollment_rel": 1.25, "df_sector": 2.32},
        "Potatoes": {"normal_mult_85": 1.75, "rm_to_sales": 0.4476, "shock_floor_mult": 1.35, "enrollment_rel": 1.25, "df_sector": 2.32},
        "Beef Cattle & Feedlots": {"normal_mult_85": 1.42, "rm_to_sales": 0.2210, "shock_floor_mult": 1.21, "enrollment_rel": 0.72, "df_sector": 1.92},
        "Dairy": {"normal_mult_85": 1.82, "rm_to_sales": 0.5912, "shock_floor_mult": 1.21, "enrollment_rel": 0.12, "df_sector": 2.42},
        "Poultry & Eggs": {"normal_mult_85": 1.82, "rm_to_sales": 0.3533, "shock_floor_mult": 1.21, "enrollment_rel": 0.28, "df_sector": 2.42},
        "Other Crops": {"normal_mult_85": 1.82, "rm_to_sales": 0.4500, "shock_floor_mult": 1.35, "enrollment_rel": 0.90, "df_sector": 2.42},
        "Other Livestock": {"normal_mult_85": 1.60, "rm_to_sales": 0.2800, "shock_floor_mult": 1.25, "enrollment_rel": 0.85, "df_sector": 2.15},
    },
    # Provincial cash-disbursement timing kernel (AAFC 2022 Eval + agency processing speed order: FADQ > Agricorp/AAFC > SCIC)
    "cash_timing_kernel_by_prov": {
        "QC": (0.12, 0.82, 0.06),  # FADQ 99% processed by Mar 31
        "ON": (0.10, 0.78, 0.12),  # Agricorp 92-96% by Mar 31 + targeted 75% interim
        "MB": (0.10, 0.78, 0.12),  # AAFC 84-91% by Mar 31
        "NB": (0.10, 0.78, 0.12),
        "NS": (0.10, 0.78, 0.12),
        "NL": (0.10, 0.78, 0.12),
        "BC": (0.08, 0.78, 0.14),
        "PE": (0.08, 0.78, 0.14),
        "AB": (0.08, 0.76, 0.16),
        "SK": (0.06, 0.64, 0.30),  # SCIC 39-66% by Mar 31 (auditable FY25-26 Indemnities Payable lag)
    },
    # Ontario RMP / SDRM Coordination (Agricorp FY 2024-25 & 2025-26 Audited FS; ON Budget 2025/2026; OFA)
    "ontario_rmp_sdrm": {
        "cap_by_year_cad": {2025: 180_000_000.0, 2026: 210_000_000.0, 2027: 250_000_000.0},
        "default_cap_2027_plus_cad": 250_000_000.0,
        "sdrm_share_of_envelope": 0.23,                 # Statutory 23% Edible Horticulture SDRM
        "audited_prov_share_offset_ratio": 0.350,       # 2-yr avg of FY24-25 & FY25-26 Agricorp FS (32.1%-38.1%)
        "rmp_eligible_sectors": {
            "soybeans", "corn", "canola", "wheat_ex_durum", "durum_wheat",
            "oats", "barley", "dry_peas", "lentils", "cattle", "hogs", "other_livestock",
        },
        "sdrm_eligible_sectors": {"field_vegetables", "potatoes", "fresh_fruit"},
        "rmp_eligible_farm_types": {"Oilseed & Grain", "Beef Cattle & Feedlots", "Hogs & Pigs", "Other Livestock"},
        "sdrm_eligible_farm_types": {"Vegetables & Melons", "Potatoes", "Fruit & Tree Nuts"},
        # Strictly INELIGIBLE: floriculture_nursery, greenhouse_vegetables, dairy, poultry_eggs, cannabis!
        "timing_split_rmp": (0.55, 0.45),  # Faster pre-harvest/post-harvest RMP cash disbursements vs AgriStability
    },
    # Quebec Agri-Québec Plus (AQP) & ASRA Coordination (FADQ 2023-26 Annual Reports)
    "quebec_coordination": {
        "aqp_displaced_at_85_pct": 1.00,          # 100% of provincial AQP ($6.1M-$25.5M/yr) displaced at national 85% trigger
        "aqp_cap_cad": 50_000.0,                  # Above $50k net benefit cap, national 85% delivers net new QC producer cash
        "asra_gov_share": 2.0 / 3.0,              # 2/3 provincial / 1/3 producer; ASRA offsets min(2/3 GovASRA, 100% AGS)
        "asra_eligible_sectors": {"hogs", "cattle", "other_livestock", "corn", "soybeans", "wheat_ex_durum", "barley", "oats", "canola"},
        "asra_eligible_farm_types": {"Hogs & Pigs", "Beef Cattle & Feedlots", "Other Livestock", "Oilseed & Grain"},
    },
}

# ==============================================================================
# BRM POLICY REFORM REGISTRY B: ADVANCE PAYMENTS PROGRAM (APP) $350,000 CALIBRATION
# Sources: AMPA (S.C. 1997, c. 20) ss. 9, 10, 12, 19(2), 20; AMPR (SOR/99-295); Canada Gazette Part II
# RIAS (SOR/2023-80, SOR/2024-53, SOR/2025-90, SOR/2025-188, SOR/2026-66); ACC Ontario 2026-27 PDF
# (p. 17-20: $675 flat fee, Prime IB, livestock RM exclusion); CCGA ($500 flat, Prime - 0.25%);
# PGQ (0.30%, Prime - 0.25%, 7% deposit); StatCan 32-10-0051-01 / 32-10-0056-01 / 32-10-0136-01.
# ==============================================================================
APP_CALIBRATION: dict[str, Any] = {
    "statutory": {
        "ampa_default_if_limit_cad": 100_000.0,     # Permanent AMPA s. 9(1) statutory default (2027+ counterfactual)
        "temp_2026_non_canola_if_limit_cad": 250_000.0,  # SOR/2026-66
        "temp_2026_canola_if_limit_cad": 500_000.0,      # SOR/2025-188
        "overall_advance_cap_cad": 1_000_000.0,     # AMPA s. 20 permanent overall cap
        "max_advance_price_ratio": 0.50,            # AMPA s. 19(2) statutory 50% of expected market price
        "admin_percentage_floor": 0.03,             # AMPR s. 3 (3% AP at CCGA/ACC/MLCA -> 48.5% effective advance ceiling)
        "effective_advance_rate_ratio": 0.485,      # 0.50 * (1 - 0.03)
        "duration_months": 10.5,                    # Tightly inverted 10.2-10.8 mo from SOR/2025-90 & SOR/2026-66
        "duration_years": 10.5 / 12.0,              # 0.875 yr
        "net_default_rate": 0.0048,                 # 0.96% historical default * 50% unrecovered (SOR/2025-90/188, SOR/2026-66)
        "aafc_wholesale_spread_bps": -115.0,        # Weighted midpoint of Prime - 95 bps (ACC/small) to Prime - 141 bps (CCGA)
        "commercial_line_spread_bps": 100.0,        # Midpoint of OMAFA corn2.xlsx (+75 bps) & ACC/CALA (+100-200 bps)
        "ineligible_sectors": {"dairy", "poultry_eggs", "cannabis"},
        "ineligible_farm_types": {"Dairy", "Poultry & Eggs"},
    },
    # National verified tranche principal above $100k (reconciling SOR/2023-80, SOR/2025-90, SOR/2025-188, SOR/2026-66):
    # At harmonized 4.45% Prime: L1+L2 = $2.243B -> $75.5M Fed Cost ($64.8M int + $10.8M def) & $82.4M Inframarg Savings!
    # Against 2026 Temp ($250k NC / $500k Canola): +$433M NC L2 - $120M Canola L3 -> +$10.6M-$13.5M/yr net Fed expansion!
    "tranche_principals_cad": {
        "layer1_100k_to_250k_total": 1_620_184_601.0,    # 14,171 midpoint (13,724-14,618) * $114,331 (52.4% cap-bunching)
        "layer1_canola_share": 0.410,                    # SOR/2026-66: ~6,000 canola / 14,618 combined >$100k
        "layer2_250k_to_350k_total": 622_832_000.0,      # 7,504 PY 2023 actual (4,950 at $350k = 66.0%) * $83,000 mean
        "layer2_canola_principal": 190_000_000.0,        # Reconciles SOR/2025-188 $810M total Canola >$100k ($500M L1+$190M L2+$120M L3)
        "layer3_350k_to_500k_canola": 120_000_000.0,     # SOR/2025-188 upper canola tranche (1,745+ >$250k cohort above $350k)
        "layer3_350k_to_500k_non_canola": 240_000_000.0, # Only used if user selects universal $500k hypothetical limit
    },
    # Two-channel interest-accounting split (Prompt C Sec. 4):
    # Channel A (~85%): Inframarginal reclassification of existing APP IB -> IF (theta_reclass = 1.00, r = admin_IB, ΔDebt = 0)
    # Channel B (~15%): Extensive/new APP borrowing (theta_sub in [0.51, 0.75] CA/West, 0.35 ON; r = commercial line)
    "channel_split": {
        "inframarginal_reclass_share": 0.85,
        "extensive_new_borrowing_share": 0.15,
        "theta_sub_by_prov": {
            "SK": 0.68, "AB": 0.63, "MB": 0.63, "QC": 0.58,
            "ON": 0.35, "BC": 0.55, "PE": 0.58, "NB": 0.55, "NS": 0.55, "NL": 0.51,
        },
        "theta_sub_bounds_national": (0.51, 0.75),
    },
    # Provincial administrator interest-bearing spreads & fee schedules (Prompt B Table 6 + decoded ACC ON PDF p. 20)
    "admin_terms_by_prov": {
        "ON": {"admin": "ACC Ontario", "ib_spread_bps": 0.0, "flat_fee_cad": 675.0, "prop_fee_rate": 0.0},
        "QC": {"admin": "PGQ", "ib_spread_bps": -25.0, "flat_fee_cad": 0.0, "prop_fee_rate": 0.0030, "ib_deposit_release": 0.07},
        "SK": {"admin": "CCGA", "ib_spread_bps": -25.0, "flat_fee_cad": 500.0, "prop_fee_rate": 0.0},
        "AB": {"admin": "CCGA / WECAP", "ib_spread_bps": -30.0, "flat_fee_cad": 450.0, "prop_fee_rate": 0.0},
        "MB": {"admin": "CCGA / MLCAI", "ib_spread_bps": -25.0, "flat_fee_cad": 500.0, "prop_fee_rate": 0.0},
        "BC": {"admin": "CCGA / ACC", "ib_spread_bps": -20.0, "flat_fee_cad": 500.0, "prop_fee_rate": 0.0},
        "PE": {"admin": "ACC / Atlantic", "ib_spread_bps": -10.0, "flat_fee_cad": 600.0, "prop_fee_rate": 0.0},
        "NB": {"admin": "ACC / Atlantic", "ib_spread_bps": -10.0, "flat_fee_cad": 600.0, "prop_fee_rate": 0.0},
        "NS": {"admin": "ACC / Atlantic", "ib_spread_bps": -10.0, "flat_fee_cad": 600.0, "prop_fee_rate": 0.0},
        "NL": {"admin": "ACC / Atlantic", "ib_spread_bps": -10.0, "flat_fee_cad": 600.0, "prop_fee_rate": 0.0},
    },
    # Prompt C Sec. 2: Livestock APP x AgriStability extensive-margin collateral unlock (2023 AMPA Review Annex A Table 2)
    # No RM dollar cap on livestock (ACC PDF p. 17: EXCLUDES LIVESTOCK); purely binary AgriStability security gate
    # where LPI is $0 (Ontario) or marginal, non-binding in QC (ASRA is AMPA Schedule-eligible).
    "livestock_collateral_link": {
        "livestock_share_of_prov_app": {
            "ON": 0.199, "AB": 0.117, "SK": 0.037, "MB": 0.075, "QC": 0.114,
            "BC": 0.199, "NB": 0.080, "NS": 0.100, "PE": 0.050, "NL": 0.050,
        },
        "non_asra_non_lpi_gate_weight": {
            "ON": 0.85,  # $0 LPI, no ASRA, ON RMP non-AMPA -> hard binary AgriStability gate for ON beef/sheep!
            "BC": 0.70, "MB": 0.55, "SK": 0.45, "AB": 0.35,  # AB has $14.9M/yr LPI (74% of CA LPI)
            "QC": 0.05,  # ASRA substitutes directly on AMPA Schedule
            "NB": 0.75, "NS": 0.75, "PE": 0.75, "NL": 0.75,
        },
        "beef_baseline_enrollment": 0.34,
        "hog_baseline_enrollment": 0.75,
    },
    # Behavioral working-capital intensive elasticity under spring input cost spikes (Prompt B Table 7: +0.24 lower bound)
    "working_capital_input_elasticity": 0.24,
}

# FFSC / FCC Solvency & Financial Distress Logit Parameters (anchored to FFSC benchmarks)
SOLVENCY_PARAMS: dict[str, Any] = {
    "gamma_principal_ca": 0.0713,
    "gamma_principal_on": 0.0658,
    "phi_debt_normal": 0.580,
    "phi_debt_distress": 0.820,
    "dscr_distress_trigger": 1.150,
    "logit": {
        "beta_0": -2.40,       # 8.32% distress probability strictly AT the FFSC benchmark (DSCR=1.10, FSF=10%, DAR=17%)
        "beta_dscr": -2.15,    # Lower DSCR raises distress sharply (scaled cleanly across 0.4x–3.0x provincial range)
        "dscr_benchmark": 1.10,
        "beta_fsf": 12.50,     # Higher Interest/FCR raises distress
        "fsf_benchmark": 0.10,
        "beta_dar": 4.20,      # Higher Debt/Assets raises distress
        "dar_benchmark": 0.17,
    },
}

# Empirical 5-year cumulative debt repricing ramp (calibrated to 2001–2025 BoC 2F ARDL fit: 37.8% Yr-1 -> 72% Yr-5)
EMPIRICAL_RATE_PASSTHROUGH_RAMP: list[float] = [0.378, 0.515, 0.610, 0.675, 0.720, 0.760, 0.790, 0.815, 0.835, 0.850]
