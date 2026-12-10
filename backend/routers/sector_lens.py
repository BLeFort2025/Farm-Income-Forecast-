"""Unified Commodity & Farm Sector endpoints across Overview, Drivers, and Multi-Year Expense Profiles."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.db import query_dicts, query_one
from backend.expense_helpers import (
    EXPENSE_TO_FIPI_GROUP,
    get_annual_fipi_series,
    get_omafa_brm_benchmarks,
)

router = APIRouter(prefix="/api/sector", tags=["sector-lens"])

# Canonical Global Commodity / Farm Sector catalog mapping each choice cleanly to:
# - exact ATDP farm_type (for multi-year expenses, NOI, balance sheets, farm families)
# - exact StatCan cash receipt commodity (for commodity-specific receipts, 2026 YTD, FPPI)
# - exact OMAFA Ontario County map commodity
# - honest granularity disclosure when a crop (e.g. Grain Corn) sits inside a rotated NAICS farm sector
SECTOR_PROFILES: list[dict[str, Any]] = [
    {
        "id": "all",
        "label": "All Agriculture (All Farms)",
        "group": "All",
        "farm_type": "All Farm Types",
        "cash_receipt_commodity": None,
        "omafa_commodity": "Total Farm Cash Receipts",
        "receipt_category": "all",
        "is_sub_commodity": False,
        "granularity_note": None,
    },
    # Specific Grains & Oilseeds (exact commodity revenues + Oilseed & Grain tax/expense profile)
    {
        "id": "corn",
        "label": "Grain Corn (Oilseed & Grain Farms)",
        "short_label": "Grain Corn",
        "group": "Grains & Oilseeds",
        "farm_type": "Oilseed & Grain",
        "cash_receipt_commodity": "Corn for grain",
        "atdp_revenue_metric": "Revenue - Corn",
        "omafa_commodity": "Corn",
        "receipt_category": "Crops",
        "is_sub_commodity": True,
        "granularity_note": "Cash receipts, 2026 YTD pulse, Ontario county maps, and the OMAFA Jan 2026 per-acre budget are exact Grain Corn figures. Multi-year tax expense profiles, NOI, balance sheets, and farm family income reflect Oilseed & Grain farms (which grow corn, soybeans, and wheat in rotation).",
    },
    {
        "id": "soybeans",
        "label": "Soybeans (Oilseed & Grain Farms)",
        "short_label": "Soybeans",
        "group": "Grains & Oilseeds",
        "farm_type": "Oilseed & Grain",
        "cash_receipt_commodity": "Soybeans",
        "atdp_revenue_metric": "Revenue - Soybeans",
        "omafa_commodity": "Soybeans",
        "receipt_category": "Crops",
        "is_sub_commodity": True,
        "granularity_note": "Cash receipts, 2026 YTD pulse, and Ontario county maps are exact Soybean figures. Multi-year tax expense profiles, NOI, balance sheets, and farm family income reflect Oilseed & Grain farms (corn/soybean/wheat rotations).",
    },
    {
        "id": "wheat",
        "label": "Wheat (Oilseed & Grain Farms)",
        "short_label": "Wheat",
        "group": "Grains & Oilseeds",
        "farm_type": "Oilseed & Grain",
        "cash_receipt_commodity": "Wheat (except durum wheat)",
        "atdp_revenue_metric": "Revenue - Wheat",
        "omafa_commodity": "Wheat",
        "receipt_category": "Crops",
        "is_sub_commodity": True,
        "granularity_note": "Cash receipts, 2026 YTD pulse, and Ontario county maps are exact Wheat figures. Multi-year tax expense profiles, NOI, balance sheets, and farm family income reflect Oilseed & Grain farms.",
    },
    {
        "id": "canola",
        "label": "Canola (Oilseed & Grain Farms)",
        "short_label": "Canola",
        "group": "Grains & Oilseeds",
        "farm_type": "Oilseed & Grain",
        "cash_receipt_commodity": "Canola (including rapeseed)",
        "atdp_revenue_metric": "Revenue - Canola (rapeseed)",
        "omafa_commodity": "Canola",
        "receipt_category": "Crops",
        "is_sub_commodity": True,
        "granularity_note": "Cash receipts and 2026 YTD pulse are exact Canola figures. Multi-year tax expense profiles, NOI, balance sheets, and farm family income reflect Oilseed & Grain farms.",
    },
    {
        "id": "oilseed_grain",
        "label": "Oilseed & Grain (All Field Crops)",
        "short_label": "Oilseed & Grain",
        "group": "Grains & Oilseeds",
        "farm_type": "Oilseed & Grain",
        "cash_receipt_commodity": None,
        "omafa_commodity": "Corn",
        "receipt_category": "Crops",
        "is_sub_commodity": False,
        "granularity_note": "Direct 1:1 Statistics Canada NAICS farm sector (Oilseed & Grain farming) across expenses, NOI, balance sheets, and farm families.",
    },
    # Livestock & Animal Products (1:1 commodity & farm sector!)
    {
        "id": "dairy",
        "label": "Dairy",
        "short_label": "Dairy",
        "group": "Livestock & Animal Products",
        "farm_type": "Dairy",
        "cash_receipt_commodity": "Unprocessed milk from bovine",
        "atdp_revenue_metric": "Revenue - Dairy products",
        "omafa_commodity": "Dairy Products",
        "receipt_category": "Livestock",
        "is_sub_commodity": False,
        "granularity_note": "Direct 1:1 commodity and farm sector match across cash receipts, multi-year expenses, NOI, balance sheets, and farm family income.",
    },
    {
        "id": "beef",
        "label": "Beef Cattle & Feedlots",
        "short_label": "Beef Cattle",
        "group": "Livestock & Animal Products",
        "farm_type": "Beef Cattle & Feedlots",
        "cash_receipt_commodity": "Cattle",
        "atdp_revenue_metric": "Revenue - Cattle",
        "omafa_commodity": "Cattle (Steers & Heifers)",
        "receipt_category": "Livestock",
        "is_sub_commodity": False,
        "granularity_note": "Direct 1:1 commodity and farm sector match across cattle receipts, multi-year expenses, NOI, balance sheets, and farm family income.",
    },
    {
        "id": "hogs",
        "label": "Hogs & Pigs",
        "short_label": "Hogs",
        "group": "Livestock & Animal Products",
        "farm_type": "Hogs & Pigs",
        "cash_receipt_commodity": "Hogs",
        "atdp_revenue_metric": "Revenue - Swine",
        "omafa_commodity": "Hogs",
        "receipt_category": "Livestock",
        "is_sub_commodity": False,
        "granularity_note": "Direct 1:1 commodity and farm sector match across hog receipts, multi-year expenses, NOI, balance sheets, and farm family income.",
    },
    {
        "id": "poultry_eggs",
        "label": "Poultry & Eggs",
        "short_label": "Poultry & Eggs",
        "group": "Livestock & Animal Products",
        "farm_type": "Poultry & Eggs",
        "cash_receipt_commodity": "Chickens for meat",
        "atdp_revenue_metric": "Revenue - Poultry and eggs",
        "omafa_commodity": "Chickens",
        "receipt_category": "Livestock",
        "is_sub_commodity": False,
        "granularity_note": "Direct 1:1 sector match across poultry/egg receipts, multi-year expenses, NOI, balance sheets, and farm family income.",
    },
    # Horticulture & Specialty Crops
    {
        "id": "greenhouse",
        "label": "Greenhouse & Nursery",
        "short_label": "Greenhouse & Nursery",
        "group": "Horticulture & Specialty",
        "farm_type": "Greenhouse & Nursery",
        "cash_receipt_commodity": "Fresh vegetables - greenhouse",
        "atdp_revenue_metric": "Revenue - Greenhouse, nursery and floriculture products",
        "omafa_commodity": "Greenhouse Vegetables",
        "receipt_category": "Crops",
        "is_sub_commodity": False,
        "granularity_note": "Direct 1:1 sector match across greenhouse/nursery expenses, NOI, balance sheets, and farm family income.",
    },
    {
        "id": "potatoes",
        "label": "Potatoes",
        "short_label": "Potatoes",
        "group": "Horticulture & Specialty",
        "farm_type": "Potatoes",
        "cash_receipt_commodity": "Fresh potatoes",
        "atdp_revenue_metric": "Revenue - Potatoes",
        "omafa_commodity": "Potatoes",
        "receipt_category": "Crops",
        "is_sub_commodity": False,
        "granularity_note": "Direct 1:1 commodity and farm sector match across potato receipts, multi-year expenses, NOI, balance sheets, and farm family income.",
    },
    {
        "id": "fruit",
        "label": "Fruit & Tree Nuts",
        "short_label": "Fruit & Tree Nuts",
        "group": "Horticulture & Specialty",
        "farm_type": "Fruit & Tree Nuts",
        "cash_receipt_commodity": "Total fresh fruit",
        "atdp_revenue_metric": "Revenue - Fruits",
        "omafa_commodity": "Fruit",
        "receipt_category": "Crops",
        "is_sub_commodity": False,
        "granularity_note": "Direct 1:1 sector match across fruit farm expenses, NOI, balance sheets, and farm family income.",
    },
    {
        "id": "vegetables",
        "label": "Field Vegetables & Melons",
        "short_label": "Vegetables & Melons",
        "group": "Horticulture & Specialty",
        "farm_type": "Vegetables & Melons",
        "cash_receipt_commodity": "Fresh vegetables - field",
        "atdp_revenue_metric": "Revenue - Vegetables (non-greenhouse)",
        "omafa_commodity": "Field Vegetables",
        "receipt_category": "Crops",
        "is_sub_commodity": False,
        "granularity_note": "Direct 1:1 sector match across non-greenhouse vegetable farm expenses, NOI, balance sheets, and farm family income.",
    },
]

SECTOR_BY_ID = {s["id"]: s for s in SECTOR_PROFILES}

# Clean ATDP leaf expense items grouped into official ATDP cost pillars (reconcile to Total operating expenses)
ATDP_EXPENSE_TAXONOMY: list[tuple[str, str, str]] = [
    # (exact StatCan metric, plain-English label, pillar)
    ("Expense - Fertilizers and lime", "Fertilizers & Lime", "Crop Inputs"),
    ("Expense - Pesticides", "Pesticides & Crop Protection", "Crop Inputs"),
    ("Expense - Seeds and plants", "Seeds & Plants", "Crop Inputs"),
    ("Expense - Livestock purchases", "Livestock Purchases", "Livestock & Feed"),
    ("Expense - Feed, supplements, straw, and bedding", "Feed, Supplements & Bedding", "Livestock & Feed"),
    ("Expense - Veterinary fees, medicine, and breeding fees", "Vet, Medicine & Breeding", "Livestock & Feed"),
    ("Expense - Net fuel expenses, machinery and motor vehicles", "Machinery & Vehicle Fuel", "Machinery & Fuel"),
    ("Expense - Repairs, licenses and insurance, machinery and motor vehicles", "Machinery Repairs & Licenses", "Machinery & Fuel"),
    ("Expense - Salaries and wages, including benefits related to employee salaries", "Salaries & Wages", "General & Overhead"),
    ("Expense - Rent (land, buildings, quota)", "Land, Building & Quota Rent", "General & Overhead"),
    ("Expense - Net interest expenses and bank charges", "Interest & Bank Charges", "General & Overhead"),
    ("Expense - Custom work and machine rental", "Custom Work & Machine Rental", "General & Overhead"),
    ("Expense - Insurance", "Farm & Crop Insurance", "General & Overhead"),
    ("Expense - Net property taxes", "Property Taxes", "General & Overhead"),
    ("Expense - Repairs and maintenance to farm buildings and fences", "Building & Fence Repairs", "General & Overhead"),
    ("Expense - Electricity (farm share)", "Electricity", "General & Overhead"),
    ("Expense - Heating fuel and curing fuel (farm share)", "Heating & Drying Fuel", "General & Overhead"),
    ("Expense - Telephone (farm share)", "Telephone & Telecom", "General & Overhead"),
    ("Expense - Marketing expenses", "Marketing & Elevating Fees", "General & Overhead"),
    ("Expense - Miscellaneous farm expenses", "Miscellaneous Expenses", "General & Overhead"),
]

ATDP_REVENUE_LEAVES: list[tuple[str, str]] = [
    ("Revenue - Corn", "Grain Corn"),
    ("Revenue - Soybeans", "Soybeans"),
    ("Revenue - Wheat", "Wheat"),
    ("Revenue - Canola (rapeseed)", "Canola"),
    ("Revenue - Barley", "Barley"),
    ("Revenue - Oats", "Oats"),
    ("Revenue - Mixed grains", "Mixed Grains"),
    ("Revenue - Other and non-specified grains and oilseeds", "Other Grains & Oilseeds"),
    ("Revenue - Potatoes", "Potatoes"),
    ("Revenue - Fruits", "Fruits"),
    ("Revenue - Vegetables (non-greenhouse)", "Field Vegetables"),
    ("Revenue - Greenhouse, nursery and floriculture products", "Greenhouse & Nursery"),
    ("Revenue - Forage crops (including seeds)", "Forage & Hay"),
    ("Revenue - Other crops", "Other Crops"),
    ("Revenue - Cattle", "Cattle"),
    ("Revenue - Swine", "Hogs / Swine"),
    ("Revenue - Poultry and eggs", "Poultry & Eggs"),
    ("Revenue - Dairy products", "Dairy Products"),
    ("Revenue - Sheep, lambs and goats", "Sheep, Lambs & Goats"),
    ("Revenue - Other livestock and animal products", "Other Livestock"),
    ("Revenue - Program payments and insurance proceeds", "Program Payments & Insurance"),
    ("Revenue - Custom work and machine rental", "Custom Work Revenue"),
    ("Revenue - Miscellaneous revenues", "Other Farm Revenues"),
]


def _get_profile(sector_id: str) -> dict[str, Any]:
    prof = SECTOR_BY_ID.get(sector_id)
    if not prof:
        raise HTTPException(status_code=400, detail=f"Unknown sector_id: {sector_id}")
    return prof


def _val_col(basis: str) -> str:
    return "value_real" if basis == "real" else "value_nominal"


@router.get("/overview")
def get_sector_overview(
    geo: str = Query("ON"),
    sector_id: str = Query("corn"),
    year: int = Query(2025),
    estimate_type: str = Query("Average per farm"),
    revenue_class: str = Query("All revenue classes"),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
    include_legacy: bool = Query(False),
) -> dict[str, Any]:
    """Unified Sector + Commodity Overview (2015-2025, optionally extended to 1993)."""
    prof = _get_profile(sector_id)
    farm_type = prof["farm_type"]
    vcol = _val_col(basis)
    eff_year = max(2015, min(2025, year))

    # Fetch 2015-2025 ATDP annual headline series
    rows = query_dicts(
        f"""
        SELECT year,
               MAX(CASE WHEN metric = 'Number of farms' AND estimate_type = 'Farms reporting' THEN value_nominal END) AS farm_count,
               MAX(CASE WHEN metric = 'Revenue - Total operating revenues' AND estimate_type = ? THEN {vcol} END) AS revenues,
               MAX(CASE WHEN metric = 'Revenue - Total crop revenues' AND estimate_type = ? THEN {vcol} END) AS crop_rev,
               MAX(CASE WHEN metric = 'Revenue - Total livestock and animal product revenues' AND estimate_type = ? THEN {vcol} END) AS lvst_rev,
               MAX(CASE WHEN metric = 'Revenue - Program payments and insurance proceeds' AND estimate_type = ? THEN {vcol} END) AS prog_rev,
               MAX(CASE WHEN metric = 'Expense - Total operating expenses' AND estimate_type = ? THEN {vcol} END) AS expenses,
               MAX(CASE WHEN metric = 'Expense - Total crop expenses' AND estimate_type = ? THEN {vcol} END) AS crop_exp,
               MAX(CASE WHEN metric = 'Expense - Total livestock expenses' AND estimate_type = ? THEN {vcol} END) AS lvst_exp,
               MAX(CASE WHEN metric = 'Expense - Total machinery expenses' AND estimate_type = ? THEN {vcol} END) AS mach_exp,
               MAX(CASE WHEN metric = 'Expense - Total general expenses' AND estimate_type = ? THEN {vcol} END) AS gen_exp,
               MAX(CASE WHEN metric = 'Net operating income' AND estimate_type = ? THEN {vcol} END) AS noi,
               MAX(CASE WHEN metric = 'Net market income' AND estimate_type = ? THEN {vcol} END) AS net_market_income,
               MAX(CASE WHEN metric = 'Net program payments' AND estimate_type = ? THEN {vcol} END) AS net_program_payments,
               MAX(CASE WHEN metric LIKE 'Expense - Capital cost allowance%' AND estimate_type = ? THEN {vcol} END) AS cca,
               MAX(CASE WHEN metric = 'Net operating income adjusted for capital cost allowance' AND estimate_type = ? THEN {vcol} END) AS noi_adj_cca
        FROM farm_type_financials
        WHERE geo_code = ? AND farm_type = ? AND revenue_class = ?
        GROUP BY year
        ORDER BY year
        """,
        [estimate_type] * 14 + [geo, farm_type, revenue_class],
    )

    by_y = {int(r["year"]): r for r in rows}
    cur = by_y.get(eff_year, {})
    pri = by_y.get(eff_year - 1, {})

    def kpi_block(label: str, field: str, unit: str = "currency") -> dict[str, Any]:
        cv = cur.get(field)
        pv = pri.get(field)
        five = [by_y[y].get(field) for y in range(eff_year - 5, eff_year) if y in by_y and by_y[y].get(field) is not None]
        avg5 = sum(five) / len(five) if five else None
        diff = (cv - pv) if (cv is not None and pv is not None) else None
        pct = (diff / abs(pv) * 100.0) if (diff is not None and pv and abs(pv) > 1) else None
        vs5 = ((cv - avg5) / abs(avg5) * 100.0) if (cv is not None and avg5 and abs(avg5) > 1) else None
        return {"label": label, "unit": unit, "current": cv, "prior": pv, "yoy_diff": diff, "yoy_pct": pct, "vs_5yr_pct": vs5}

    rev_c = cur.get("revenues")
    noi_c = cur.get("noi")
    exp_c = cur.get("expenses")
    rev_p = pri.get("revenues")
    noi_p = pri.get("noi")
    margin_c = (noi_c / rev_c * 100.0) if (rev_c and rev_c > 0 and noi_c is not None) else None
    margin_p = (noi_p / rev_p * 100.0) if (rev_p and rev_p > 0 and noi_p is not None) else None

    kpis = {
        "noi": kpi_block("Net Operating Income (NOI)", "noi"),
        "net_market_income": kpi_block("Net Market Income", "net_market_income"),
        "noi_adj_cca": kpi_block("NOI Adjusted for CCA", "noi_adj_cca"),
        "revenues": kpi_block("Total Operating Revenues", "revenues"),
        "expenses": kpi_block("Total Operating Expenses", "expenses"),
        "farm_count": cur.get("farm_count"),
        "operating_margin": {
            "label": "Operating Margin",
            "unit": "percent",
            "current": margin_c,
            "prior": margin_p,
            "yoy_diff": (margin_c - margin_p) if (margin_c is not None and margin_p is not None) else None,
            "expense_ratio": (exp_c / rev_c * 100.0) if (rev_c and rev_c > 0 and exp_c is not None) else None,
        },
    }

    # Sector accounting waterfall
    other_rev = (rev_c or 0) - ((cur.get("crop_rev") or 0) + (cur.get("lvst_rev") or 0) + (cur.get("prog_rev") or 0))
    waterfall = [
        {"label": "Crop Revenues", "value": cur.get("crop_rev") or 0, "kind": "add"},
        {"label": "Livestock Revenues", "value": cur.get("lvst_rev") or 0, "kind": "add"},
        {"label": "Program Payments", "value": cur.get("prog_rev") or 0, "kind": "program"},
        {"label": "Other Revenues", "value": other_rev, "kind": "add"},
        {"label": "Total Revenues", "value": rev_c or 0, "kind": "subtotal"},
        {"label": "Crop Inputs", "value": -(cur.get("crop_exp") or 0), "kind": "subtract"},
        {"label": "Livestock & Feed", "value": -(cur.get("lvst_exp") or 0), "kind": "subtract"},
        {"label": "Machinery & Fuel", "value": -(cur.get("mach_exp") or 0), "kind": "subtract"},
        {"label": "General Overhead", "value": -(cur.get("gen_exp") or 0), "kind": "subtract"},
        {"label": "Net Operating Income", "value": noi_c or 0, "kind": "total"},
        {"label": "CCA (Depreciation)", "value": -(cur.get("cca") or 0), "kind": "subtract"},
        {"label": "NOI After CCA", "value": cur.get("noi_adj_cca") or 0, "kind": "total"},
    ]

    # Exact revenue composition inside this sector (e.g., Corn vs Soybeans vs Wheat inside Ontario Oilseed & Grain!)
    rev_metrics = [m[0] for m in ATDP_REVENUE_LEAVES]
    lbl_map = dict(ATDP_REVENUE_LEAVES)
    ph = ",".join("?" for _ in rev_metrics)
    rev_mix_rows = query_dicts(
        f"""
        SELECT metric, {vcol} AS val
        FROM farm_type_financials
        WHERE geo_code = ? AND year = ? AND farm_type = ?
          AND revenue_class = ? AND estimate_type = ? AND metric IN ({ph})
          AND COALESCE({vcol}, 0) > 0
        ORDER BY {vcol} DESC
        """,
        [geo, eff_year, farm_type, revenue_class, estimate_type, *rev_metrics],
    )
    revenue_mix = [
        {
            "metric": r["metric"],
            "label": lbl_map.get(r["metric"], r["metric"].replace("Revenue - ", "")),
            "value": r["val"],
            "share_pct": (r["val"] / rev_c * 100.0) if (rev_c and rev_c > 0) else None,
            "is_focus": r["metric"] == prof.get("atdp_revenue_metric"),
        }
        for r in rev_mix_rows
    ]

    # Build multi-year history (optionally prepending 1993-2014 legacy ATDP for Average per farm)
    history: list[dict[str, Any]] = []
    if include_legacy and estimate_type == "Average per farm" and revenue_class == "All revenue classes":
        leg_rows = query_dicts(
            f"""
            SELECT year,
                   MAX(CASE WHEN metric = 'Revenue - Total operating revenues' THEN {vcol} END) AS revenues,
                   MAX(CASE WHEN metric = 'Expense - Total operating expenses' THEN {vcol} END) AS expenses,
                   MAX(CASE WHEN metric = 'Net operating income' THEN {vcol} END) AS noi,
                   MAX(CASE WHEN metric = 'Net operating income adjusted for capital cost allowance' THEN {vcol} END) AS noi_adj_cca
            FROM farm_type_history_legacy
            WHERE geo_code = ? AND farm_type = ? AND year < 2015
            GROUP BY year
            ORDER BY year
            """,
            [geo, farm_type],
        )
        for lr in leg_rows:
            rv = lr["revenues"]
            ni = lr["noi"]
            history.append(
                {
                    "year": int(lr["year"]),
                    "series": "legacy_1993_2014",
                    "revenues": rv,
                    "expenses": lr["expenses"],
                    "noi": ni,
                    "net_market_income": None,
                    "noi_adj_cca": lr["noi_adj_cca"],
                    "margin_pct": (ni / rv * 100.0) if (rv and rv > 0 and ni is not None) else None,
                }
            )
    for r in rows:
        rv = r["revenues"]
        ni = r["noi"]
        history.append(
            {
                "year": int(r["year"]),
                "series": "modern_2015_2025",
                "revenues": rv,
                "expenses": r["expenses"],
                "noi": ni,
                "net_market_income": r["net_market_income"],
                "noi_adj_cca": r["noi_adj_cca"],
                "margin_pct": (ni / rv * 100.0) if (rv and rv > 0 and ni is not None) else None,
            }
        )

    # Commodity-specific spot card (exact macro provincial cash receipts + 2026 YTD pulse!)
    commodity_spotlight = None
    raw_comm = prof.get("cash_receipt_commodity")
    if raw_comm:
        cr_curr = query_one(
            f"SELECT {vcol} AS val FROM cash_receipts_annual WHERE geo_code = ? AND year = ? AND raw_commodity = ?",
            [geo, eff_year, raw_comm],
        )
        cr_prev = query_one(
            f"SELECT {vcol} AS val FROM cash_receipts_annual WHERE geo_code = ? AND year = ? AND raw_commodity = ?",
            [geo, eff_year - 1, raw_comm],
        )
        cr_tot = query_one(
            f"SELECT {vcol} AS val FROM cash_receipts_annual WHERE geo_code = ? AND year = ? AND raw_commodity = 'Total farm cash receipts'",
            [geo, eff_year],
        )
        # 2026 Q1-Q3 YTD vs 2025 Q1-Q3
        q_rows = query_dicts(
            """
            SELECT year, SUM(value_nominal) AS ytd
            FROM cash_receipts_quarterly
            WHERE geo_code = ? AND raw_commodity = ? AND year IN (2025, 2026) AND quarter <= 3
            GROUP BY year
            """,
            [geo, raw_comm],
        )
        qmap = {int(q["year"]): q["ytd"] for q in q_rows}
        cv = cr_curr["val"] if cr_curr else None
        pv = cr_prev["val"] if cr_prev else None
        tv = cr_tot["val"] if cr_tot else None
        ytd_26 = qmap.get(2026)
        ytd_25 = qmap.get(2025)
        commodity_spotlight = {
            "raw_commodity": raw_comm,
            "label": prof.get("short_label", prof["label"]),
            "annual_receipts": cv,
            "prior_receipts": pv,
            "yoy_diff": (cv - pv) if (cv is not None and pv is not None) else None,
            "yoy_pct": ((cv - pv) / abs(pv) * 100.0) if (cv is not None and pv and abs(pv) > 1) else None,
            "share_of_prov_fcr": (cv / tv * 100.0) if (cv is not None and tv and tv > 0) else None,
            "ytd_2026_q3": ytd_26,
            "ytd_2025_q3": ytd_25,
            "ytd_pct": ((ytd_26 - ytd_25) / abs(ytd_25) * 100.0) if (ytd_26 is not None and ytd_25 and abs(ytd_25) > 1) else None,
        }

    return {
        "geo": geo,
        "year": eff_year,
        "basis": basis,
        "estimate_type": estimate_type,
        "revenue_class": revenue_class,
        "profile": prof,
        "kpis": kpis,
        "waterfall": waterfall,
        "revenue_mix": revenue_mix,
        "history": history,
        "commodity_spotlight": commodity_spotlight,
    }


@router.get("/drivers")
def get_sector_drivers(
    geo: str = Query("ON"),
    sector_id: str = Query("corn"),
    year: int = Query(2025),
    compare_to: str = Query("prior"),
    estimate_type: str = Query("Average per farm"),
    revenue_class: str = Query("All revenue classes"),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
    top_n: int = Query(5, ge=3, le=10),
) -> dict[str, Any]:
    """100%-reconciled Sector Variance Waterfall decomposing Net Operating Income change."""
    prof = _get_profile(sector_id)
    farm_type = prof["farm_type"]
    vcol = _val_col(basis)
    eff_year = max(2016, min(2025, year))

    if compare_to == "prior":
        base_years = [eff_year - 1]
        base_label = str(eff_year - 1)
    elif compare_to == "5yr_avg":
        base_years = list(range(max(2015, eff_year - 5), eff_year))
        base_label = f"{base_years[0]}–{base_years[-1]} Avg"
    else:
        try:
            byr = max(2015, min(2024, int(compare_to)))
            base_years = [byr]
            base_label = str(byr)
        except ValueError:
            base_years = [eff_year - 1]
            base_label = str(eff_year - 1)

    ph = ",".join("?" for _ in base_years)

    curr_rows = query_dicts(
        f"""
        SELECT metric, {vcol} AS val
        FROM farm_type_financials
        WHERE geo_code = ? AND year = ? AND farm_type = ? AND revenue_class = ? AND estimate_type = ?
        """,
        [geo, eff_year, farm_type, revenue_class, estimate_type],
    )
    base_rows = query_dicts(
        f"""
        SELECT metric, AVG({vcol}) AS val
        FROM farm_type_financials
        WHERE geo_code = ? AND year IN ({ph}) AND farm_type = ? AND revenue_class = ? AND estimate_type = ?
        GROUP BY metric
        """,
        [geo, *base_years, farm_type, revenue_class, estimate_type],
    )
    cur_map = {r["metric"]: float(r["val"] or 0.0) for r in curr_rows}
    bas_map = {r["metric"]: float(r["val"] or 0.0) for r in base_rows}

    start_val = bas_map.get("Net operating income", 0.0)
    end_val = cur_map.get("Net operating income", 0.0)
    net_change = end_val - start_val

    tot_rev_diff = cur_map.get("Revenue - Total operating revenues", 0.0) - bas_map.get("Revenue - Total operating revenues", 0.0)
    tot_exp_diff = cur_map.get("Expense - Total operating expenses", 0.0) - bas_map.get("Expense - Total operating expenses", 0.0)

    rev_movers = []
    for raw_m, lbl in ATDP_REVENUE_LEAVES:
        cv = cur_map.get(raw_m, 0.0)
        bv = bas_map.get(raw_m, 0.0)
        diff = cv - bv
        rev_movers.append(
            {
                "name": lbl,
                "raw_name": raw_m,
                "bucket": "Program Payments" if "Program" in lbl else "Operating Revenues",
                "subgroup": farm_type,
                "base": bv,
                "current": cv,
                "raw_diff": diff,
                "income_impact": diff,
                "pct_change": (diff / abs(bv) * 100.0) if abs(bv) > 1 else None,
            }
        )

    exp_movers = []
    for raw_m, lbl, pillar in ATDP_EXPENSE_TAXONOMY:
        cv = cur_map.get(raw_m, 0.0)
        bv = bas_map.get(raw_m, 0.0)
        diff = cv - bv
        exp_movers.append(
            {
                "name": lbl,
                "raw_name": raw_m,
                "bucket": "Operating Expenses",
                "subgroup": pillar,
                "base": bv,
                "current": cv,
                "raw_diff": diff,
                "income_impact": -diff,
                "pct_change": (diff / abs(bv) * 100.0) if abs(bv) > 1 else None,
            }
        )

    def pick_top(items: list[dict], target_total: float, other_lbl: str, bucket: str, limit: int):
        ranked = sorted(items, key=lambda x: abs(x["income_impact"]), reverse=True)
        picked = [x for x in ranked[:limit] if abs(x["income_impact"]) >= 50]
        picked_sum = sum(x["income_impact"] for x in picked)
        residual = target_total - picked_sum
        out = [
            {
                "label": x["name"],
                "bucket": x["bucket"],
                "impact": x["income_impact"],
                "kind": "positive" if x["income_impact"] >= 0 else "negative",
            }
            for x in picked
        ]
        if abs(residual) >= 1:
            out.append(
                {
                    "label": other_lbl,
                    "bucket": bucket,
                    "impact": residual,
                    "kind": "positive" if residual >= 0 else "negative",
                }
            )
        return out

    steps: list[dict[str, Any]] = [
        {"label": f"{base_label} NOI", "bucket": "Baseline", "impact": start_val, "kind": "start"}
    ]
    steps.extend(pick_top(rev_movers, tot_rev_diff, "Other Revenues", "Operating Revenues", top_n))
    steps.extend(pick_top(exp_movers, -tot_exp_diff, "Other Expenses", "Operating Expenses", top_n))

    driver_sum = sum(s["impact"] for s in steps if s["kind"] not in ("start", "end"))
    gap = net_change - driver_sum
    if abs(gap) >= 1:
        steps.append(
            {"label": "Rounding / Other", "bucket": "Adjustment", "impact": gap, "kind": "positive" if gap >= 0 else "negative"}
        )
    steps.append({"label": f"{eff_year} NOI", "bucket": "Result", "impact": end_val, "kind": "end"})

    impacts = [s["impact"] for s in steps if s["kind"] in ("positive", "negative")]
    pos = sum(x for x in impacts if x > 0)
    neg = sum(x for x in impacts if x < 0)

    pillar_summary = [
        {"label": "Total Revenue Shift", "impact": tot_rev_diff},
        {"label": "Crop Inputs (Inverse)", "impact": -(cur_map.get("Expense - Total crop expenses", 0.0) - bas_map.get("Expense - Total crop expenses", 0.0))},
        {"label": "Livestock & Feed (Inverse)", "impact": -(cur_map.get("Expense - Total livestock expenses", 0.0) - bas_map.get("Expense - Total livestock expenses", 0.0))},
        {"label": "Machinery & Fuel (Inverse)", "impact": -(cur_map.get("Expense - Total machinery expenses", 0.0) - bas_map.get("Expense - Total machinery expenses", 0.0))},
        {"label": "General Overhead (Inverse)", "impact": -(cur_map.get("Expense - Total general expenses", 0.0) - bas_map.get("Expense - Total general expenses", 0.0))},
    ]

    full_line_items = sorted([*rev_movers, *exp_movers], key=lambda x: abs(x["income_impact"]), reverse=True)

    return {
        "geo": geo,
        "year": eff_year,
        "compare_label": base_label,
        "measure": "noi",
        "measure_label": f"{farm_type} Net Operating Income ({estimate_type})",
        "basis": basis,
        "profile": prof,
        "start_value": start_val,
        "end_value": end_val,
        "net_change": net_change,
        "net_change_pct": (net_change / abs(start_val) * 100.0) if abs(start_val) > 1 else None,
        "total_positive_drivers": pos,
        "total_negative_drags": neg,
        "reconciliation_check": round((start_val + pos + neg) - end_val, 2),
        "pillar_summary": pillar_summary,
        "waterfall_steps": steps,
        "full_line_items": full_line_items,
    }


@router.get("/expenses")
def get_sector_expenses(
    geo: str = Query("ON"),
    sector_id: str = Query("corn"),
    year: int = Query(2025),
    estimate_type: str = Query("Average per farm"),
    revenue_class: str = Query("All revenue classes"),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
    include_legacy: bool = Query(False),
) -> dict[str, Any]:
    """Complete in-year AND multi-year detailed expense profile for a specific Province × Farm Sector."""
    prof = _get_profile(sector_id)
    farm_type = prof["farm_type"]
    vcol = _val_col(basis)
    eff_year = max(2015, min(2025, year))

    exp_metrics = [m[0] for m in ATDP_EXPENSE_TAXONOMY]
    meta_map = {m[0]: (m[1], m[2]) for m in ATDP_EXPENSE_TAXONOMY}
    summary_metrics = [
        "Revenue - Total operating revenues",
        "Expense - Total operating expenses",
        "Expense - Total crop expenses",
        "Expense - Total livestock expenses",
        "Expense - Total machinery expenses",
        "Expense - Total general expenses",
        "Expense - Capital cost allowance (CCA) and amortization of tangible assets",
        "Net operating income",
    ]
    all_m = [*exp_metrics, *summary_metrics]
    ph = ",".join("?" for _ in all_m)

    # Fetch 2015-2025 full matrix for this geo & sector (fast <15ms DuckDB query)
    rows = query_dicts(
        f"""
        SELECT year, metric, {vcol} AS val, status
        FROM farm_type_financials
        WHERE geo_code = ? AND farm_type = ? AND revenue_class = ? AND estimate_type = ?
          AND metric IN ({ph})
        ORDER BY year
        """,
        [geo, farm_type, revenue_class, estimate_type, *all_m],
    )

    farm_cnt_row = query_one(
        """
        SELECT value_nominal AS cnt FROM farm_type_financials
        WHERE geo_code = ? AND year = ? AND farm_type = ? AND revenue_class = ?
          AND estimate_type = 'Farms reporting' AND metric = 'Number of farms'
        """,
        [geo, eff_year, farm_type, revenue_class],
    )

    by_yr_metric: dict[int, dict[str, float | None]] = {}
    status_cur: dict[str, str | None] = {}
    for r in rows:
        yr = int(r["year"])
        by_yr_metric.setdefault(yr, {})[r["metric"]] = r["val"]
        if yr == eff_year:
            status_cur[r["metric"]] = r["status"]

    # Optional 1993-2014 legacy extension (when Average per farm + All revenue classes)
    if include_legacy and estimate_type == "Average per farm" and revenue_class == "All revenue classes":
        leg_rows = query_dicts(
            f"""
            SELECT year, metric, {vcol} AS val
            FROM farm_type_history_legacy
            WHERE geo_code = ? AND farm_type = ? AND year < 2015 AND metric IN ({ph})
            ORDER BY year
            """,
            [geo, farm_type, *all_m],
        )
        for lr in leg_rows:
            by_yr_metric.setdefault(int(lr["year"]), {})[lr["metric"]] = lr["val"]

    cur = by_yr_metric.get(eff_year, {})
    pri = by_yr_metric.get(eff_year - 1, {})
    rev_cur = float(cur.get("Revenue - Total operating revenues") or 0.0)
    tot_exp_cur = float(cur.get("Expense - Total operating expenses") or 0.0)
    tot_exp_pri = pri.get("Expense - Total operating expenses")
    cca_cur = cur.get("Expense - Capital cost allowance (CCA) and amortization of tangible assets")
    cca_pri = pri.get("Expense - Capital cost allowance (CCA) and amortization of tangible assets")

    # Build 20 detailed expense items for focus year
    items = []
    pillar_acc: dict[str, dict[str, float]] = {}
    for raw_m, lbl, pillar in ATDP_EXPENSE_TAXONOMY:
        cv = cur.get(raw_m)
        pv = pri.get(raw_m)
        diff = (cv - pv) if (cv is not None and pv is not None) else None
        pct = (diff / abs(pv) * 100.0) if (diff is not None and pv and abs(pv) > 1) else None
        items.append(
            {
                "raw_item": raw_m,
                "item": lbl,
                "pillar": pillar,
                "current": cv,
                "prior": pv,
                "diff": diff,
                "pct_change": pct,
                "share_of_opex": (cv / tot_exp_cur * 100.0) if (cv is not None and tot_exp_cur > 0) else None,
                "pct_of_rev": (cv / rev_cur * 100.0) if (cv is not None and rev_cur > 0) else None,
                "status": status_cur.get(raw_m),
            }
        )
        pa = pillar_acc.setdefault(pillar, {"current": 0.0, "prior": 0.0})
        pa["current"] += float(cv or 0.0)
        pa["prior"] += float(pv or 0.0)

    items.sort(key=lambda x: x["current"] or -1, reverse=True)

    pillars = sorted(
        [
            {
                "pillar": p,
                "current": v["current"],
                "prior": v["prior"],
                "diff": v["current"] - v["prior"],
                "pct_change": ((v["current"] - v["prior"]) / abs(v["prior"]) * 100.0) if abs(v["prior"]) > 1 else None,
                "share_of_opex": (v["current"] / tot_exp_cur * 100.0) if tot_exp_cur > 0 else None,
                "pct_of_rev": (v["current"] / rev_cur * 100.0) if rev_cur > 0 else None,
            }
            for p, v in pillar_acc.items()
        ],
        key=lambda x: x["current"],
        reverse=True,
    )

    # Multi-year pillar history AND individual line-item history over time ($, % of Rev, % of OpEx)!
    sorted_years = sorted(by_yr_metric.keys())
    pillar_history = []
    revenue_history = []
    line_history: dict[str, list[dict[str, Any]]] = {lbl: [] for _, lbl, _ in ATDP_EXPENSE_TAXONOMY}
    line_history["Capital Cost Allowance (CCA)"] = []
    for yr in sorted_years:
        ym = by_yr_metric[yr]
        rv = ym.get("Revenue - Total operating revenues")
        tot_op = ym.get("Expense - Total operating expenses")
        pillar_history.append(
            {
                "year": yr,
                "series": "legacy" if yr < 2015 else "modern",
                "Crop Inputs": ym.get("Expense - Total crop expenses"),
                "Livestock & Feed": ym.get("Expense - Total livestock expenses"),
                "Machinery & Fuel": ym.get("Expense - Total machinery expenses"),
                "General & Overhead": ym.get("Expense - Total general expenses"),
                "total": tot_op,
                "revenues": rv,
            }
        )
        revenue_history.append({"year": yr, "revenues": rv, "total_opex": tot_op})
        for raw_m, lbl, _ in ATDP_EXPENSE_TAXONOMY:
            val = ym.get(raw_m)
            line_history[lbl].append(
                {
                    "year": yr,
                    "value": val,
                    "pct_of_rev": (val / rv * 100.0) if (val is not None and rv and rv > 0) else None,
                    "pct_of_opex": (val / tot_op * 100.0) if (val is not None and tot_op and tot_op > 0) else None,
                }
            )
        cca_v = ym.get("Expense - Capital cost allowance (CCA) and amortization of tangible assets")
        line_history["Capital Cost Allowance (CCA)"].append(
            {
                "year": yr,
                "value": cca_v,
                "pct_of_rev": (cca_v / rv * 100.0) if (cca_v is not None and rv and rv > 0) else None,
                "pct_of_opex": (cca_v / tot_op * 100.0) if (cca_v is not None and tot_op and tot_op > 0) else None,
            }
        )

    fipi_annual = get_annual_fipi_series(geo)
    fipi_map = {
        lbl: EXPENSE_TO_FIPI_GROUP.get(lbl, "Farm input total")
        for lbl in line_history.keys()
    }
    fipi_map["Capital Cost Allowance (CCA)"] = "Depreciation on machinery and motor vehicles"
    omafa_brm = get_omafa_brm_benchmarks(farm_type) if geo == "ON" else None

    # Attach official OMAFA Jan 2026 Per-Acre Grain Corn Enterprise Budget when Ontario + Corn/Oilseed & Grain
    omafa_corn_budget = None
    if geo == "ON" and sector_id in ("corn", "oilseed_grain"):
        b_rows = query_dicts("SELECT revision, section, item, detail, cost_per_acre FROM omafa_corn_budget ORDER BY sort_order")
        if b_rows:
            omafa_corn_budget = {
                "revision": b_rows[0]["revision"],
                "source": "OMAFA Grain Corn-Conventional Enterprise Budget Tool (Ontario Data Catalogue)",
                "rows": b_rows,
            }

    return {
        "geo": geo,
        "year": eff_year,
        "basis": basis,
        "estimate_type": estimate_type,
        "revenue_class": revenue_class,
        "include_legacy": include_legacy,
        "profile": prof,
        "farm_count": farm_cnt_row["cnt"] if farm_cnt_row else None,
        "summary": {
            "revenues": rev_cur,
            "total_expenses": tot_exp_cur,
            "total_expenses_prior": tot_exp_pri,
            "expense_ratio_pct": (tot_exp_cur / rev_cur * 100.0) if rev_cur > 0 else None,
            "cca": cca_cur,
            "cca_prior": cca_pri,
            "noi": cur.get("Net operating income"),
        },
        "pillars": pillars,
        "items": items,
        "pillar_history": pillar_history,
        "line_history": line_history,
        "revenue_history": revenue_history,
        "fipi_annual": fipi_annual,
        "fipi_map": fipi_map,
        "omafa_corn_budget": omafa_corn_budget,
        "omafa_brm": omafa_brm,
    }
