"""Commodity cash receipts (86 lines), direct payments (109 lines), and operating expenses (70 lines)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from backend.db import query_dicts, query_one
from backend.expense_helpers import (
    EXPENSE_TO_FIPI_GROUP,
    get_annual_fipi_series,
    get_omafa_brm_benchmarks,
)

router = APIRouter(prefix="/api", tags=["revenues-expenses"])


def _val_col(basis: str) -> str:
    return "value_real" if basis == "real" else "value_nominal"


@router.get("/commodities")
def get_commodities(
    geo: str = Query("CA"),
    year: int = Query(2025),
    compare_year: int | None = Query(None),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
    category: str = Query("all", pattern="^(all|Crops|Livestock|Direct Payments)$"),
) -> dict[str, Any]:
    vcol = _val_col(basis)
    cmp_yr = compare_year if compare_year is not None else (year - 1)

    cat_filter = "" if category == "all" else "AND category = ?"
    params_curr: list[Any] = [geo, year] + ([] if category == "all" else [category])
    params_prev: list[Any] = [geo, cmp_yr] + ([] if category == "all" else [category])

    curr_rows = query_dicts(
        f"""
        SELECT raw_commodity, commodity, category, subgroup, parent_name, depth, is_leaf, sort_order,
               {vcol} AS val, status
        FROM cash_receipts_annual
        WHERE geo_code = ? AND year = ? {cat_filter}
        ORDER BY sort_order
        """,
        params_curr,
    )
    prev_rows = query_dicts(
        f"""
        SELECT raw_commodity, {vcol} AS val
        FROM cash_receipts_annual
        WHERE geo_code = ? AND year = ? {cat_filter}
        """,
        params_prev,
    )
    prev_map = {r["raw_commodity"]: r["val"] for r in prev_rows}

    tot_row = query_one(
        f"""
        SELECT
            MAX(CASE WHEN raw_commodity = 'Total farm cash receipts' THEN {vcol} END) AS total_fcr,
            MAX(CASE WHEN raw_commodity = 'Total crop receipts' THEN {vcol} END) AS total_crops,
            MAX(CASE WHEN raw_commodity = 'Total livestock and livestock product receipts' THEN {vcol} END) AS total_livestock,
            MAX(CASE WHEN raw_commodity = 'Total direct payments' THEN {vcol} END) AS total_direct
        FROM cash_receipts_annual
        WHERE geo_code = ? AND year = ?
        """,
        [geo, year],
    ) or {}
    total_fcr = float(tot_row.get("total_fcr") or 0.0)

    items = []
    for r in curr_rows:
        if r["category"] == "Total":
            continue
        cur_v = r["val"]
        pri_v = prev_map.get(r["raw_commodity"])
        diff = (cur_v - pri_v) if (cur_v is not None and pri_v is not None) else None
        pct = (diff / abs(pri_v) * 100.0) if (diff is not None and pri_v is not None and abs(pri_v) > 1) else None
        share = (cur_v / total_fcr * 100.0) if (cur_v is not None and total_fcr > 0) else None
        items.append(
            {
                "raw_commodity": r["raw_commodity"],
                "commodity": r["commodity"],
                "category": r["category"],
                "subgroup": r["subgroup"],
                "parent_name": r["parent_name"],
                "depth": r["depth"],
                "is_leaf": bool(r["is_leaf"]),
                "current": cur_v,
                "prior": pri_v,
                "diff": diff,
                "pct_change": pct,
                "share_of_fcr": share,
                "status": r["status"],
            }
        )

    # Subgroup rollups (leaf items only, avoiding double-counting subtotals!)
    sub_totals: dict[str, dict[str, Any]] = {}
    for it in items:
        if not it["is_leaf"] or it["current"] is None:
            continue
        sg = it["subgroup"]
        b = sub_totals.setdefault(sg, {"subgroup": sg, "category": it["category"], "current": 0.0, "prior": 0.0})
        b["current"] += float(it["current"] or 0.0)
        b["prior"] += float(it["prior"] or 0.0)
    subgroups = sorted(
        [
            {
                **v,
                "diff": v["current"] - v["prior"],
                "pct_change": ((v["current"] - v["prior"]) / abs(v["prior"]) * 100.0) if abs(v["prior"]) > 1 else None,
                "share_of_fcr": (v["current"] / total_fcr * 100.0) if total_fcr > 0 else None,
            }
            for v in sub_totals.values()
        ],
        key=lambda x: x["current"],
        reverse=True,
    )

    # Ranked leaf commodities for crisp charts (top 12 + clean Other bucket reconciling 100%)
    leaf_items = [it for it in items if it["is_leaf"] and it["current"] is not None]
    ranked_leaves = sorted(leaf_items, key=lambda x: x["current"], reverse=True)

    # Granular 109-line Direct Government Payments (32-10-0106-01)
    dp_rows = query_dicts(
        f"""
        SELECT c.program_name, c.parent_name, c.depth, c.is_leaf,
               c.{vcol} AS current, p.{vcol} AS prior, c.status
        FROM direct_payments c
        LEFT JOIN direct_payments p
          ON c.geo_code = p.geo_code AND c.program_name = p.program_name AND p.year = ?
        WHERE c.geo_code = ? AND c.year = ?
          AND (COALESCE(ABS(c.{vcol}), 0) > 0 OR COALESCE(ABS(p.{vcol}), 0) > 0)
        ORDER BY COALESCE(c.{vcol}, 0) DESC
        """,
        [cmp_yr, geo, year],
    )

    # Provincial specialization comparison (Crops / Livestock / Direct mix for all 10 provinces)
    prov_mix = query_dicts(
        f"""
        SELECT
            c.geo_code, g.short_name AS geo_name, g.sort_order,
            MAX(CASE WHEN c.raw_commodity = 'Total farm cash receipts' THEN c.{vcol} END) AS total_fcr,
            MAX(CASE WHEN c.raw_commodity = 'Total crop receipts' THEN c.{vcol} END) AS crops,
            MAX(CASE WHEN c.raw_commodity = 'Total livestock and livestock product receipts' THEN c.{vcol} END) AS livestock,
            MAX(CASE WHEN c.raw_commodity = 'Total direct payments' THEN c.{vcol} END) AS direct_payments
        FROM cash_receipts_annual c
        JOIN dim_geo g ON c.geo_code = g.geo_code
        WHERE c.year = ? AND c.geo_code <> 'CA'
        GROUP BY c.geo_code, g.short_name, g.sort_order
        ORDER BY total_fcr DESC
        """,
        [year],
    )

    return {
        "geo": geo,
        "year": year,
        "compare_year": cmp_yr,
        "basis": basis,
        "totals": tot_row,
        "subgroups": subgroups,
        "ranked_leaves": ranked_leaves,
        "all_items": items,
        "direct_payments_detail": dp_rows,
        "provincial_mix": prov_mix,
    }


@router.get("/commodities/detail")
def get_commodity_detail(
    raw_commodity: str = Query(...),
    geo: str = Query("CA"),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
) -> dict[str, Any]:
    """Deep commodity drawer: 20-year history, provincial shares, 2026 quarterly YTD, and FPPI."""
    vcol = _val_col(basis)
    history = query_dicts(
        f"""
        SELECT year, {vcol} AS val, status
        FROM cash_receipts_annual
        WHERE geo_code = ? AND raw_commodity = ? AND year >= 2000
        ORDER BY year
        """,
        [geo, raw_commodity],
    )
    latest_yr = max((int(h["year"]) for h in history if h["val"] is not None), default=2025)

    prov_shares = query_dicts(
        f"""
        SELECT c.geo_code, g.short_name AS geo_name, c.{vcol} AS val, c.status
        FROM cash_receipts_annual c
        JOIN dim_geo g ON c.geo_code = g.geo_code
        WHERE c.raw_commodity = ? AND c.year = ? AND c.geo_code <> 'CA'
        ORDER BY COALESCE(c.{vcol}, -1) DESC
        """,
        [raw_commodity, latest_yr],
    )

    # Quarterly receipts (last 6 years including 2026 Q1-Q3!)
    quarterly = query_dicts(
        """
        SELECT ref_date, year, quarter, value_nominal AS val, status
        FROM cash_receipts_quarterly
        WHERE geo_code = ? AND raw_commodity = ? AND year >= 2021
        ORDER BY ref_date
        """,
        [geo, raw_commodity],
    )

    # Match relevant FPPI output price index group (clean stripped StatCan labels)
    low = raw_commodity.lower()
    if any(k in low for k in ("wheat", "oat", "barley", "corn", "rye")):
        fppi_grp = "Grains"
    elif any(k in low for k in ("canola", "soybean", "flax", "mustard", "sunflower")):
        fppi_grp = "Oilseeds"
    elif any(k in low for k in ("lentil", "pea", "bean", "chickpea", "canary")):
        fppi_grp = "Specialty crops"
    elif "potato" in low:
        fppi_grp = "Fresh potatoes"
    elif "fruit" in low or any(k in low for k in ("apple", "blueberr", "strawberr", "grape", "cranberr")):
        fppi_grp = "Fresh fruit"
    elif "vegetable" in low:
        fppi_grp = "Fresh vegetables (except potatoes and pulse crops)"
    elif any(k in low for k in ("cattle", "calv")):
        fppi_grp = "Cattle and calves"
    elif "hog" in low:
        fppi_grp = "Hogs"
    elif "milk" in low or "dairy" in low:
        fppi_grp = "Unprocessed milk"
    elif "chicken" in low or "turkey" in low:
        fppi_grp = "Chickens, turkeys, chicks, poults"
    elif "egg" in low:
        fppi_grp = "Eggs in shell"
    else:
        fppi_grp = "Total index"

    fppi = query_dicts(
        """
        SELECT ref_date, index_value
        FROM fppi_monthly
        WHERE geo_code = ? AND commodity_group = ? AND year >= 2020
        ORDER BY ref_date
        """,
        [geo, fppi_grp],
    )
    if not fppi and geo != "CA":
        fppi = query_dicts(
            """
            SELECT ref_date, index_value
            FROM fppi_monthly
            WHERE geo_code = 'CA' AND commodity_group = ? AND year >= 2020
            ORDER BY ref_date
            """,
            [fppi_grp],
        )

    return {
        "raw_commodity": raw_commodity,
        "geo": geo,
        "latest_year": latest_yr,
        "history": history,
        "provincial_shares": prov_shares,
        "quarterly": quarterly,
        "fppi_group": fppi_grp,
        "fppi": fppi,
    }


@router.get("/expenses")
def get_expenses(
    geo: str = Query("CA"),
    year: int = Query(2025),
    compare_year: int | None = Query(None),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
) -> dict[str, Any]:
    vcol = _val_col(basis)
    cmp_yr = compare_year if compare_year is not None else (year - 1)

    fcr_row = query_one(
        f"""
        SELECT
            MAX(CASE WHEN year = ? THEN {vcol} END) AS fcr_curr,
            MAX(CASE WHEN year = ? THEN {vcol} END) AS fcr_prev
        FROM net_farm_income
        WHERE geo_code = ? AND component = 'Cash receipts, total'
        """,
        [year, cmp_yr, geo],
    ) or {}
    fcr_curr = float(fcr_row.get("fcr_curr") or 0.0)

    # Canonical after-rebates operating expenses (25 lines reconciling 100% to Total Operating Expenses)
    canon_rows = query_dicts(
        f"""
        SELECT c.raw_item, c.item, c.pillar, c.{vcol} AS current, p.{vcol} AS prior, c.status
        FROM operating_expenses c
        LEFT JOIN operating_expenses p
          ON c.geo_code = p.geo_code AND c.raw_item = p.raw_item AND p.year = ?
        WHERE c.geo_code = ? AND c.year = ? AND c.is_canonical_after_rebates = TRUE
        ORDER BY COALESCE(c.{vcol}, 0) DESC
        """,
        [cmp_yr, geo, year],
    )

    # Summary totals (gross, rebates, after rebates, depreciation)
    summary_rows = query_dicts(
        f"""
        SELECT c.raw_item, c.{vcol} AS current, p.{vcol} AS prior
        FROM operating_expenses c
        LEFT JOIN operating_expenses p
          ON c.geo_code = p.geo_code AND c.raw_item = p.raw_item AND p.year = ?
        WHERE c.geo_code = ? AND c.year = ?
          AND c.raw_item IN (
            'Total gross operating expenses',
            'Total rebates',
            'Total operating expenses after rebates',
            'Total depreciation',
            'Depreciation on buildings',
            'Depreciation on machinery',
            'Total expenses after rebates',
            'Family wages',
            'Non-family wages'
          )
        """,
        [cmp_yr, geo, year],
    )
    summary = {r["raw_item"]: {"current": r["current"], "prior": r["prior"]} for r in summary_rows}
    tot_opex = float((summary.get("Total operating expenses after rebates") or {}).get("current") or 0.0)

    # Enrich canonical lines with shares & YoY
    items = []
    pillar_acc: dict[str, dict[str, Any]] = {}
    for r in canon_rows:
        cur = r["current"]
        pri = r["prior"]
        diff = (cur - pri) if (cur is not None and pri is not None) else None
        pct = (diff / abs(pri) * 100.0) if (diff is not None and pri is not None and abs(pri) > 1) else None
        items.append(
            {
                "raw_item": r["raw_item"],
                "item": r["item"],
                "pillar": r["pillar"],
                "current": cur,
                "prior": pri,
                "diff": diff,
                "pct_change": pct,
                "share_of_opex": (cur / tot_opex * 100.0) if (cur is not None and tot_opex > 0) else None,
                "pct_of_fcr": (cur / fcr_curr * 100.0) if (cur is not None and fcr_curr > 0) else None,
                "status": r["status"],
            }
        )
        p = pillar_acc.setdefault(r["pillar"], {"pillar": r["pillar"], "current": 0.0, "prior": 0.0})
        p["current"] += float(cur or 0.0)
        p["prior"] += float(pri or 0.0)

    pillars = sorted(
        [
            {
                **v,
                "diff": v["current"] - v["prior"],
                "pct_change": ((v["current"] - v["prior"]) / abs(v["prior"]) * 100.0) if abs(v["prior"]) > 1 else None,
                "share_of_opex": (v["current"] / tot_opex * 100.0) if tot_opex > 0 else None,
                "pct_of_fcr": (v["current"] / fcr_curr * 100.0) if fcr_curr > 0 else None,
            }
            for v in pillar_acc.values()
        ],
        key=lambda x: x["current"],
        reverse=True,
    )

    # Rebate lines
    rebates = query_dicts(
        f"""
        SELECT c.raw_item, c.item, c.{vcol} AS current, p.{vcol} AS prior
        FROM operating_expenses c
        LEFT JOIN operating_expenses p
          ON c.geo_code = p.geo_code AND c.raw_item = p.raw_item AND p.year = ?
        WHERE c.geo_code = ? AND c.year = ? AND c.basis = 'rebates'
          AND c.raw_item <> 'Total rebates'
          AND (COALESCE(ABS(c.{vcol}), 0) > 0 OR COALESCE(ABS(p.{vcol}), 0) > 0)
        ORDER BY COALESCE(c.{vcol}, 0) DESC
        """,
        [cmp_yr, geo, year],
    )

    # 15-year pillar history for stacked cost trend
    pillar_history = query_dicts(
        f"""
        SELECT year, pillar, SUM(COALESCE({vcol}, 0)) AS val
        FROM operating_expenses
        WHERE geo_code = ? AND is_canonical_after_rebates = TRUE AND year >= 2010
        GROUP BY year, pillar
        ORDER BY year, pillar
        """,
        [geo],
    )

    # FIPI quarterly input cost inflation pulse (through Q2 2026!)
    fipi_geo = geo if geo in ("CA", "ON", "QC", "AB", "SK", "MB", "BC", "NB", "NS", "PE", "NL") else "CA"
    fipi_groups = [
        "Farm input total",
        "Fertilizer",
        "Machinery fuel",
        "Commercial feed",
        "Cash wages in crop production",
        "General business costs",
        "Machinery and motor vehicles",
    ]
    ph = ",".join("?" for _ in fipi_groups)
    fipi = query_dicts(
        f"""
        SELECT ref_date, input_group, index_value
        FROM fipi_quarterly
        WHERE geo_code = ? AND input_group IN ({ph}) AND year >= 2019
        ORDER BY ref_date
        """,
        [fipi_geo, *fipi_groups],
    )
    if not fipi:
        fipi = query_dicts(
            f"""
            SELECT ref_date, input_group, index_value
            FROM fipi_quarterly
            WHERE geo_code = 'CA' AND input_group IN ({ph}) AND year >= 2019
            ORDER BY ref_date
            """,
            fipi_groups,
        )

    # Full 1971-2025 annual history for every canonical expense line + Depreciation + Family/Non-Family Wages
    # so users can view ANY individual expense in $, % of FCR, % of OpEx, or Indexed (Base=100) terms!
    extra_lines = [
        "Total depreciation",
        "Depreciation on buildings",
        "Depreciation on machinery",
        "Family wages",
        "Non-family wages",
    ]
    ph_ex = ",".join("?" for _ in extra_lines)
    all_hist_rows = query_dicts(
        f"""
        WITH rev_tot AS (
            SELECT year,
                   MAX(CASE WHEN component = 'Cash receipts, total' THEN {vcol} END) AS fcr,
                   MAX(CASE WHEN component = 'Operating expenses after rebates' THEN {vcol} END) AS tot_opex
            FROM net_farm_income
            WHERE geo_code = ? AND year >= 1971
            GROUP BY year
        )
        SELECT o.year, o.item, o.pillar, o.{vcol} AS val, r.fcr, r.tot_opex
        FROM operating_expenses o
        JOIN rev_tot r ON o.year = r.year
        WHERE o.geo_code = ? AND o.year >= 1971
          AND (o.is_canonical_after_rebates = TRUE OR o.raw_item IN ({ph_ex}))
        ORDER BY o.year
        """,
        [geo, geo, *extra_lines],
    )
    line_history: dict[str, list[dict[str, Any]]] = {}
    rev_by_yr: dict[int, dict[str, Any]] = {}
    for hr in all_hist_rows:
        yr = int(hr["year"])
        val = hr["val"]
        fcr = hr["fcr"]
        opx = hr["tot_opex"]
        rev_by_yr[yr] = {"year": yr, "revenues": fcr, "total_opex": opx}
        line_history.setdefault(hr["item"], []).append(
            {
                "year": yr,
                "value": val,
                "pct_of_rev": (val / fcr * 100.0) if (val is not None and fcr and fcr > 0) else None,
                "pct_of_opex": (val / opx * 100.0) if (val is not None and opx and opx > 0) else None,
            }
        )
    revenue_history = [rev_by_yr[y] for y in sorted(rev_by_yr.keys())]
    fipi_annual = get_annual_fipi_series(geo)
    fipi_map = {
        lbl: EXPENSE_TO_FIPI_GROUP.get(lbl, "Farm input total")
        for lbl in line_history.keys()
    }
    omafa_brm = get_omafa_brm_benchmarks(None) if geo == "ON" else None

    return {
        "geo": geo,
        "year": year,
        "compare_year": cmp_yr,
        "basis": basis,
        "fcr_current": fcr_curr,
        "summary": summary,
        "pillars": pillars,
        "items": items,
        "rebates": rebates,
        "pillar_history": pillar_history,
        "line_history": line_history,
        "revenue_history": revenue_history,
        "fipi_annual": fipi_annual,
        "fipi_map": fipi_map,
        "fipi": fipi,
        "omafa_brm": omafa_brm,
    }
