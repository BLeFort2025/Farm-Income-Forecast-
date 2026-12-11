"""ATDP Farm-Type & Scale Economics (32-10-0136-01), Balance Sheet & Debt (32-10-0056/0051), and Farm Family Income (32-10-0213-01)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from backend.db import query_dicts

router = APIRouter(prefix="/api", tags=["farm-types-balance-families"])


def _val_col(basis: str) -> str:
    return "value_real" if basis == "real" else "value_nominal"


@router.get("/farm-types")
def get_farm_types(
    geo: str = Query("CA"),
    year: int = Query(2025),
    revenue_class: str = Query("All revenue classes"),
    estimate_type: str = Query("Average per farm"),
    selected_farm_type: str = Query("All Farm Types"),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
) -> dict[str, Any]:
    vcol = _val_col(basis)
    key_metrics = [
        "Number of farms",
        "Revenue - Total operating revenues",
        "Expense - Total operating expenses",
        "Net operating income",
        "Net market income",
        "Net program payments",
        "Expense - Capital cost allowance (CCA) and amortization of tangible assets",
        "Net operating income adjusted for capital cost allowance",
    ]
    ph = ",".join("?" for _ in key_metrics)

    # Note: Number of farms is always stored under estimate_type = 'Total estimate'
    rows = query_dicts(
        f"""
        SELECT farm_type, farm_type_order, metric,
               MAX(CASE WHEN estimate_type = ? THEN {vcol} END) AS val,
               MAX(CASE WHEN estimate_type = 'Farms reporting' AND metric = 'Number of farms' THEN value_nominal END) AS farm_count,
               MAX(CASE WHEN estimate_type = ? THEN status END) AS status
        FROM farm_type_financials
        WHERE geo_code = ? AND year = ? AND revenue_class = ? AND metric IN ({ph})
        GROUP BY farm_type, farm_type_order, metric
        ORDER BY farm_type_order
        """,
        [estimate_type, estimate_type, geo, year, revenue_class, *key_metrics],
    )

    by_ft: dict[str, dict[str, Any]] = {}
    for r in rows:
        ft = r["farm_type"]
        rec = by_ft.setdefault(
            ft,
            {
                "farm_type": ft,
                "order": r["farm_type_order"],
                "farm_count": None,
                "revenues": None,
                "expenses": None,
                "noi": None,
                "net_market_income": None,
                "net_program_payments": None,
                "cca": None,
                "noi_adj_cca": None,
                "status": None,
            },
        )
        m = r["metric"]
        if m == "Number of farms":
            rec["farm_count"] = r["farm_count"]
        elif m == "Revenue - Total operating revenues":
            rec["revenues"] = r["val"]
        elif m == "Expense - Total operating expenses":
            rec["expenses"] = r["val"]
        elif m == "Net operating income":
            rec["noi"] = r["val"]
            if r["val"] is None:
                rec["status"] = r["status"]
        elif m == "Net market income":
            rec["net_market_income"] = r["val"]
        elif m == "Net program payments":
            rec["net_program_payments"] = r["val"]
        elif m.startswith("Expense - Capital cost allowance"):
            rec["cca"] = r["val"]
        elif m == "Net operating income adjusted for capital cost allowance":
            rec["noi_adj_cca"] = r["val"]

    comparison = []
    for rec in sorted(by_ft.values(), key=lambda x: x["order"]):
        rev = rec["revenues"]
        exp = rec["expenses"]
        noi = rec["noi"]
        rec["margin_pct"] = (noi / rev * 100.0) if (rev and rev > 0 and noi is not None) else None
        rec["expense_ratio_pct"] = (exp / rev * 100.0) if (rev and rev > 0 and exp is not None) else None
        rec["program_share_of_noi"] = (
            (rec["net_program_payments"] / noi * 100.0)
            if (noi and abs(noi) > 1 and rec["net_program_payments"] is not None)
            else None
        )
        comparison.append(rec)

    # Full 61-line sector income statement for selected_farm_type
    statement_rows = query_dicts(
        f"""
        SELECT c.metric, c.{vcol} AS current, p.{vcol} AS prior, c.status
        FROM farm_type_financials c
        LEFT JOIN farm_type_financials p
          ON c.geo_code = p.geo_code
         AND c.farm_type = p.farm_type
         AND c.revenue_class = p.revenue_class
         AND c.estimate_type = p.estimate_type
         AND c.metric = p.metric
         AND p.year = ?
        WHERE c.geo_code = ? AND c.year = ?
          AND c.farm_type = ? AND c.revenue_class = ? AND c.estimate_type = ?
          AND c.metric <> 'Number of farms'
        """,
        [year - 1, geo, year, selected_farm_type, revenue_class, estimate_type],
    )

    # 10-year trend for selected_farm_type
    trend = query_dicts(
        f"""
        SELECT year,
               MAX(CASE WHEN metric = 'Revenue - Total operating revenues' THEN {vcol} END) AS revenues,
               MAX(CASE WHEN metric = 'Expense - Total operating expenses' THEN {vcol} END) AS expenses,
               MAX(CASE WHEN metric = 'Net operating income' THEN {vcol} END) AS noi,
               MAX(CASE WHEN metric = 'Net market income' THEN {vcol} END) AS net_market_income,
               MAX(CASE WHEN metric = 'Net operating income adjusted for capital cost allowance' THEN {vcol} END) AS noi_adj_cca
        FROM farm_type_financials
        WHERE geo_code = ? AND farm_type = ? AND revenue_class = ? AND estimate_type = ?
        GROUP BY year
        ORDER BY year
        """,
        [geo, selected_farm_type, revenue_class, estimate_type],
    )

    # Revenue-class scale curve for selected_farm_type
    scale_curve = query_dicts(
        f"""
        SELECT revenue_class, revenue_class_order,
               MAX(CASE WHEN metric = 'Number of farms' AND estimate_type = 'Farms reporting' THEN value_nominal END) AS farm_count,
               MAX(CASE WHEN metric = 'Revenue - Total operating revenues' AND estimate_type = 'Total estimate' THEN {vcol} END) AS total_rev,
               MAX(CASE WHEN metric = 'Net operating income' AND estimate_type = 'Total estimate' THEN {vcol} END) AS total_noi,
               MAX(CASE WHEN metric = 'Revenue - Total operating revenues' AND estimate_type = 'Average per farm' THEN {vcol} END) AS avg_rev,
               MAX(CASE WHEN metric = 'Expense - Total operating expenses' AND estimate_type = 'Average per farm' THEN {vcol} END) AS avg_exp,
               MAX(CASE WHEN metric = 'Net operating income' AND estimate_type = 'Average per farm' THEN {vcol} END) AS avg_noi
        FROM farm_type_financials
        WHERE geo_code = ? AND year = ? AND farm_type = ?
          AND revenue_class <> 'All revenue classes'
        GROUP BY revenue_class, revenue_class_order
        ORDER BY revenue_class_order
        """,
        [geo, year, selected_farm_type],
    )
    for row in scale_curve:
        row["margin_pct"] = (
            row["avg_noi"] / row["avg_rev"] * 100.0
            if (row["avg_rev"] and row["avg_rev"] > 0 and row["avg_noi"] is not None)
            else None
        )

    return {
        "geo": geo,
        "year": year,
        "revenue_class": revenue_class,
        "estimate_type": estimate_type,
        "selected_farm_type": selected_farm_type,
        "basis": basis,
        "comparison": comparison,
        "statement": statement_rows,
        "trend": trend,
        "scale_curve": scale_curve,
    }


@router.get("/balance-sheet")
def get_balance_sheet(
    geo: str = Query("CA"),
    year: int = Query(2025),
    farm_type: str = Query("All Farm Types"),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
) -> dict[str, Any]:
    vcol = _val_col(basis)
    # Sector-specific balance sheet via StatCan 32-10-0102-01 (Farm Financial Survey, 2009-2023)
    if farm_type and farm_type != "All Farm Types":
        ffs_geo = "ATL" if geo in ("NL", "PE", "NS", "NB") else geo
        avail = query_dicts("SELECT MIN(year) AS min_y, MAX(year) AS max_y FROM farm_type_balance_sheet")[0]
        eff_year = min(max(year, int(avail["min_y"])), int(avail["max_y"]))
        # FFS is biennial (2009, 2011, ..., 2023): pick nearest available survey year <= eff_year
        yr_rows = query_dicts(
            "SELECT DISTINCT year FROM farm_type_balance_sheet WHERE geo_code = ? AND farm_type = ? ORDER BY year",
            [ffs_geo, farm_type],
        )
        survey_years = [int(r["year"]) for r in yr_rows]
        if survey_years:
            sel_yr = max((y for y in survey_years if y <= eff_year), default=survey_years[-1])
            prior_yr = max((y for y in survey_years if y < sel_yr), default=sel_yr)
        else:
            sel_yr, prior_yr = 2023, 2021

        rows_cur = query_dicts(
            f"""
            SELECT c.item, c.uom, c.{vcol} AS current, p.{vcol} AS prior
            FROM farm_type_balance_sheet c
            LEFT JOIN farm_type_balance_sheet p
              ON c.geo_code = p.geo_code AND c.farm_type = p.farm_type AND c.item = p.item AND p.year = ?
            WHERE c.geo_code = ? AND c.farm_type = ? AND c.year = ?
            """,
            [prior_yr, ffs_geo, farm_type, sel_yr],
        )
        m = {r["item"]: r for r in rows_cur}
        assets = (m.get("Total assets") or {}).get("current")
        liab = (m.get("Total liabilities") or {}).get("current")
        nw = (m.get("Net worth") or {}).get("current")
        ncfi = (m.get("Net cash farm income") or {}).get("current")
        intr = (m.get("Interest expenses") or {}).get("current")
        cur_a = (m.get("Current assets") or {}).get("current")
        cur_l = (m.get("Current liabilities") or {}).get("current")
        rev = (m.get("Total revenue") or {}).get("current")

        hist = query_dicts(
            f"""
            SELECT year,
                   MAX(CASE WHEN item = 'Total assets' THEN {vcol} END) AS assets,
                   MAX(CASE WHEN item = 'Long-term assets' THEN {vcol} END) AS real_estate,
                   MAX(CASE WHEN item = 'Total liabilities' THEN {vcol} END) AS liabilities,
                   MAX(CASE WHEN item = 'Net worth' THEN {vcol} END) AS equity,
                   MAX(CASE WHEN item = 'Net cash farm income' THEN {vcol} END) AS nci,
                   MAX(CASE WHEN item = 'Interest expenses' THEN {vcol} END) AS interest
            FROM farm_type_balance_sheet
            WHERE geo_code = ? AND farm_type = ?
            GROUP BY year
            ORDER BY year
            """,
            [ffs_geo, farm_type],
        )
        for h in hist:
            h["debt_to_nci"] = (h["liabilities"] / h["nci"]) if (h["liabilities"] and h["nci"] and h["nci"] > 0) else None
            h["interest_coverage"] = ((h["nci"] + h["interest"]) / h["interest"]) if (h["nci"] is not None and h["interest"] and h["interest"] > 0) else None

        return {
            "mode": "sector_ffs",
            "geo": geo,
            "ffs_geo_used": ffs_geo,
            "farm_type": farm_type,
            "year": sel_yr,
            "prior_year": prior_yr,
            "basis": basis,
            "source_note": f"Statistics Canada Table 32-10-0102-01 (Farm Financial Survey, average per farm with >= $25K revenue; latest survey year {sel_yr})"
            + (" · Atlantic provinces aggregate shown for NL/PE/NS/NB." if ffs_geo != geo else ""),
            "headline": {
                "farm_count": (m.get("Number of farms") or {}).get("current"),
                "total_assets": assets,
                "total_assets_prior": (m.get("Total assets") or {}).get("prior"),
                "total_liabilities": liab,
                "total_liabilities_prior": (m.get("Total liabilities") or {}).get("prior"),
                "equity": nw,
                "equity_prior": (m.get("Net worth") or {}).get("prior"),
                "debt_to_nci": (liab / ncfi) if (liab is not None and ncfi and ncfi > 0) else None,
                "interest_coverage": ((ncfi + intr) / intr) if (ncfi is not None and intr and intr > 0) else None,
                "debt_to_asset": (liab / assets * 100.0) if (liab is not None and assets and assets > 0) else None,
            },
            "assets_breakdown": [
                {"item": "Long-term assets", "label": "Long-Term Assets (Land, Buildings, Machinery, Quota)", "current": (m.get("Long-term assets") or {}).get("current"), "prior": (m.get("Long-term assets") or {}).get("prior")},
                {"item": "Current assets", "label": "Current Assets (Cash, Receivables, Inventories)", "current": cur_a, "prior": (m.get("Current assets") or {}).get("prior")},
            ],
            "ratios": [
                {"item": "current", "label": "Current Ratio", "unit": "x", "current": (cur_a / cur_l) if (cur_a and cur_l and cur_l > 0) else None},
                {"item": "debt_asset", "label": "Debt-to-Asset Ratio", "unit": "%", "current": (liab / assets * 100.0) if (liab is not None and assets and assets > 0) else None},
                {"item": "debt_equity", "label": "Debt-to-Equity (Leverage)", "unit": "%", "current": (liab / nw * 100.0) if (liab is not None and nw and nw > 0) else None},
                {"item": "roa", "label": "Cash Return on Assets", "unit": "%", "current": (ncfi / assets * 100.0) if (ncfi is not None and assets and assets > 0) else None},
                {"item": "roe", "label": "Cash Return on Equity", "unit": "%", "current": (ncfi / nw * 100.0) if (ncfi is not None and nw and nw > 0) else None},
                {"item": "interest_pct_rev", "label": "Interest Share of Revenue", "unit": "%", "current": (intr / rev * 100.0) if (intr is not None and rev and rev > 0) else None},
            ],
            "lenders": [],
            "history": hist,
        }

    bs_curr = query_dicts(
        f"""
        SELECT c.item, c.uom, c.{vcol} AS current, p.{vcol} AS prior, c.status
        FROM balance_sheet c
        LEFT JOIN balance_sheet p
          ON c.geo_code = p.geo_code AND c.item = p.item AND p.year = ?
        WHERE c.geo_code = ? AND c.year = ?
        """,
        [year - 1, geo, year],
    )
    bs_map = {r["item"]: r for r in bs_curr}

    # Fetch NCI & Interest to compute Debt-to-NCI multiple
    nfi = {
        r["component"]: r["val"]
        for r in query_dicts(
            f"SELECT component, {vcol} AS val FROM net_farm_income WHERE geo_code = ? AND year = ?",
            [geo, year],
        )
    }
    nci = nfi.get("Net cash income")
    tot_liab = (bs_map.get("Total liabilities") or {}).get("current")
    debt_to_nci = (tot_liab / nci) if (tot_liab is not None and nci and nci > 0) else None

    # Asset composition breakdown
    asset_items = [
        ("Farm real estate", "Farm Real Estate (Land & Buildings)"),
        ("Machinery", "Machinery & Equipment"),
        ("Quota", "Production Quota"),
        ("Current assets", "Current Assets (Cash, Receivables, Inventories)"),
        ("Breeding livestock", "Breeding Livestock"),
        ("Other long-term assets", "Other Long-Term Assets"),
        ("Household contents", "Household Contents"),
    ]
    assets_breakdown = [
        {
            "item": raw,
            "label": lbl,
            "current": (bs_map.get(raw) or {}).get("current"),
            "prior": (bs_map.get(raw) or {}).get("prior"),
        }
        for raw, lbl in asset_items
        if (bs_map.get(raw) or {}).get("current") is not None
    ]

    # Official StatCan financial ratios (StatCan stores % ratios as decimal fractions e.g. 0.157 -> 15.7%)
    ratio_items = [
        ("Liquidity ratio: current", "Current Ratio", "x", 1.0),
        ("Solvency ratio: debt", "Debt-to-Asset Ratio", "%", 100.0),
        ("Solvency ratio: leverage", "Debt-to-Equity (Leverage)", "%", 100.0),
        ("Profitability ratio: return on assets", "Return on Assets (ROA)", "%", 100.0),
        ("Profitability ratio: return on equity", "Return on Equity (ROE)", "%", 100.0),
        ("Efficiency ratio: interest coverage", "Interest Coverage Ratio", "x", 1.0),
    ]
    ratios = [
        {
            "item": raw,
            "label": lbl,
            "unit": unit,
            "current": ((bs_map.get(raw) or {}).get("current") * mult)
            if (bs_map.get(raw) or {}).get("current") is not None
            else None,
            "prior": ((bs_map.get(raw) or {}).get("prior") * mult)
            if (bs_map.get(raw) or {}).get("prior") is not None
            else None,
        }
        for raw, lbl, unit, mult in ratio_items
    ]

    # Historical balance sheet trend (1995-2025)
    history = query_dicts(
        f"""
        SELECT b.year,
               MAX(CASE WHEN b.item = 'Total assets' THEN b.{vcol} END) AS assets,
               MAX(CASE WHEN b.item = 'Total liabilities' THEN b.{vcol} END) AS liabilities,
               MAX(CASE WHEN b.item = 'Equity' THEN b.{vcol} END) AS equity,
               MAX(CASE WHEN b.item = 'Farm real estate' THEN b.{vcol} END) AS real_estate,
               MAX(CASE WHEN b.item = 'Solvency ratio: debt' THEN b.value_nominal * 100.0 END) AS debt_to_asset,
               MAX(CASE WHEN b.item = 'Efficiency ratio: interest coverage' THEN b.value_nominal END) AS interest_coverage,
               MAX(n.{vcol}) AS nci
        FROM balance_sheet b
        LEFT JOIN net_farm_income n
          ON b.geo_code = n.geo_code AND b.year = n.year AND n.component = 'Net cash income'
        WHERE b.geo_code = ? AND b.year >= 1995
        GROUP BY b.year
        ORDER BY b.year
        """,
        [geo],
    )
    for h in history:
        h["debt_to_nci"] = (h["liabilities"] / h["nci"]) if (h["liabilities"] and h["nci"] and h["nci"] > 0) else None

    # Farm debt outstanding by lender (32-10-0051-01)
    lenders = query_dicts(
        f"""
        SELECT c.lender, c.{vcol} AS current, p.{vcol} AS prior, c.status
        FROM farm_debt c
        LEFT JOIN farm_debt p
          ON c.geo_code = p.geo_code AND c.lender = p.lender AND p.year = ?
        WHERE c.geo_code = ? AND c.year = ?
          AND c.lender <> 'Farm debt outstanding, total'
        ORDER BY COALESCE(c.{vcol}, 0) DESC
        """,
        [year - 1, geo, year],
    )
    lender_total = sum(float(l["current"] or 0.0) for l in lenders)
    for l in lenders:
        l["share_pct"] = (l["current"] / lender_total * 100.0) if (l["current"] is not None and lender_total > 0) else None

    return {
        "geo": geo,
        "year": year,
        "basis": basis,
        "headline": {
            "total_assets": (bs_map.get("Total assets") or {}).get("current"),
            "total_assets_prior": (bs_map.get("Total assets") or {}).get("prior"),
            "total_liabilities": tot_liab,
            "total_liabilities_prior": (bs_map.get("Total liabilities") or {}).get("prior"),
            "equity": (bs_map.get("Equity") or {}).get("current"),
            "equity_prior": (bs_map.get("Equity") or {}).get("prior"),
            "debt_to_nci": debt_to_nci,
            "interest_coverage": (bs_map.get("Efficiency ratio: interest coverage") or {}).get("current"),
            "debt_to_asset": ((bs_map.get("Solvency ratio: debt") or {}).get("current") * 100.0)
            if (bs_map.get("Solvency ratio: debt") or {}).get("current") is not None
            else None,
        },
        "assets_breakdown": assets_breakdown,
        "ratios": ratios,
        "lenders": lenders,
        "history": history,
    }


@router.get("/farm-families")
def get_farm_families(
    geo: str = Query("CA"),
    year: int = Query(2023),
    sector: str = Query("Total, all sectors"),
    farm_type: str = Query("All Farm Types"),
    revenue_class: str = Query("All revenue classes"),
    estimate_type: str = Query("Average per farm family"),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
) -> dict[str, Any]:
    vcol = _val_col(basis)
    # Clamp year to max available year in farm_family_income (2023 currently)
    avail = query_dicts("SELECT MIN(year) AS min_y, MAX(year) AS max_y FROM farm_family_income")[0]
    eff_year = min(max(year, int(avail["min_y"])), int(avail["max_y"]))

    # Comparison across all 14 farm types
    rows = query_dicts(
        f"""
        SELECT farm_type, farm_type_order,
               MAX(CASE WHEN metric = 'Number of farm families' AND estimate_type = 'Farm families reporting' THEN value_nominal END) AS family_count,
               MAX(CASE WHEN metric = 'Total income' AND estimate_type = ? THEN {vcol} END) AS total_income,
               MAX(CASE WHEN metric = 'Off-farm income' AND estimate_type = ? THEN {vcol} END) AS off_farm_income,
               MAX(CASE WHEN metric = 'Net operating income' AND estimate_type = ? THEN {vcol} END) AS farm_noi,
               MAX(CASE WHEN metric = 'Net market income' AND estimate_type = ? THEN {vcol} END) AS farm_market_income,
               MAX(CASE WHEN metric = 'Net program payments' AND estimate_type = ? THEN {vcol} END) AS farm_program_payments,
               MAX(CASE WHEN metric = 'Total income adjusted for capital cost allowance or amortization of tangible assets' AND estimate_type = ? THEN {vcol} END) AS total_income_cca,
               MAX(CASE WHEN metric = 'Net operating income adjusted for capital cost allowance or amortization of tangible assets' AND estimate_type = ? THEN {vcol} END) AS farm_noi_cca
        FROM farm_family_income
        WHERE geo_code = ? AND year = ? AND sector = ? AND revenue_class = ?
        GROUP BY farm_type, farm_type_order
        ORDER BY farm_type_order
        """,
        [estimate_type] * 7 + [geo, eff_year, sector, revenue_class],
    )
    for r in rows:
        tot = r["total_income"]
        off = r["off_farm_income"]
        r["off_farm_share_pct"] = (off / tot * 100.0) if (tot and tot > 0 and off is not None) else None
        r["farm_share_pct"] = (r["farm_noi"] / tot * 100.0) if (tot and tot > 0 and r["farm_noi"] is not None) else None

    # Detailed off-farm source breakdown for All Farm Types
    source_metrics = [
        ("Wages and salaries", "Off-Farm Wages & Salaries", "Off-Farm"),
        ("Net non-farm self-employment income", "Non-Farm Self-Employment", "Off-Farm"),
        ("Investment income", "Investment Income", "Off-Farm"),
        ("Pension income", "Pension Income", "Off-Farm"),
        ("Government social transfers", "Government Social Transfers", "Off-Farm"),
        ("Other income", "Other Off-Farm Income", "Off-Farm"),
        ("Net market income", "Farm Net Market Income", "Farm"),
        ("Net program payments", "Farm Net Program Payments", "Farm"),
    ]
    ph = ",".join("?" for _ in source_metrics)
    src_rows = query_dicts(
        f"""
        SELECT metric, {vcol} AS val
        FROM farm_family_income
        WHERE geo_code = ? AND year = ? AND sector = ?
          AND farm_type = ? AND revenue_class = ?
          AND estimate_type = ? AND metric IN ({ph})
        """,
        [geo, eff_year, sector, farm_type, revenue_class, estimate_type, *[m[0] for m in source_metrics]],
    )
    src_map = {r["metric"]: r["val"] for r in src_rows}
    income_sources = [
        {"metric": raw, "label": lbl, "group": grp, "value": src_map.get(raw)}
        for raw, lbl, grp in source_metrics
    ]

    # Multi-year trend (2015-2023)
    trend = query_dicts(
        f"""
        SELECT year,
               MAX(CASE WHEN metric = 'Total income' THEN {vcol} END) AS total_income,
               MAX(CASE WHEN metric = 'Off-farm income' THEN {vcol} END) AS off_farm_income,
               MAX(CASE WHEN metric = 'Net operating income' THEN {vcol} END) AS farm_noi,
               MAX(CASE WHEN metric = 'Total income adjusted for capital cost allowance or amortization of tangible assets' THEN {vcol} END) AS total_income_cca
        FROM farm_family_income
        WHERE geo_code = ? AND sector = ? AND farm_type = ?
          AND revenue_class = ? AND estimate_type = ?
        GROUP BY year
        ORDER BY year
        """,
        [geo, sector, farm_type, revenue_class, estimate_type],
    )
    for t in trend:
        t["off_farm_share_pct"] = (
            t["off_farm_income"] / t["total_income"] * 100.0
            if (t["total_income"] and t["total_income"] > 0 and t["off_farm_income"] is not None)
            else None
        )

    # Revenue-class breakdown showing off-farm dependence across farm sizes
    by_size = query_dicts(
        f"""
        SELECT revenue_class, revenue_class_order,
               MAX(CASE WHEN metric = 'Number of farm families' AND estimate_type = 'Farm families reporting' THEN value_nominal END) AS family_count,
               MAX(CASE WHEN metric = 'Total income' AND estimate_type = ? THEN {vcol} END) AS total_income,
               MAX(CASE WHEN metric = 'Off-farm income' AND estimate_type = ? THEN {vcol} END) AS off_farm_income,
               MAX(CASE WHEN metric = 'Net operating income' AND estimate_type = ? THEN {vcol} END) AS farm_noi
        FROM farm_family_income
        WHERE geo_code = ? AND year = ? AND sector = ? AND farm_type = ?
          AND revenue_class <> 'All revenue classes'
        GROUP BY revenue_class, revenue_class_order
        ORDER BY revenue_class_order
        """,
        [estimate_type, estimate_type, estimate_type, geo, eff_year, sector, farm_type],
    )
    for b in by_size:
        b["off_farm_share_pct"] = (
            b["off_farm_income"] / b["total_income"] * 100.0
            if (b["total_income"] and b["total_income"] > 0 and b["off_farm_income"] is not None)
            else None
        )

    return {
        "geo": geo,
        "year": eff_year,
        "requested_year": year,
        "available_years": [int(avail["min_y"]), int(avail["max_y"])],
        "sector": sector,
        "farm_type": farm_type,
        "revenue_class": revenue_class,
        "estimate_type": estimate_type,
        "basis": basis,
        "by_farm_type": rows,
        "income_sources": income_sources,
        "trend": trend,
        "by_revenue_class": by_size,
    }
