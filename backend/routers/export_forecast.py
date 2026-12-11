"""Clean CSV export service and Phase 2 Forecast architecture stub."""

from __future__ import annotations

import csv
import io
import re
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend.db import query_dicts

router = APIRouter(prefix="/api", tags=["export-forecast"])

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _safe_filename_token(raw: str, fallback: str = "all") -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", (raw or "").strip()).strip("_")
    return cleaned[:40] if cleaned else fallback


@router.get("/export/csv")
def export_csv(
    dataset: str = Query(...),
    geo: str = Query("CA"),
    year: int = Query(2025),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
    sector: str | None = Query(None),
    farm_type: str | None = Query(None),
    revenue_class: str | None = Query(None),
    estimate_type: str | None = Query(None),
) -> StreamingResponse:
    vcol = "value_real" if basis == "real" else "value_nominal"
    basis_lbl = "Constant 2025 CAD" if basis == "real" else "Nominal CAD"

    if dataset == "net_farm_income":
        rows = query_dicts(
            f"""
            SELECT year, geo_name AS Geography, component AS Measure,
                   {vcol} AS Amount_CAD, status AS StatCan_Status
            FROM net_farm_income
            WHERE geo_code = ? AND year >= 1971
            ORDER BY year DESC, component
            """,
            [geo],
        )
        source_note = f"Source: Statistics Canada Table 32-10-0052-01 (Net farm income) | Basis: {basis_lbl}"
    elif dataset == "commodities":
        rows = query_dicts(
            f"""
            SELECT year, geo_name AS Geography, category AS Category, subgroup AS SubGroup,
                   commodity AS Commodity, is_leaf AS Is_Leaf_Item,
                   {vcol} AS Amount_CAD, status AS StatCan_Status
            FROM cash_receipts_annual
            WHERE geo_code = ? AND year = ?
            ORDER BY sort_order
            """,
            [geo, year],
        )
        source_note = f"Source: Statistics Canada Table 32-10-0045-01 (Farm cash receipts, annual) | Basis: {basis_lbl}"
    elif dataset == "expenses":
        rows = query_dicts(
            f"""
            SELECT year, geo_name AS Geography, pillar AS Cost_Pillar, item AS Expense_Item,
                   basis AS Accounting_Basis, is_canonical_after_rebates AS In_Canonical_Total,
                   {vcol} AS Amount_CAD, status AS StatCan_Status
            FROM operating_expenses
            WHERE geo_code = ? AND year = ?
            ORDER BY sort_order
            """,
            [geo, year],
        )
        source_note = f"Source: Statistics Canada Table 32-10-0049-01 (Farm operating expenses & depreciation) | Basis: {basis_lbl}"
    elif dataset == "farm_types":
        rows = query_dicts(
            f"""
            SELECT year, geo_name AS Geography, farm_type AS Farm_Type, revenue_class AS Revenue_Class,
                   estimate_type AS Estimate_Type, metric AS Line_Item,
                   {vcol} AS Value, uom AS Unit, status AS StatCan_Status
            FROM farm_type_financials
            WHERE geo_code = ? AND year = ? AND revenue_class = 'All revenue classes'
              AND estimate_type IN ('Average per farm', 'Total estimate', 'Farms reporting')
              AND metric IN ('Number of farms', 'Revenue - Total operating revenues', 'Expense - Total operating expenses',
                             'Net operating income', 'Net market income', 'Net program payments',
                             'Net operating income adjusted for capital cost allowance')
            ORDER BY farm_type_order, estimate_type, metric
            """,
            [geo, year],
        )
        source_note = f"Source: Statistics Canada Table 32-10-0136-01 (ATDP) | Basis: {basis_lbl}"
    elif dataset == "balance_sheet":
        if farm_type and farm_type not in ("All Farm Types", "Total, all farm types"):
            ffs_geo = "ATL" if geo in ("NL", "PE", "NS", "NB") else geo
            rows = query_dicts(
                f"""
                SELECT year, geo_name AS Geography, farm_type AS Farm_Type, item AS Balance_Sheet_Item,
                       uom AS Unit, {vcol} AS Value_CAD, status AS StatCan_Status
                FROM farm_type_balance_sheet
                WHERE geo_code = ? AND farm_type = ?
                ORDER BY year DESC, item
                """,
                [ffs_geo, farm_type],
            )
            source_note = (
                f"Source: Statistics Canada Table 32-10-0102-01 (Farm Financial Survey, {farm_type}) | Basis: {basis_lbl}"
            )
        else:
            rows = query_dicts(
                f"""
                SELECT year, geo_name AS Geography, item AS Balance_Sheet_Item, uom AS Unit,
                       {vcol} AS Value, status AS StatCan_Status
                FROM balance_sheet
                WHERE geo_code = ? AND year >= 1995
                ORDER BY year DESC, item
                """,
                [geo],
            )
            source_note = f"Source: Statistics Canada Table 32-10-0056-01 (Balance sheet of agricultural sector) | Basis: {basis_lbl}"
    elif dataset == "farm_families":
        eff_sector = sector or "Total, all sectors"
        eff_est = estimate_type or "Average per farm family"
        eff_rc = revenue_class or "All revenue classes"
        params_ff: list[Any] = [geo, eff_sector, eff_est]
        where_extra = ""
        if eff_rc != "ALL":
            where_extra += " AND revenue_class = ?"
            params_ff.append(eff_rc)
        if farm_type and farm_type not in ("All Farm Types", "Total, all farm types"):
            where_extra += " AND farm_type = ?"
            params_ff.append(farm_type)
        rows = query_dicts(
            f"""
            SELECT year, geo_name AS Geography, sector AS Sector, farm_type AS Farm_Type,
                   revenue_class AS Revenue_Class, estimate_type AS Estimate_Type,
                   metric AS Income_Component, {vcol} AS Value, status AS StatCan_Status
            FROM farm_family_income
            WHERE geo_code = ? AND sector = ? AND estimate_type = ?{where_extra}
            ORDER BY year DESC, farm_type_order, metric
            """,
            params_ff,
        )
        source_note = (
            f"Source: Statistics Canada Table 32-10-0213-01 (Total income of farm families | Sector: {eff_sector} | "
            f"Estimate: {eff_est}) | Basis: {basis_lbl}"
        )
    elif dataset == "ontario_counties":
        rows = query_dicts(
            f"""
            SELECT year, row_type AS Level, region AS Ontario_Region, county AS County,
                   category AS Category, commodity AS Commodity, {vcol} AS Amount_CAD, status AS Status
            FROM omafa_ontario_county_fcr
            WHERE year = ?
            ORDER BY row_type, region, county, commodity
            """,
            [year],
        )
        source_note = f"Source: OMAFA / Ontario Data Catalogue (Ontario farm cash receipts by county and commodity) | Basis: {basis_lbl}"
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported export dataset: {dataset}")

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([source_note])
    if rows:
        cols = list(rows[0].keys())
        writer.writerow(cols)
        for r in rows:
            writer.writerow([r[c] for c in cols])

    buf.seek(0)
    safe_ds = _safe_filename_token(dataset, "export")
    safe_geo = _safe_filename_token(geo.upper(), "CA")
    safe_basis = _safe_filename_token(basis, "nominal")
    filename = f"ofa_farm_income_{safe_ds}_{safe_geo}_{int(year)}_{safe_basis}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/forecasts/status")
def get_phase2_forecast_readiness() -> dict[str, Any]:
    """Phase 2 forecast & real-time shock modeling status."""
    return {
        "phase": 2,
        "status": "active",
        "scope": "Canada and provincial farm income forecasts, real-time shock/tariff modeling & Ontario enterprise budgets",
        "ready_leading_indicators": [
            "32-10-0046-01 (Quarterly Farm Cash Receipts through 2026 Q3)",
            "32-10-0098-01 (Monthly Farm Product Price Index through Sept 2026)",
            "18-10-0258-01 (Quarterly Farm Input Price Index through Q2 2026)",
            "Bank of Canada Valet API (Policy, Prime, 5Y GoC Bond & FXUSDCAD)",
            "12-10-0099-01 & 12-10-0175-01 (Provincial US HS-Section & Bilateral Partner Trade)",
            "14-10-0063-01 (LFS Agriculture Hourly Wages)",
            "OMAFA Grain Corn, Beef Feedlot & Ewe Flock Live Calculators",
        ],
    }
