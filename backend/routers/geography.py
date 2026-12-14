"""Provincial leaderboard, 2021 Census sub-provincial (CAR/CD/CCS) drill-down, OMAFA Ontario counties, and GeoJSON."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from backend.db import query_dicts, query_one
from pipeline.config import GEO_DIR

router = APIRouter(prefix="/api", tags=["geography"])


def _val_col(basis: str) -> str:
    return "value_real" if basis == "real" else "value_nominal"


@router.get("/geography/provinces")
def get_provinces_scorecard(
    year: int = Query(2025),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
) -> dict[str, Any]:
    vcol = _val_col(basis)
    rows = query_dicts(
        f"""
        WITH nfi AS (
            SELECT geo_code,
                   MAX(CASE WHEN year = ? AND component = 'Cash receipts, total' THEN {vcol} END) AS fcr,
                   MAX(CASE WHEN year = ? AND component = 'Operating expenses after rebates' THEN {vcol} END) AS opex,
                   MAX(CASE WHEN year = ? AND component = 'Net cash income' THEN {vcol} END) AS nci,
                   MAX(CASE WHEN year = ? AND component = 'Net cash income' THEN {vcol} END) AS nci_prior,
                   MAX(CASE WHEN year = ? AND component = 'Realized net income' THEN {vcol} END) AS rni,
                   MAX(CASE WHEN year = ? AND component = 'Net income, total' THEN {vcol} END) AS tni
            FROM net_farm_income
            WHERE year IN (?, ?) AND geo_code <> 'CA'
            GROUP BY geo_code
        ),
        va AS (
            SELECT geo_code, {vcol} AS nva
            FROM value_added
            WHERE year = ? AND component = 'Net value added' AND geo_code <> 'CA'
        ),
        atdp AS (
            SELECT geo_code,
                   MAX(CASE WHEN metric = 'Number of farms' AND estimate_type = 'Farms reporting' THEN value_nominal END) AS farm_count,
                   MAX(CASE WHEN metric = 'Net operating income' AND estimate_type = 'Average per farm' THEN {vcol} END) AS avg_noi_per_farm
            FROM farm_type_financials
            WHERE year = ? AND farm_type = 'All Farm Types' AND revenue_class = 'All revenue classes' AND geo_code <> 'CA'
            GROUP BY geo_code
        ),
        bs AS (
            SELECT geo_code,
                   MAX(CASE WHEN item = 'Equity' THEN {vcol} END) AS equity,
                   MAX(CASE WHEN item = 'Total liabilities' THEN {vcol} END) AS debt
            FROM balance_sheet
            WHERE year = ? AND geo_code <> 'CA'
            GROUP BY geo_code
        ),
        top_comm AS (
            SELECT geo_code,
                   ARG_MAX(commodity, {vcol}) AS top_commodity,
                   MAX({vcol}) AS top_commodity_val
            FROM cash_receipts_annual
            WHERE year = ? AND is_leaf = TRUE AND category IN ('Crops', 'Livestock') AND geo_code <> 'CA'
            GROUP BY geo_code
        )
        SELECT
            g.geo_code, g.pr_uid, g.geo_name AS statcan_name, g.short_name, g.region,
            n.fcr, n.opex, n.nci, n.nci_prior, n.rni, n.tni,
            v.nva, a.farm_count, a.avg_noi_per_farm,
            b.equity, b.debt,
            tc.top_commodity, tc.top_commodity_val
        FROM dim_geo g
        JOIN nfi n ON g.geo_code = n.geo_code
        LEFT JOIN va v ON g.geo_code = v.geo_code
        LEFT JOIN atdp a ON g.geo_code = a.geo_code
        LEFT JOIN bs b ON g.geo_code = b.geo_code
        LEFT JOIN top_comm tc ON g.geo_code = tc.geo_code
        ORDER BY n.nci DESC
        """,
        [year, year, year, year - 1, year, year, year, year - 1, year, year, year, year],
    )

    can_nci = sum(float(r["nci"] or 0.0) for r in rows)
    can_fcr = sum(float(r["fcr"] or 0.0) for r in rows)
    for r in rows:
        r["margin_pct"] = (r["nci"] / r["fcr"] * 100.0) if (r["fcr"] and r["nci"] is not None) else None
        r["yoy_nci_diff"] = (r["nci"] - r["nci_prior"]) if (r["nci"] is not None and r["nci_prior"] is not None) else None
        r["yoy_nci_pct"] = (
            r["yoy_nci_diff"] / abs(r["nci_prior"]) * 100.0
            if (r["yoy_nci_diff"] is not None and r["nci_prior"] and abs(r["nci_prior"]) > 1)
            else None
        )
        r["share_of_national_nci"] = (r["nci"] / can_nci * 100.0) if (r["nci"] is not None and can_nci) else None
        r["share_of_national_fcr"] = (r["fcr"] / can_fcr * 100.0) if (r["fcr"] is not None and can_fcr) else None

    return {"year": year, "basis": basis, "provinces": rows}


@router.get("/geography/subprovincial")
def get_subprovincial_census(
    level: str = Query("CAR", pattern="^(CAR|CD|CCS)$"),
    prov: str = Query("CA"),
    cd_uid: str | None = Query(None),
) -> dict[str, Any]:
    """2021 Census of Agriculture sub-provincial revenues, expenses, implied NOI, and dominant farm type."""
    where_clauses = ["c.geo_level = ?"]
    params: list[Any] = [level]
    if prov != "CA":
        where_clauses.append("c.prov_code = ?")
        params.append(prov)
    if level == "CCS" and cd_uid:
        where_clauses.append("SUBSTRING(c.boundary_uid, 1, 4) = ?")
        params.append(cd_uid[:4])

    where_sql = " AND ".join(where_clauses)
    rows = query_dicts(
        f"""
        WITH dom_ft AS (
            SELECT boundary_uid,
                   ARG_MAX(farm_type_clean, farm_count) AS dominant_farm_type,
                   MAX(farm_count) AS dominant_farm_count
            FROM census_farm_types
            WHERE geo_level = ?
              AND farm_type_clean NOT IN ('Total farm types', 'Total number of farms')
              AND farm_type_clean NOT LIKE 'Total%'
            GROUP BY boundary_uid
        )
        SELECT
            c.geo_level, c.boundary_uid, c.pr_uid, c.prov_code,
            c.region_name, c.full_name, c.farms_reporting,
            c.operating_revenues, c.operating_expenses, c.implied_noi,
            c.expense_ratio_pct, c.margin_pct,
            c.avg_rev_per_farm, c.avg_noi_per_farm, c.status,
            d.dominant_farm_type, d.dominant_farm_count
        FROM census_subprovincial c
        LEFT JOIN dom_ft d ON c.boundary_uid = d.boundary_uid
        WHERE {where_sql}
        ORDER BY COALESCE(c.operating_revenues, -1) DESC
        """,
        [level, *params],
    )
    return {
        "census_year": 2021,
        "level": level,
        "prov": prov,
        "count": len(rows),
        "regions": rows,
    }


@router.get("/geography/subprovincial/detail")
def get_subprovincial_detail(
    boundary_uid: str = Query(...),
    level: str = Query("CD", pattern="^(CAR|CD|CCS)$"),
) -> dict[str, Any]:
    summary = query_one(
        "SELECT * FROM census_subprovincial WHERE geo_level = ? AND boundary_uid = ?",
        [level, boundary_uid],
    )
    farm_types = query_dicts(
        """
        SELECT farm_type_clean AS farm_type, farm_count
        FROM census_farm_types
        WHERE geo_level = ? AND boundary_uid = ?
          AND farm_type_clean NOT LIKE 'Total%'
          AND farm_count > 0
        ORDER BY farm_count DESC
        """,
        [level, boundary_uid],
    )
    municipalities = []
    if level == "CD":
        municipalities = query_dicts(
            """
            SELECT boundary_uid, region_name, farms_reporting,
                   operating_revenues, operating_expenses, implied_noi, margin_pct, status
            FROM census_subprovincial
            WHERE geo_level = 'CCS' AND SUBSTRING(boundary_uid, 1, 4) = ?
            ORDER BY COALESCE(operating_revenues, -1) DESC
            """,
            [boundary_uid[:4]],
        )
    return {
        "summary": summary,
        "farm_types": farm_types,
        "municipalities": municipalities,
    }


@router.get("/geography/ontario-counties")
def get_ontario_counties(
    year: int = Query(2025),
    commodity: str = Query("Total Farm Cash Receipts"),
    county: str | None = Query(None),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
) -> dict[str, Any]:
    vcol = _val_col(basis)
    yr_bounds = query_one("SELECT MIN(year) AS min_y, MAX(year) AS max_y FROM omafa_ontario_county_fcr") or {}
    eff_year = min(max(year, int(yr_bounds.get("min_y") or 2011)), int(yr_bounds.get("max_y") or 2025))

    commodities_list = [
        r["commodity"]
        for r in query_dicts(
            """
            SELECT commodity, MAX(value_nominal) AS max_v
            FROM omafa_ontario_county_fcr
            WHERE year = ? AND row_type = 'province'
            GROUP BY commodity
            ORDER BY CASE WHEN commodity = 'Total Farm Cash Receipts' THEN 0 ELSE 1 END, max_v DESC
            """,
            [eff_year],
        )
    ]

    counties = query_dicts(
        f"""
        SELECT c.county, c.region, c.{vcol} AS current, p.{vcol} AS prior, c.status
        FROM omafa_ontario_county_fcr c
        LEFT JOIN omafa_ontario_county_fcr p
          ON c.county = p.county AND c.commodity = p.commodity AND c.row_type = p.row_type AND p.year = ?
        WHERE c.year = ? AND c.row_type = 'county' AND c.commodity = ?
        ORDER BY COALESCE(c.{vcol}, -1) DESC
        """,
        [eff_year - 1, eff_year, commodity],
    )
    prov_row = query_one(
        f"""
        SELECT {vcol} AS prov_val
        FROM omafa_ontario_county_fcr
        WHERE year = ? AND row_type = 'province' AND commodity = ?
        LIMIT 1
        """,
        [eff_year, commodity],
    )
    county_sum = sum(float(c["current"] or 0.0) for c in counties)
    prov_val = float(prov_row["prov_val"]) if (prov_row and prov_row["prov_val"] is not None and float(prov_row["prov_val"]) > 0) else 0.0
    # Use official provincial total as denominator so suppressed counties don't artificially inflate published county shares
    prov_tot = prov_val if prov_val > 0 else county_sum
    for c in counties:
        c["diff"] = (c["current"] - c["prior"]) if (c["current"] is not None and c["prior"] is not None) else None
        c["pct_change"] = (
            c["diff"] / abs(c["prior"]) * 100.0
            if (c["diff"] is not None and c["prior"] and abs(c["prior"]) > 1)
            else None
        )
        c["share_pct"] = (c["current"] / prov_tot * 100.0) if (c["current"] is not None and prov_tot > 0) else None

    regions = query_dicts(
        f"""
        SELECT c.region, c.{vcol} AS current, p.{vcol} AS prior
        FROM omafa_ontario_county_fcr c
        LEFT JOIN omafa_ontario_county_fcr p
          ON c.region = p.region AND c.commodity = p.commodity AND c.row_type = p.row_type AND p.year = ?
        WHERE c.year = ? AND c.row_type = 'region' AND c.commodity = ?
        ORDER BY COALESCE(c.{vcol}, -1) DESC
        """,
        [eff_year - 1, eff_year, commodity],
    )

    selected_county = county or (counties[0]["county"] if counties else None)
    county_breakdown = []
    county_history = []
    if selected_county:
        county_breakdown = query_dicts(
            f"""
            SELECT c.commodity, c.category, c.{vcol} AS current, p.{vcol} AS prior, c.status
            FROM omafa_ontario_county_fcr c
            LEFT JOIN omafa_ontario_county_fcr p
              ON c.county = p.county AND c.commodity = p.commodity AND c.row_type = p.row_type AND p.year = ?
            WHERE c.year = ? AND c.row_type = 'county' AND c.county = ?
              AND c.commodity <> 'Total Farm Cash Receipts'
              AND COALESCE(c.{vcol}, 0) > 0
            ORDER BY c.{vcol} DESC
            """,
            [eff_year - 1, eff_year, selected_county],
        )
        county_history = query_dicts(
            f"""
            SELECT year, {vcol} AS val
            FROM omafa_ontario_county_fcr
            WHERE row_type = 'county' AND county = ? AND commodity = ?
            ORDER BY year
            """,
            [selected_county, commodity],
        )

    return {
        "year": eff_year,
        "available_years": [int(yr_bounds.get("min_y") or 2011), int(yr_bounds.get("max_y") or 2025)],
        "commodity": commodity,
        "commodities": commodities_list,
        "basis": basis,
        "counties": counties,
        "regions": regions,
        "selected_county": selected_county,
        "county_breakdown": county_breakdown,
        "county_history": county_history,
    }


_GEOJSON_CACHE: dict[str, tuple[float, Any]] = {}


@router.get("/geo/{layer}")
def get_geojson(layer: str) -> JSONResponse:
    if layer not in ("provinces", "car", "cd", "ontario_cd"):
        raise HTTPException(status_code=404, detail="Unknown geography layer")
    path = GEO_DIR / f"{layer}.geojson"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"GeoJSON layer {layer} not generated yet")
    mtime = path.stat().st_mtime
    cached = _GEOJSON_CACHE.get(layer)
    if cached is not None and cached[0] == mtime:
        data = cached[1]
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        _GEOJSON_CACHE[layer] = (mtime, data)
    return JSONResponse(content=data, headers={"Cache-Control": "public, max-age=86400"})
