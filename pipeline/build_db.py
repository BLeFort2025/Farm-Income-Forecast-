"""DuckDB analytical database builder for Statistics Canada & OMAFA datasets."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import openpyxl
import pandas as pd

from pipeline.config import (
    DATA_DIR,
    DB_PATH,
    META_DIR,
    RAW_DIR,
    STATCAN_BY_ID,
    STATCAN_TABLES,
)
from pipeline.fetch_statcan import extract_dimension_hierarchy, load_cached_metadata
from pipeline.taxonomy import (
    AFTER_REBATES_CANONICAL_ITEMS,
    COMMODITY_DISPLAY_NAMES,
    COMMODITY_SUBGROUPS,
    EXPENSE_PILLAR_MAP,
    FARM_TYPE_DISPLAY_NAMES,
    GEO_MAP,
    LEGACY_ATDP_METRIC_MAP,
    PRUID_TO_GEO_CODE,
    REVENUE_CLASS_ORDER,
)

# Canonical leaf-level commodity list for 32-10-0045-01 / 32-10-0046-01
# We derive hierarchy directly from StatCan cube metadata (parentMemberId) so sums reconcile 100%.


def _csv_src(csv_path: Path) -> str:
    return (
        f"read_csv('{csv_path.as_posix()}', delim=',', quote='\"', escape='\"', "
        f"header=true, all_varchar=true, strict_mode=false)"
    )


def _strip_code(col: str) -> str:
    return f"TRIM(REGEXP_REPLACE({col}, '\\s*\\[[^\\]]+\\]\\s*$', ''))"


def _scalar_expr(val_col: str = '"VALUE"', uom_col: str = '"UOM"', scalar_col: str = '"SCALAR_ID"') -> str:
    return (
        f"CASE WHEN {uom_col} = 'Dollars' "
        f"THEN TRY_CAST({val_col} AS DOUBLE) * POWER(10, COALESCE(TRY_CAST({scalar_col} AS INTEGER), 0)) "
        f"ELSE TRY_CAST({val_col} AS DOUBLE) END"
    )


def _create_dim_tables(con: duckdb.DuckDBPyConnection) -> None:
    geo_rows = [
        (name, info["geo_code"], info["pr_uid"], info["short_name"], info["region"], info["sort_order"])
        for name, info in GEO_MAP.items()
    ]
    con.execute("DROP TABLE IF EXISTS dim_geo")
    con.execute(
        """
        CREATE TABLE dim_geo (
            geo_name VARCHAR PRIMARY KEY,
            geo_code VARCHAR,
            pr_uid VARCHAR,
            short_name VARCHAR,
            region VARCHAR,
            sort_order INTEGER
        )
        """
    )
    con.executemany("INSERT INTO dim_geo VALUES (?, ?, ?, ?, ?, ?)", geo_rows)

    ft_rows = [(raw, display, idx) for idx, (raw, display) in enumerate(FARM_TYPE_DISPLAY_NAMES.items())]
    con.execute("DROP TABLE IF EXISTS dim_farm_type")
    con.execute(
        """
        CREATE TABLE dim_farm_type (
            raw_name VARCHAR PRIMARY KEY,
            display_name VARCHAR,
            sort_order INTEGER
        )
        """
    )
    con.executemany("INSERT INTO dim_farm_type VALUES (?, ?, ?)", ft_rows)

    rc_rows = [(raw, order) for raw, order in REVENUE_CLASS_ORDER.items()]
    con.execute("DROP TABLE IF EXISTS dim_revenue_class")
    con.execute(
        """
        CREATE TABLE dim_revenue_class (
            revenue_class VARCHAR PRIMARY KEY,
            sort_order INTEGER
        )
        """
    )
    con.executemany("INSERT INTO dim_revenue_class VALUES (?, ?)", rc_rows)


def _load_cpi(con: duckdb.DuckDBPyConnection) -> int:
    csv_path = RAW_DIR / "18100005.csv"
    con.execute("DROP TABLE IF EXISTS cpi_annual")
    con.execute(
        f"""
        CREATE TABLE cpi_annual AS
        WITH raw AS (
            SELECT
                TRY_CAST("REF_DATE" AS INTEGER) AS year,
                TRY_CAST("VALUE" AS DOUBLE) AS cpi_index
            FROM {_csv_src(csv_path)}
            WHERE "GEO" = 'Canada'
              AND "Products and product groups" = 'All-items'
              AND TRY_CAST("VALUE" AS DOUBLE) IS NOT NULL
        ),
        latest AS (
            SELECT MAX(year) AS base_year,
                   ARG_MAX(cpi_index, year) AS base_cpi
            FROM raw
        )
        SELECT
            r.year,
            r.cpi_index,
            l.base_year,
            l.base_cpi / r.cpi_index AS deflator_to_base
        FROM raw r CROSS JOIN latest l
        ORDER BY r.year
        """
    )
    return con.execute("SELECT COUNT(*) FROM cpi_annual").fetchone()[0]


def _load_net_farm_income(con: duckdb.DuckDBPyConnection) -> int:
    csv_path = RAW_DIR / "32100052.csv"
    con.execute("DROP TABLE IF EXISTS net_farm_income")
    con.execute(
        f"""
        CREATE TABLE net_farm_income AS
        SELECT
            TRY_CAST(r."REF_DATE" AS INTEGER) AS year,
            g.geo_code,
            g.short_name AS geo_name,
            r."Income components" AS component,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            ({_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')}) * c.deflator_to_base AS value_real,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN cpi_annual c ON TRY_CAST(r."REF_DATE" AS INTEGER) = c.year
        WHERE TRY_CAST(r."REF_DATE" AS INTEGER) IS NOT NULL
        """
    )
    return con.execute("SELECT COUNT(*) FROM net_farm_income").fetchone()[0]


def _load_value_added(con: duckdb.DuckDBPyConnection) -> int:
    csv_path = RAW_DIR / "32100048.csv"
    con.execute("DROP TABLE IF EXISTS value_added")
    con.execute(
        f"""
        CREATE TABLE value_added AS
        SELECT
            TRY_CAST(r."REF_DATE" AS INTEGER) AS year,
            g.geo_code,
            g.short_name AS geo_name,
            r."Value added account" AS component,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            ({_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')}) * c.deflator_to_base AS value_real,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN cpi_annual c ON TRY_CAST(r."REF_DATE" AS INTEGER) = c.year
        WHERE TRY_CAST(r."REF_DATE" AS INTEGER) IS NOT NULL
        """
    )
    return con.execute("SELECT COUNT(*) FROM value_added").fetchone()[0]


def _build_receipt_taxonomy_table(con: duckdb.DuckDBPyConnection) -> None:
    meta = load_cached_metadata(32100045)
    if not meta:
        raise RuntimeError("Missing cached metadata for 32100045")
    hier = extract_dimension_hierarchy(meta, dim_index=-1)
    by_id = {h["member_id"]: h for h in hier}

    # Resolve top-level category branch: Crop / Livestock / Direct Payments / Total
    def resolve_category(member_id: int) -> str:
        curr = by_id.get(member_id)
        seen: set[int] = set()
        while curr and curr["member_id"] not in seen:
            seen.add(curr["member_id"])
            nm = curr["member_name"]
            if nm == "Total crop receipts":
                return "Crops"
            if nm == "Total livestock and livestock product receipts":
                return "Livestock"
            if nm == "Total direct payments":
                return "Direct Payments"
            if nm == "Total farm cash receipts":
                return "Total"
            pid = curr["parent_member_id"]
            curr = by_id.get(pid) if pid is not None else None
        return "Other"

    # Determine canonical attribution-leaf items:
    # We use depth=2 items (immediate children of Total crop receipts / Total livestock / Total direct payments)
    # EXCEPT where an intermediate subtotal like Vegetables / Total fresh fruit / Floriculture / Eggs in shell has
    # exact additive children — we keep BOTH hierarchy levels tagged clearly via `is_leaf` and `depth`!
    rows = []
    for h in hier:
        raw_name = h["member_name"]
        cat = resolve_category(h["member_id"])
        display = COMMODITY_DISPLAY_NAMES.get(raw_name, raw_name)
        subgroup = COMMODITY_SUBGROUPS.get(
            raw_name,
            "Direct Payments" if cat == "Direct Payments" else (cat if cat in ("Crops", "Livestock", "Total") else "Other"),
        )
        parent_name = by_id[h["parent_member_id"]]["member_name"] if h["parent_member_id"] in by_id else None
        rows.append(
            (
                raw_name,
                display,
                cat,
                subgroup,
                h["member_id"],
                h["parent_member_id"],
                parent_name,
                h["depth"],
                h["is_leaf"],
                h["sort_order"],
            )
        )

    con.execute("DROP TABLE IF EXISTS dim_commodity_receipts")
    con.execute(
        """
        CREATE TABLE dim_commodity_receipts (
            raw_name VARCHAR PRIMARY KEY,
            display_name VARCHAR,
            category VARCHAR,
            subgroup VARCHAR,
            member_id INTEGER,
            parent_member_id INTEGER,
            parent_name VARCHAR,
            depth INTEGER,
            is_leaf BOOLEAN,
            sort_order INTEGER
        )
        """
    )
    con.executemany(
        "INSERT INTO dim_commodity_receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )


def _load_cash_receipts_annual(con: duckdb.DuckDBPyConnection) -> int:
    _build_receipt_taxonomy_table(con)
    csv_path = RAW_DIR / "32100045.csv"
    con.execute("DROP TABLE IF EXISTS cash_receipts_annual")
    con.execute(
        f"""
        CREATE TABLE cash_receipts_annual AS
        SELECT
            TRY_CAST(r."REF_DATE" AS INTEGER) AS year,
            g.geo_code,
            g.short_name AS geo_name,
            {_strip_code('r."Type of cash receipts"')} AS raw_commodity,
            COALESCE(d.display_name, {_strip_code('r."Type of cash receipts"')}) AS commodity,
            COALESCE(d.category, 'Other') AS category,
            COALESCE(d.subgroup, 'Other') AS subgroup,
            d.parent_name,
            d.depth,
            COALESCE(d.is_leaf, FALSE) AS is_leaf,
            d.sort_order,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            ({_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')}) * c.deflator_to_base AS value_real,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN dim_commodity_receipts d ON {_strip_code('r."Type of cash receipts"')} = d.raw_name
        LEFT JOIN cpi_annual c ON TRY_CAST(r."REF_DATE" AS INTEGER) = c.year
        WHERE TRY_CAST(r."REF_DATE" AS INTEGER) IS NOT NULL
        """
    )
    return con.execute("SELECT COUNT(*) FROM cash_receipts_annual").fetchone()[0]


def _load_cash_receipts_quarterly(con: duckdb.DuckDBPyConnection) -> int:
    csv_path = RAW_DIR / "32100046.csv"
    con.execute("DROP TABLE IF EXISTS cash_receipts_quarterly")
    con.execute(
        f"""
        CREATE TABLE cash_receipts_quarterly AS
        SELECT
            r."REF_DATE" AS ref_date,
            TRY_CAST(SUBSTRING(r."REF_DATE", 1, 4) AS INTEGER) AS year,
            CASE SUBSTRING(r."REF_DATE", 6, 2)
                WHEN '01' THEN 1
                WHEN '04' THEN 2
                WHEN '07' THEN 3
                WHEN '10' THEN 4
                ELSE NULL
            END AS quarter,
            g.geo_code,
            g.short_name AS geo_name,
            {_strip_code('r."Type of cash receipts"')} AS raw_commodity,
            COALESCE(d.display_name, {_strip_code('r."Type of cash receipts"')}) AS commodity,
            COALESCE(d.category, 'Other') AS category,
            COALESCE(d.subgroup, 'Other') AS subgroup,
            d.depth,
            COALESCE(d.is_leaf, FALSE) AS is_leaf,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN dim_commodity_receipts d ON {_strip_code('r."Type of cash receipts"')} = d.raw_name
        WHERE LENGTH(r."REF_DATE") >= 7
        """
    )
    return con.execute("SELECT COUNT(*) FROM cash_receipts_quarterly").fetchone()[0]


def _load_operating_expenses(con: duckdb.DuckDBPyConnection) -> int:
    meta = load_cached_metadata(32100049)
    if not meta:
        raise RuntimeError("Missing cached metadata for 32100049")
    hier = extract_dimension_hierarchy(meta, dim_index=-1)
    by_id = {h["member_id"]: h for h in hier}
    canonical_set = set(AFTER_REBATES_CANONICAL_ITEMS)

    def resolve_basis(name: str) -> str:
        low = name.lower()
        if "depreciation" in low:
            return "depreciation"
        if "rebates" in low and "after rebates" not in low and "before rebates" not in low:
            return "rebates"
        if "after rebates" in low:
            return "after_rebates"
        if name in canonical_set:
            return "after_rebates"
        if name in ("Total expenses before rebates", "Total gross operating expenses"):
            return "before_rebates_total"
        return "before_rebates"

    dim_rows = []
    for h in hier:
        raw_name = h["member_name"]
        display, pillar = EXPENSE_PILLAR_MAP.get(raw_name, (raw_name, "Other / Summary"))
        if raw_name in ("Total expenses after rebates", "Total operating expenses after rebates",
                        "Total expenses before rebates", "Total gross operating expenses", "Total rebates"):
            pillar = "Summary"
        elif "rebate" in raw_name.lower() and "after rebates" not in raw_name.lower() and "before rebates" not in raw_name.lower():
            pillar = "Rebates"
        parent_name = by_id[h["parent_member_id"]]["member_name"] if h["parent_member_id"] in by_id else None
        dim_rows.append(
            (
                raw_name,
                display,
                pillar,
                resolve_basis(raw_name),
                raw_name in canonical_set,
                parent_name,
                h["depth"],
                h["is_leaf"],
                h["sort_order"],
            )
        )

    con.execute("DROP TABLE IF EXISTS dim_expenses")
    con.execute(
        """
        CREATE TABLE dim_expenses (
            raw_name VARCHAR PRIMARY KEY,
            display_name VARCHAR,
            pillar VARCHAR,
            basis VARCHAR,
            is_canonical_after_rebates BOOLEAN,
            parent_name VARCHAR,
            depth INTEGER,
            is_leaf BOOLEAN,
            sort_order INTEGER
        )
        """
    )
    con.executemany("INSERT INTO dim_expenses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", dim_rows)

    csv_path = RAW_DIR / "32100049.csv"
    con.execute("DROP TABLE IF EXISTS operating_expenses")
    con.execute(
        f"""
        CREATE TABLE operating_expenses AS
        SELECT
            TRY_CAST(r."REF_DATE" AS INTEGER) AS year,
            g.geo_code,
            g.short_name AS geo_name,
            r."Expenses and rebates" AS raw_item,
            COALESCE(d.display_name, r."Expenses and rebates") AS item,
            COALESCE(d.pillar, 'Other') AS pillar,
            COALESCE(d.basis, 'other') AS basis,
            COALESCE(d.is_canonical_after_rebates, FALSE) AS is_canonical_after_rebates,
            d.parent_name,
            d.depth,
            COALESCE(d.is_leaf, FALSE) AS is_leaf,
            d.sort_order,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            ({_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')}) * c.deflator_to_base AS value_real,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN dim_expenses d ON r."Expenses and rebates" = d.raw_name
        LEFT JOIN cpi_annual c ON TRY_CAST(r."REF_DATE" AS INTEGER) = c.year
        WHERE TRY_CAST(r."REF_DATE" AS INTEGER) IS NOT NULL
        """
    )
    return con.execute("SELECT COUNT(*) FROM operating_expenses").fetchone()[0]


def _load_direct_payments(con: duckdb.DuckDBPyConnection) -> int:
    meta = load_cached_metadata(32100106)
    hier = extract_dimension_hierarchy(meta, dim_index=-1) if meta else []
    by_id = {h["member_id"]: h for h in hier}
    dim_rows = [
        (
            h["member_name"],
            by_id[h["parent_member_id"]]["member_name"] if h["parent_member_id"] in by_id else None,
            h["depth"],
            h["is_leaf"],
            h["sort_order"],
        )
        for h in hier
    ]
    con.execute("DROP TABLE IF EXISTS dim_direct_payments")
    con.execute(
        """
        CREATE TABLE dim_direct_payments (
            program_name VARCHAR PRIMARY KEY,
            parent_name VARCHAR,
            depth INTEGER,
            is_leaf BOOLEAN,
            sort_order INTEGER
        )
        """
    )
    con.executemany("INSERT INTO dim_direct_payments VALUES (?, ?, ?, ?, ?)", dim_rows)

    csv_path = RAW_DIR / "32100106.csv"
    con.execute("DROP TABLE IF EXISTS direct_payments")
    con.execute(
        f"""
        CREATE TABLE direct_payments AS
        SELECT
            TRY_CAST(r."REF_DATE" AS INTEGER) AS year,
            g.geo_code,
            g.short_name AS geo_name,
            r."Direct payments and rebates" AS program_name,
            d.parent_name,
            d.depth,
            COALESCE(d.is_leaf, FALSE) AS is_leaf,
            d.sort_order,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            ({_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')}) * c.deflator_to_base AS value_real,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN dim_direct_payments d ON r."Direct payments and rebates" = d.program_name
        LEFT JOIN cpi_annual c ON TRY_CAST(r."REF_DATE" AS INTEGER) = c.year
        WHERE TRY_CAST(r."REF_DATE" AS INTEGER) IS NOT NULL
        """
    )
    return con.execute("SELECT COUNT(*) FROM direct_payments").fetchone()[0]


def _load_farm_type_financials(con: duckdb.DuckDBPyConnection) -> int:
    csv_path = RAW_DIR / "32100136.csv"
    con.execute("DROP TABLE IF EXISTS farm_type_financials")
    con.execute(
        f"""
        CREATE TABLE farm_type_financials AS
        SELECT
            TRY_CAST(r."REF_DATE" AS INTEGER) AS year,
            g.geo_code,
            g.short_name AS geo_name,
            {_strip_code('r."Farm type"')} AS raw_farm_type,
            COALESCE(ft.display_name, {_strip_code('r."Farm type"')}) AS farm_type,
            COALESCE(ft.sort_order, 99) AS farm_type_order,
            r."Revenue class" AS revenue_class,
            COALESCE(rc.sort_order, 99) AS revenue_class_order,
            r."Estimate type" AS estimate_type,
            r."Estimates" AS metric,
            r."UOM" AS uom,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            CASE WHEN r."UOM" = 'Dollars'
                 THEN ({_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')}) * c.deflator_to_base
                 ELSE TRY_CAST(r."VALUE" AS DOUBLE)
            END AS value_real,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN dim_farm_type ft ON {_strip_code('r."Farm type"')} = ft.raw_name
        LEFT JOIN dim_revenue_class rc ON r."Revenue class" = rc.revenue_class
        LEFT JOIN cpi_annual c ON TRY_CAST(r."REF_DATE" AS INTEGER) = c.year
        WHERE TRY_CAST(r."REF_DATE" AS INTEGER) IS NOT NULL
          AND (
              r."Estimate type" IN ('Average per farm', 'Total estimate')
              OR (r."Estimate type" = 'Farms reporting' AND r."Estimates" = 'Number of farms')
          )
        ORDER BY g.geo_code, year, farm_type_order, revenue_class_order, estimate_type, metric
        """
    )
    return con.execute("SELECT COUNT(*) FROM farm_type_financials").fetchone()[0]


def _load_farm_type_history_legacy(con: duckdb.DuckDBPyConnection) -> int:
    """Load StatCan 32-10-0078-01 (1993-2014 average per farm by farm type) mapped to modern metric keys."""
    csv_path = RAW_DIR / "32100078.csv"
    con.execute("DROP TABLE IF EXISTS farm_type_history_legacy")
    if not csv_path.exists():
        con.execute(
            """
            CREATE TABLE farm_type_history_legacy (
                year INTEGER, geo_code VARCHAR, geo_name VARCHAR, farm_type VARCHAR,
                farm_type_order INTEGER, metric VARCHAR, raw_metric VARCHAR,
                value_nominal DOUBLE, value_real DOUBLE, status VARCHAR
            )
            """
        )
        return 0

    map_rows = [(k, v) for k, v in LEGACY_ATDP_METRIC_MAP.items()]
    con.execute("DROP TABLE IF EXISTS _legacy_metric_map")
    con.execute("CREATE TEMP TABLE _legacy_metric_map (raw_metric VARCHAR, canonical_metric VARCHAR)")
    con.executemany("INSERT INTO _legacy_metric_map VALUES (?, ?)", map_rows)

    con.execute(
        f"""
        CREATE TABLE farm_type_history_legacy AS
        SELECT
            TRY_CAST(r."REF_DATE" AS INTEGER) AS year,
            g.geo_code,
            g.short_name AS geo_name,
            COALESCE(ft.display_name, {_strip_code('r."Farm type"')}) AS farm_type,
            COALESCE(ft.sort_order, 99) AS farm_type_order,
            COALESCE(m.canonical_metric, r."Revenues and expenses") AS metric,
            r."Revenues and expenses" AS raw_metric,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            CASE WHEN r."UOM" = 'Dollars'
                 THEN ({_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')}) * c.deflator_to_base
                 ELSE TRY_CAST(r."VALUE" AS DOUBLE)
            END AS value_real,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN dim_farm_type ft ON {_strip_code('r."Farm type"')} = ft.raw_name
        LEFT JOIN _legacy_metric_map m ON r."Revenues and expenses" = m.raw_metric
        LEFT JOIN cpi_annual c ON TRY_CAST(r."REF_DATE" AS INTEGER) = c.year
        WHERE TRY_CAST(r."REF_DATE" AS INTEGER) IS NOT NULL
        ORDER BY g.geo_code, year, farm_type_order, metric
        """
    )
    return con.execute("SELECT COUNT(*) FROM farm_type_history_legacy").fetchone()[0]


def _load_farm_type_balance_sheet(con: duckdb.DuckDBPyConnection) -> int:
    """Load StatCan 32-10-0102-01 (Farm Financial Survey balance sheet by farm type, 2009-2023)."""
    csv_path = RAW_DIR / "32100102.csv"
    con.execute("DROP TABLE IF EXISTS farm_type_balance_sheet")
    if not csv_path.exists():
        con.execute(
            """
            CREATE TABLE farm_type_balance_sheet (
                year INTEGER, geo_code VARCHAR, geo_name VARCHAR, farm_type VARCHAR,
                farm_type_order INTEGER, item VARCHAR, uom VARCHAR,
                value_nominal DOUBLE, value_real DOUBLE, status VARCHAR
            )
            """
        )
        return 0

    con.execute(
        f"""
        CREATE TABLE farm_type_balance_sheet AS
        SELECT
            TRY_CAST(r."REF_DATE" AS INTEGER) AS year,
            g.geo_code,
            g.short_name AS geo_name,
            COALESCE(ft.display_name, {_strip_code('r."Farm type"')}) AS farm_type,
            COALESCE(ft.sort_order, 99) AS farm_type_order,
            r."Financial structure" AS item,
            r."UOM" AS uom,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            CASE WHEN r."UOM" = 'Dollars'
                 THEN ({_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')}) * c.deflator_to_base
                 ELSE TRY_CAST(r."VALUE" AS DOUBLE)
            END AS value_real,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN dim_farm_type ft ON {_strip_code('r."Farm type"')} = ft.raw_name
        LEFT JOIN cpi_annual c ON TRY_CAST(r."REF_DATE" AS INTEGER) = c.year
        WHERE TRY_CAST(r."REF_DATE" AS INTEGER) IS NOT NULL
        """
    )
    return con.execute("SELECT COUNT(*) FROM farm_type_balance_sheet").fetchone()[0]


def _load_omafa_brm_benchmarks(con: duckdb.DuckDBPyConnection) -> int:
    """Parse all 15 OMAFA Ontario Farm Financial Analysis benchmark workbooks (2012-2024)."""
    meta_path = META_DIR / "omafa_brm_meta.json"
    con.execute("DROP TABLE IF EXISTS omafa_subcommodity_benchmarks")
    con.execute(
        """
        CREATE TABLE omafa_subcommodity_benchmarks (
            slug VARCHAR,
            sub_commodity VARCHAR,
            farm_type VARCHAR,
            description VARCHAR,
            year INTEGER,
            farm_count DOUBLE,
            metric VARCHAR,
            pct_of_revenue DOUBLE
        )
        """
    )
    if not meta_path.exists():
        return 0

    entries = json.loads(meta_path.read_text(encoding="utf-8"))
    target_metrics = {
        "Cost of goods sold": "Cost of Goods Sold (Seed, Fert, Feed, Livestock, Pesticides)",
        "Gross Margin": "Gross Margin",
        "Direct Operating Expenses": "Direct Operating Expenses (Fuel, Labour, Drying, Packaging)",
        "Contribution Margin": "Contribution Margin",
        "Operating Overhead Expenses": "Operating Overhead (Repairs, Utilities, Insurance, Property Tax)",
        "EBITDAR": "EBITDAR",
        "Annual cost of capital (ACoC)": "Annual Cost of Capital (Rent & Depreciation)",
        "EBIT (Operating Profit)": "Operating Profit (EBIT)",
        "Interest Expenses": "Interest Expenses",
        "EBT (Net Farm Income)": "Net Farm Income (EBT)",
    }

    all_rows: list[tuple] = []
    for entry in entries:
        fpath = Path(entry["path"])
        if not fpath.exists():
            continue
        wb = openpyxl.load_workbook(fpath, data_only=True, read_only=True)
        # Second sheet is the English data sheet (after 'Definitions')
        sheet_name = wb.sheetnames[1] if len(wb.sheetnames) > 1 else wb.sheetnames[0]
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        wb.close()

        desc = ""
        year_row_idx = None
        for idx, r in enumerate(rows[:15]):
            joined = " ".join(str(c).strip() for c in r if c is not None)
            if "includes farms" in joined.lower() or "farm type" in joined.lower() and len(joined) > 45:
                desc = joined
            yr_cols = [
                (ci, int(c))
                for ci, c in enumerate(r)
                if isinstance(c, (int, float)) and 2005 <= int(c) <= 2030
            ]
            if len(yr_cols) >= 5:
                year_row_idx = idx
                break
        if year_row_idx is None:
            continue

        year_cols = [
            (ci, int(c))
            for ci, c in enumerate(rows[year_row_idx])
            if isinstance(c, (int, float)) and 2005 <= int(c) <= 2030
        ]
        # Only take the first contiguous year block (All Farms summary table, before any size-class block)
        seen_yrs: set[int] = set()
        first_block_cols: list[tuple[int, int]] = []
        for ci, yr in year_cols:
            if yr in seen_yrs:
                break
            seen_yrs.add(yr)
            first_block_cols.append((ci, yr))

        # Farm count row right below year header
        farm_counts: dict[int, float | None] = {}
        for r in rows[year_row_idx + 1 : year_row_idx + 5]:
            lbl = " ".join(str(c).strip() for c in r[:2] if c is not None).lower()
            if "number of farms" in lbl:
                for ci, yr in first_block_cols:
                    v = r[ci] if ci < len(r) else None
                    farm_counts[yr] = float(v) if isinstance(v, (int, float)) else None
                break

        for r in rows[year_row_idx + 1 : year_row_idx + 28]:
            lbl_raw = str(r[1]).strip() if len(r) > 1 and r[1] is not None else (str(r[0]).strip() if r and r[0] is not None else "")
            if not lbl_raw:
                continue
            matched_clean = None
            for k, clean_lbl in target_metrics.items():
                if lbl_raw.lower().strip() == k.lower().strip() or (k == "EBITDAR" and lbl_raw.strip().upper() == "EBITDAR"):
                    matched_clean = clean_lbl
                    break
            if not matched_clean:
                continue
            for ci, yr in first_block_cols:
                v = r[ci] if ci < len(r) else None
                if isinstance(v, (int, float)):
                    all_rows.append(
                        (
                            entry["slug"],
                            entry["label"],
                            entry["farm_type"],
                            desc,
                            yr,
                            farm_counts.get(yr),
                            matched_clean,
                            round(float(v) * 100.0, 2),
                        )
                    )

    if all_rows:
        con.executemany(
            "INSERT INTO omafa_subcommodity_benchmarks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            all_rows,
        )
    return len(all_rows)


def _load_omafa_corn_budget(con: duckdb.DuckDBPyConnection) -> int:
    """Parse OMAFA Grain Corn-Conventional Enterprise Budget (corn2.xlsx, Revised Jan 2026)."""
    xlsx_path = RAW_DIR / "omafa_corn_budget.xlsx"
    con.execute("DROP TABLE IF EXISTS omafa_corn_budget")
    con.execute(
        """
        CREATE TABLE omafa_corn_budget (
            revision VARCHAR,
            section VARCHAR,
            item VARCHAR,
            detail VARCHAR,
            cost_per_acre DOUBLE,
            sort_order INTEGER
        )
        """
    )
    if not xlsx_path.exists():
        return 0

    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    ws = wb["CORN"] if "CORN" in wb.sheetnames else wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    revision = "Jan 2026"
    for r in rows[:5]:
        for c in r:
            if c and "revised" in str(c).lower():
                revision = str(c).strip()

    # Extract key benchmark lines empirically verified in corn2.xlsx
    extracted: list[tuple[str, str, str, str, float, int]] = []
    idx_order = 0

    def add(sec: str, item: str, detail: str, val: Any) -> None:
        nonlocal idx_order
        if isinstance(val, (int, float)):
            extracted.append((revision, sec, item, detail, round(float(val), 2), idx_order))
            idx_order += 1

    for i, r in enumerate(rows[:90]):
        c0 = str(r[0]).strip() if r and r[0] is not None else ""
        c1 = str(r[1]).strip() if r and len(r) > 1 and r[1] is not None else ""
        c2 = str(r[2]).strip() if r and len(r) > 2 and r[2] is not None else ""
        val_g = r[6] if len(r) > 6 else None
        val_e = r[4] if len(r) > 4 else None

        if c0.startswith("Yield - bushel"):
            add("Assumptions", "Expected Yield (bu/acre)", "OMAFA Grain Corn", val_e)
        elif c0.startswith("Price - $/bushel"):
            add("Assumptions", "Expected Price ($/bu)", "OMAFA Grain Corn", val_e)
        elif c0 == "Seed":
            add("Variable Costs", "Seed", "32K kernels/acre", val_g)
        elif c0 == "Seed Treatment":
            add("Variable Costs", "Seed Treatment", "Fungicide/Insecticide", val_g)
        elif c0 == "Fertilizer" or (c1 in ("#1", "#2", "#3") and c2 in ("N", "P2O5", "K2O")):
            lbl = {"N": "Fertilizer — Nitrogen (N)", "P2O5": "Fertilizer — Phosphate (P2O5)", "K2O": "Fertilizer — Potash (K2O)"}.get(c2, f"Fertilizer ({c2})")
            add("Variable Costs", lbl, f"{r[4]} {r[3]}" if len(r) > 4 and r[4] else "", val_g)
        elif "Annual Grasses" in c0:
            add("Variable Costs", "Herbicides", "Annual grasses & broadleaf", val_g)
        elif c0 == "Production Insurance":
            add("Variable Costs", "Production Insurance", "Agricorp PI", val_g)
        elif c0 == "Program Premium":
            add("Variable Costs", "Risk Management Program Premium", "RMP / BRM", val_g)
        elif "Custom Work" in c0 or c2 in ("Pesticide Application", "Fertilizer Application"):
            add("Variable Costs", f"Custom Work — {c2 or 'Application'}", "Custom operator", val_g)
        elif c0.startswith("Drying"):
            add("Variable Costs", "Corn Drying (8 Points)", "Propane / natural gas", val_g)
        elif c0 == "Storage":
            add("Variable Costs", "Grain Storage (4 Months)", "Bin / elevator", val_g)
        elif c0 == "Trucking":
            add("Variable Costs", "Trucking & Hauling", "Field to elevator", val_g)
        elif c0 == "Marketing Fees":
            add("Variable Costs", "Marketing & Check-Off Fees", "GFO / elevator", val_g)
        elif c0 == "Fuel":
            add("Variable Costs", "Machinery Fuel", "Diesel & gas", val_g)
        elif c0.startswith("Mach. Repair"):
            add("Variable Costs", "Machinery Repairs & Maintenance", "Parts & shop", val_g)
        elif c0 == "Labour":
            add("Variable Costs", "Hired & Operator Labour", "Field operations", val_g)
        elif c0 == "Operating Capital":
            add("Variable Costs", "Operating Interest", "Short-term financing", val_g)
        elif c0 == "Total Variable Costs":
            add("Summary", "Total Variable Costs", "Per acre", val_g)
        elif c0 == "Depreciation":
            add("Fixed Costs", "Machinery & Building Depreciation", "Capital consumption", val_g)
        elif c0 == "Interest on Term Loans":
            add("Fixed Costs", "Interest on Term Loans", "Machinery / land financing", val_g)
        elif c0 == "General Fixed Costs":
            add("Fixed Costs", "General Fixed Overhead", "Property tax / overhead", val_g)
        elif c0 == "Total Fixed Costs":
            add("Summary", "Total Fixed Costs", "Excl. cash land rent", val_g)
        elif c0 == "Total Expected Revenues":
            add("Summary", "Expected Gross Revenue", "Yield × Price", val_e)
        elif c0 == "Expected Operating Margin":
            add("Summary", "Expected Operating Margin", "Revenue − Variable Costs", val_e)
        elif c0 == "Expected Net Revenue":
            add("Summary", "Expected Net Revenue (Before Land Rent)", "Revenue − Variable − Fixed", val_e)
        elif c2 == "" and len(r) > 6 and str(r[4] or "").strip() == "Total Costs":
            add("Assumptions", "Break-Even Price ($/bu)", "Covers variable + fixed costs", val_g)

    if extracted:
        con.executemany("INSERT INTO omafa_corn_budget VALUES (?, ?, ?, ?, ?, ?)", extracted)
    return len(extracted)


def _load_balance_sheet(con: duckdb.DuckDBPyConnection) -> int:
    csv_path = RAW_DIR / "32100056.csv"
    con.execute("DROP TABLE IF EXISTS balance_sheet")
    con.execute(
        f"""
        CREATE TABLE balance_sheet AS
        SELECT
            TRY_CAST(r."REF_DATE" AS INTEGER) AS year,
            g.geo_code,
            g.short_name AS geo_name,
            r."Commodities" AS item,
            r."UOM" AS uom,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            CASE WHEN r."UOM" = 'Dollars'
                 THEN ({_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')}) * c.deflator_to_base
                 ELSE TRY_CAST(r."VALUE" AS DOUBLE)
            END AS value_real,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN cpi_annual c ON TRY_CAST(r."REF_DATE" AS INTEGER) = c.year
        WHERE TRY_CAST(r."REF_DATE" AS INTEGER) IS NOT NULL
        """
    )
    return con.execute("SELECT COUNT(*) FROM balance_sheet").fetchone()[0]


def _load_farm_debt(con: duckdb.DuckDBPyConnection) -> int:
    csv_path = RAW_DIR / "32100051.csv"
    con.execute("DROP TABLE IF EXISTS farm_debt")
    con.execute(
        f"""
        CREATE TABLE farm_debt AS
        SELECT
            TRY_CAST(r."REF_DATE" AS INTEGER) AS year,
            g.geo_code,
            g.short_name AS geo_name,
            r."Type of lender" AS lender,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            ({_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')}) * c.deflator_to_base AS value_real,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN cpi_annual c ON TRY_CAST(r."REF_DATE" AS INTEGER) = c.year
        WHERE TRY_CAST(r."REF_DATE" AS INTEGER) IS NOT NULL
        """
    )
    return con.execute("SELECT COUNT(*) FROM farm_debt").fetchone()[0]


def _load_farm_family_income(con: duckdb.DuckDBPyConnection) -> int:
    csv_path = RAW_DIR / "32100213.csv"
    con.execute("DROP TABLE IF EXISTS farm_family_income")
    con.execute(
        f"""
        CREATE TABLE farm_family_income AS
        SELECT
            TRY_CAST(r."REF_DATE" AS INTEGER) AS year,
            g.geo_code,
            g.short_name AS geo_name,
            r."Sector" AS sector,
            {_strip_code('r."Farm type"')} AS raw_farm_type,
            COALESCE(ft.display_name, {_strip_code('r."Farm type"')}) AS farm_type,
            COALESCE(ft.sort_order, 99) AS farm_type_order,
            r."Revenue class" AS revenue_class,
            COALESCE(rc.sort_order, 99) AS revenue_class_order,
            r."Estimate type" AS estimate_type,
            r."Estimates" AS metric,
            r."UOM" AS uom,
            {_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')} AS value_nominal,
            CASE WHEN r."UOM" = 'Dollars'
                 THEN ({_scalar_expr('r."VALUE"', 'r."UOM"', 'r."SCALAR_ID"')}) * c.deflator_to_base
                 ELSE TRY_CAST(r."VALUE" AS DOUBLE)
            END AS value_real,
            r."STATUS" AS status
        FROM {_csv_src(csv_path)} r
        JOIN dim_geo g ON r."GEO" = g.geo_name
        LEFT JOIN dim_farm_type ft ON {_strip_code('r."Farm type"')} = ft.raw_name
        LEFT JOIN dim_revenue_class rc ON r."Revenue class" = rc.revenue_class
        LEFT JOIN cpi_annual c ON TRY_CAST(r."REF_DATE" AS INTEGER) = c.year
        WHERE TRY_CAST(r."REF_DATE" AS INTEGER) IS NOT NULL
          AND (
              r."Estimate type" IN ('Average per farm family', 'Total estimate')
              OR (r."Estimate type" = 'Farm families reporting' AND r."Estimates" = 'Number of farm families')
          )
        ORDER BY g.geo_code, year, sector, farm_type_order, revenue_class_order, estimate_type, metric
        """
    )
    return con.execute("SELECT COUNT(*) FROM farm_family_income").fetchone()[0]


def _load_census_subprovincial(con: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    rev_csv = RAW_DIR / "32100240.csv"
    exp_csv = RAW_DIR / "32100241.csv"
    ft_csv = RAW_DIR / "32100231.csv"

    # Extract clean geo_level, canonical StatCan boundary UID (PRUID, CARUID, CDUID, CCSUID)
    # StatCan 2021 Census GEO tags look like:
    #   "Canada [000000000]"
    #   "Ontario [PR350000000]"
    #   "Southern Ontario Region, Ontario [CAR350100000]" -> CARUID = 3501
    #   "Middlesex, Ontario [CD350139000]" -> CDUID = 3539 (PR 2 digits + CD 2 digits at pos 7..8! Wait: verify exact tag format!)
    # Better yet: use DGUID! StatCan DGUIDs are standard (verified live on 2021 Census CSVs):
    #   PR:  2021A0002{PRUID}       (e.g. 2021A000235)
    #   CAR: 2021S0501{CARUID}      (e.g. 2021S05013501)
    #   CD:  2021A0003{CDUID}       (e.g. 2021A00033539)
    #   CCS: 2021S0502{CCSUID}      (e.g. 2021S05023539041)
    con.execute("DROP TABLE IF EXISTS census_subprovincial")
    con.execute(
        f"""
        CREATE TABLE census_subprovincial AS
        WITH rev AS (
            SELECT
                "GEO" AS raw_geo,
                "DGUID" AS dguid,
                MAX(CASE WHEN "Total operating revenues, excluding forest products" = 'Number of farms reporting'
                         THEN TRY_CAST("VALUE" AS DOUBLE) END) AS farms_reporting_rev,
                MAX(CASE WHEN "Total operating revenues, excluding forest products" = 'Dollars'
                         THEN {_scalar_expr('"VALUE"', '"UOM"', '"SCALAR_ID"')} END) AS operating_revenues,
                MAX(CASE WHEN "Total operating revenues, excluding forest products" = 'Dollars'
                         THEN "STATUS" END) AS rev_status
            FROM {_csv_src(rev_csv)}
            GROUP BY "GEO", "DGUID"
        ),
        exp AS (
            SELECT
                "GEO" AS raw_geo,
                "DGUID" AS dguid,
                MAX(CASE WHEN "Total farm operating expenses" = 'Number of farms reporting'
                         THEN TRY_CAST("VALUE" AS DOUBLE) END) AS farms_reporting_exp,
                MAX(CASE WHEN "Total farm operating expenses" = 'Dollars'
                         THEN {_scalar_expr('"VALUE"', '"UOM"', '"SCALAR_ID"')} END) AS operating_expenses,
                MAX(CASE WHEN "Total farm operating expenses" = 'Dollars'
                         THEN "STATUS" END) AS exp_status
            FROM {_csv_src(exp_csv)}
            GROUP BY "GEO", "DGUID"
        ),
        joined AS (
            SELECT
                r.raw_geo,
                r.dguid,
                TRIM(REGEXP_REPLACE(r.raw_geo, '\\s*\\[[^\\]]+\\]\\s*$', '')) AS clean_geo_label,
                REGEXP_EXTRACT(r.raw_geo, '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 1) AS tag_level,
                REGEXP_EXTRACT(r.raw_geo, '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 2) AS tag_digits,
                r.farms_reporting_rev,
                e.farms_reporting_exp,
                r.operating_revenues,
                e.operating_expenses,
                r.rev_status,
                e.exp_status
            FROM rev r
            LEFT JOIN exp e ON r.raw_geo = e.raw_geo
        )
        SELECT
            CASE
                WHEN raw_geo LIKE 'Canada%' THEN 'CA'
                WHEN tag_level IN ('PR', 'CAR', 'CD', 'CCS') THEN tag_level
                ELSE 'OTHER'
            END AS geo_level,
            CASE
                WHEN raw_geo LIKE 'Canada%' THEN '00'
                WHEN tag_level = 'PR' THEN SUBSTRING(tag_digits, 1, 2)
                WHEN tag_level = 'CAR' THEN SUBSTRING(tag_digits, 1, 4)
                WHEN tag_level = 'CD' THEN SUBSTRING(tag_digits, 1, 2) || SUBSTRING(tag_digits, 5, 2)
                WHEN tag_level = 'CCS' THEN SUBSTRING(tag_digits, 1, 2) || SUBSTRING(tag_digits, 5, 5)
                ELSE RIGHT(COALESCE(dguid, ''), 4)
            END AS boundary_uid,
            CASE
                WHEN raw_geo LIKE 'Canada%' THEN '00'
                ELSE SUBSTRING(tag_digits, 1, 2)
            END AS pr_uid,
            CASE SUBSTRING(tag_digits, 1, 2)
                WHEN '10' THEN 'NL' WHEN '11' THEN 'PE' WHEN '12' THEN 'NS' WHEN '13' THEN 'NB'
                WHEN '24' THEN 'QC' WHEN '35' THEN 'ON' WHEN '46' THEN 'MB' WHEN '47' THEN 'SK'
                WHEN '48' THEN 'AB' WHEN '59' THEN 'BC'
                ELSE 'CA'
            END AS prov_code,
            TRIM(SPLIT_PART(clean_geo_label, ',', 1)) AS region_name,
            clean_geo_label AS full_name,
            raw_geo,
            dguid,
            COALESCE(farms_reporting_rev, farms_reporting_exp) AS farms_reporting,
            operating_revenues,
            operating_expenses,
            CASE WHEN operating_revenues IS NOT NULL AND operating_expenses IS NOT NULL
                 THEN operating_revenues - operating_expenses END AS implied_noi,
            CASE WHEN operating_revenues IS NOT NULL AND operating_revenues > 0 AND operating_expenses IS NOT NULL
                 THEN (operating_expenses / operating_revenues) * 100.0 END AS expense_ratio_pct,
            CASE WHEN operating_revenues IS NOT NULL AND operating_revenues > 0 AND operating_expenses IS NOT NULL
                 THEN ((operating_revenues - operating_expenses) / operating_revenues) * 100.0 END AS margin_pct,
            CASE WHEN COALESCE(farms_reporting_rev, 0) > 0 AND operating_revenues IS NOT NULL
                 THEN operating_revenues / farms_reporting_rev END AS avg_rev_per_farm,
            CASE WHEN COALESCE(farms_reporting_rev, 0) > 0 AND operating_revenues IS NOT NULL AND operating_expenses IS NOT NULL
                 THEN (operating_revenues - operating_expenses) / farms_reporting_rev END AS avg_noi_per_farm,
            COALESCE(rev_status, exp_status) AS status
        FROM joined
        WHERE raw_geo LIKE 'Canada%' OR tag_level IN ('PR', 'CAR', 'CD', 'CCS')
        """
    )

    # Also load Census 2021 farm types by sub-provincial geography
    con.execute("DROP TABLE IF EXISTS census_farm_types")
    # Inspect column name dynamically from CSV header
    ft_cols = [
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM {_csv_src(ft_csv)} LIMIT 1"
        ).fetchall()
    ]
    ft_dim_col = next(
        (c for c in ft_cols if "farm type" in c.lower() or "north american" in c.lower()),
        ft_cols[3],
    )
    con.execute(
        f"""
        CREATE TABLE census_farm_types AS
        SELECT
            CASE
                WHEN r."GEO" LIKE 'Canada%' THEN 'CA'
                ELSE REGEXP_EXTRACT(r."GEO", '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 1)
            END AS geo_level,
            CASE
                WHEN r."GEO" LIKE 'Canada%' THEN '00'
                WHEN REGEXP_EXTRACT(r."GEO", '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 1) = 'PR'
                    THEN SUBSTRING(REGEXP_EXTRACT(r."GEO", '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 2), 1, 2)
                WHEN REGEXP_EXTRACT(r."GEO", '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 1) = 'CAR'
                    THEN SUBSTRING(REGEXP_EXTRACT(r."GEO", '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 2), 1, 4)
                WHEN REGEXP_EXTRACT(r."GEO", '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 1) = 'CD'
                    THEN SUBSTRING(REGEXP_EXTRACT(r."GEO", '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 2), 1, 2)
                         || SUBSTRING(REGEXP_EXTRACT(r."GEO", '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 2), 5, 2)
                ELSE SUBSTRING(REGEXP_EXTRACT(r."GEO", '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 2), 1, 2)
                     || SUBSTRING(REGEXP_EXTRACT(r."GEO", '\\[(PR|CAR|CD|CCS)([0-9]+)\\]', 2), 5, 5)
            END AS boundary_uid,
            r."GEO" AS raw_geo,
            TRIM(REGEXP_REPLACE(r."{ft_dim_col}", '\\s*\\[[^\\]]+\\]\\s*$', '')) AS farm_type_clean,
            TRY_CAST(r."VALUE" AS INTEGER) AS farm_count,
            r."STATUS" AS status
        FROM {_csv_src(ft_csv)} r
        WHERE TRY_CAST(r."VALUE" AS INTEGER) IS NOT NULL
        """
    )

    c1 = con.execute("SELECT COUNT(*) FROM census_subprovincial").fetchone()[0]
    c2 = con.execute("SELECT COUNT(*) FROM census_farm_types").fetchone()[0]
    return c1, c2


def _load_price_indices(con: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    fppi_csv = RAW_DIR / "32100098.csv"
    fipi_csv = RAW_DIR / "18100258.csv"

    con.execute("DROP TABLE IF EXISTS fppi_monthly")
    con.execute(
        f"""
        CREATE TABLE fppi_monthly AS
        SELECT
            r."REF_DATE" AS ref_date,
            TRY_CAST(SUBSTRING(r."REF_DATE", 1, 4) AS INTEGER) AS year,
            TRY_CAST(SUBSTRING(r."REF_DATE", 6, 2) AS INTEGER) AS month,
            COALESCE(g.geo_code, r."GEO") AS geo_code,
            r."GEO" AS geo_name,
            {_strip_code('r."Commodity groups"')} AS commodity_group,
            TRY_CAST(r."VALUE" AS DOUBLE) AS index_value,
            r."STATUS" AS status
        FROM {_csv_src(fppi_csv)} r
        LEFT JOIN dim_geo g ON r."GEO" = g.geo_name
        WHERE TRY_CAST(r."VALUE" AS DOUBLE) IS NOT NULL
        """
    )

    con.execute("DROP TABLE IF EXISTS fipi_quarterly")
    con.execute(
        f"""
        CREATE TABLE fipi_quarterly AS
        SELECT
            r."REF_DATE" AS ref_date,
            TRY_CAST(SUBSTRING(r."REF_DATE", 1, 4) AS INTEGER) AS year,
            CASE SUBSTRING(r."REF_DATE", 6, 2)
                WHEN '01' THEN 1 WHEN '04' THEN 2 WHEN '07' THEN 3 WHEN '10' THEN 4
            END AS quarter,
            COALESCE(g.geo_code, r."GEO") AS geo_code,
            r."GEO" AS geo_name,
            r."Price index" AS input_group,
            TRY_CAST(r."VALUE" AS DOUBLE) AS index_value,
            r."STATUS" AS status
        FROM {_csv_src(fipi_csv)} r
        LEFT JOIN dim_geo g ON r."GEO" = g.geo_name
        WHERE TRY_CAST(r."VALUE" AS DOUBLE) IS NOT NULL
        """
    )
    return (
        con.execute("SELECT COUNT(*) FROM fppi_monthly").fetchone()[0],
        con.execute("SELECT COUNT(*) FROM fipi_quarterly").fetchone()[0],
    )


def _load_omafa_county_fcr(con: duckdb.DuckDBPyConnection) -> int:
    """Parse OMAFA Ontario farm cash receipts by county and commodity (.xlsx)."""
    xlsx_path = RAW_DIR / "omafa_county_fcr.xlsx"
    con.execute("DROP TABLE IF EXISTS omafa_ontario_county_fcr")
    con.execute(
        """
        CREATE TABLE omafa_ontario_county_fcr (
            year INTEGER,
            row_type VARCHAR,
            region VARCHAR,
            county VARCHAR,
            commodity VARCHAR,
            category VARCHAR,
            value_nominal DOUBLE,
            value_real DOUBLE,
            status VARCHAR
        )
        """
    )
    if not xlsx_path.exists():
        return 0

    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    records: list[tuple] = []

    year_sheets = [s for s in wb.sheetnames if re.search(r"20\d{2}", s)]
    for sname in year_sheets:
        m = re.search(r"(20\d{2})", sname)
        if not m:
            continue
        yr = int(m.group(1))
        ws = wb[sname]
        rows = list(ws.iter_rows(values_only=True))

        header_idx = None
        unit_mult = 1_000_000.0  # Default $ Million; verify from title row
        for idx, r in enumerate(rows[:10]):
            joined = " ".join(str(c) for c in r if c is not None).lower()
            if "million" in joined:
                unit_mult = 1_000_000.0
            elif "thousand" in joined or "$000" in joined:
                unit_mult = 1_000.0
            if r and r[0] is not None and str(r[0]).strip().lower() in ("county", "county/district", "census division"):
                header_idx = idx
                break
        if header_idx is None:
            continue

        headers = [str(c).strip() if c is not None else "" for c in rows[header_idx]]
        # In OMAFA sheets, counties appear in blocks followed by "<Region Name> Region" subtotal row
        pending_block: list[tuple[str, tuple]] = []

        def flush_block(region_label: str) -> None:
            for county_name, row_vals in pending_block:
                _append_row("county", region_label, county_name, row_vals)
            pending_block.clear()

        def _append_row(row_type: str, region_label: str, county_name: str, row_vals: tuple) -> None:
            for col_i in range(1, min(len(headers), len(row_vals))):
                comm = headers[col_i]
                if not comm or comm.lower().startswith("unnamed"):
                    continue
                raw_val = row_vals[col_i]
                val = None
                status = None
                if isinstance(raw_val, (int, float)):
                    val = float(raw_val) * unit_mult
                elif isinstance(raw_val, str):
                    cleaned = raw_val.strip().replace(",", "")
                    if cleaned in ("x", "X", "..", "...", "F", "-", ""):
                        status = cleaned or None
                    else:
                        try:
                            val = float(cleaned) * unit_mult
                        except ValueError:
                            status = cleaned
                if val is None and status is None:
                    continue
                comm_clean = re.sub(r"\s+", " ", comm).strip()
                if comm_clean == "Other*":
                    comm_clean = "Other (Suppressed Residual)"
                elif comm_clean == "Field Veg":
                    comm_clean = "Field Vegetables"
                elif comm_clean == "Greenhouse Veg":
                    comm_clean = "Greenhouse Vegetables"
                elif comm_clean == "Steers and Slaughter Heifers":
                    comm_clean = "Cattle (Steers & Heifers)"
                elif comm_clean == "Program Payment":
                    comm_clean = "Program Payments"

                low = comm_clean.lower()
                if "total farm cash" in low:
                    cat = "Total"
                elif "program payment" in low or "direct" in low:
                    cat = "Direct Payments"
                elif "other (suppressed" in low or "other crops and livestock" in low:
                    cat = "Other / Residual"
                elif any(
                    k in low
                    for k in (
                        "cattle",
                        "steer",
                        "calves",
                        "hog",
                        "dairy",
                        "milk",
                        "chicken",
                        "turkey",
                        "egg",
                        "sheep",
                        "lamb",
                        "honey",
                        "fur",
                    )
                ):
                    cat = "Livestock"
                else:
                    cat = "Crops"
                records.append((yr, row_type, region_label, county_name, comm_clean, cat, val, status))

        for r in rows[header_idx + 1 :]:
            if not r or r[0] is None:
                continue
            first = str(r[0]).strip()
            low_first = first.lower()
            if (
                not first
                or low_first.startswith("*")
                or low_first.startswith("reference")
                or low_first.startswith("source")
                or low_first.startswith("note")
                or re.match(r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", low_first)
            ):
                continue

            if low_first == "province" or low_first == "ontario":
                if pending_block:
                    flush_block("Ontario")
                _append_row("province", "Ontario", "Ontario (Total)", r)
            elif "ontario region" in low_first or low_first.endswith(" region"):
                reg_clean = first.replace(" Region", "").strip()
                flush_block(reg_clean)
                _append_row("region", reg_clean, first, r)
            else:
                pending_block.append((first, r))

        if pending_block:
            flush_block("Ontario")

    wb.close()
    if not records:
        return 0

    df = pd.DataFrame(
        records,
        columns=["year", "row_type", "region", "county", "commodity", "category", "value_nominal", "status"],
    )
    con.register("_omafa_df", df)
    con.execute(
        """
        INSERT INTO omafa_ontario_county_fcr
        SELECT
            o.year,
            o.row_type,
            o.region,
            o.county,
            o.commodity,
            o.category,
            o.value_nominal,
            o.value_nominal * c.deflator_to_base AS value_real,
            o.status
        FROM _omafa_df o
        LEFT JOIN cpi_annual c ON o.year = c.year
        """
    )
    con.unregister("_omafa_df")
    return con.execute("SELECT COUNT(*) FROM omafa_ontario_county_fcr").fetchone()[0]


def _load_omafa_livestock_budgets(con: duckdb.DuckDBPyConnection) -> int:
    """Parse official OMAFA Calf-to-Finish Beef & Accelerated Ewe Flock Excel calculators."""
    con.execute("DROP TABLE IF EXISTS omafa_livestock_budgets")
    con.execute(
        """
        CREATE TABLE omafa_livestock_budgets (
            budget_key VARCHAR,
            label VARCHAR,
            unit_basis VARCHAR,
            revision VARCHAR,
            section VARCHAR,
            item VARCHAR,
            amount_per_unit DOUBLE,
            detail VARCHAR,
            sort_order INTEGER
        )
        """
    )
    rows_out: list[tuple[str, str, str, str, str, str, float, str, int]] = []
    idx = 0

    def add(bkey: str, lbl: str, unit: str, rev: str, sec: str, item: str, val: Any, det: str = "") -> None:
        nonlocal idx
        if isinstance(val, (int, float)):
            rows_out.append((bkey, lbl, unit, rev, sec, item, round(float(val), 4), det, idx))
            idx += 1

    # 1. Calf to Finish Beef Feedlot (omafa_calf_finish.xlsx)
    calf_path = RAW_DIR / "omafa_calf_finish.xlsx"
    if calf_path.exists():
        wb = openpyxl.load_workbook(calf_path, data_only=True, read_only=True)
        ws = wb["Calf_Finish"] if "Calf_Finish" in wb.sheetnames else wb[wb.sheetnames[0]]
        raw_rows = list(ws.iter_rows(values_only=True))
        wb.close()
        rev = "Revised: 2025"
        for r in raw_rows[:5]:
            for c in r:
                if c and "revised" in str(c).lower():
                    rev = str(c).strip()
        bk, bl, bu = "omafa_beef_calf_finish", "OMAFA Ontario Feedlot — Calf to Finish", "$/head"
        for r in raw_rows[:45]:
            c0 = str(r[0]).strip() if len(r) > 0 and r[0] is not None else ""
            c3 = str(r[3]).strip() if len(r) > 3 and r[3] is not None else ""
            v1 = r[1] if len(r) > 1 else None
            v4 = r[4] if len(r) > 4 else None
            if c0 == "Sale Weight (lbs)":
                add(bk, bl, bu, rev, "Assumptions", "Sale Weight (lbs)", v1, "Finished steer/heifer")
            elif c0 == "Purchase Weight (lbs)":
                add(bk, bl, bu, rev, "Assumptions", "Purchase Weight (lbs)", v1, "Feeder calf")
            elif c0 == "Days on Feed":
                add(bk, bl, bu, rev, "Assumptions", "Days on Feed", v1, "Feeding cycle")
            elif c0 == "Interest Rate %":
                add(bk, bl, bu, rev, "Assumptions", "Base Interest Rate (%)", v1, "OMAFA worksheet rate")
            elif c0 == "Sale Price ($/lb)":
                add(bk, bl, bu, rev, "Assumptions", "Expected Sale Price ($/lb)", v1, "Live weight")
            elif c0 == "Purchase Price ($/lb)":
                add(bk, bl, bu, rev, "Assumptions", "Expected Purchase Price ($/lb)", v1, "Feeder calf")
            if c3 == "Sale Value":
                add(bk, bl, bu, rev, "Revenue", "Gross Sale Value", v4, "1,500 lb finished animal")
            elif c3 == "Purchase Value":
                add(bk, bl, bu, rev, "Variable Costs", "Feeder Calf Purchase", v4, "560 lb feeder calf")
            elif c3 == "Death Loss Value":
                add(bk, bl, bu, rev, "Variable Costs", "Death Loss Allowance", v4, "1% mortality allowance")
            elif c3 == "Feed":
                add(bk, bl, bu, rev, "Variable Costs", "Feed (Corn, Hay, Silage, Supplement)", v4, "Total ration cost")
            elif c3 == "Health & Vet. Expenses ($/hd)":
                add(bk, bl, bu, rev, "Variable Costs", "Health & Veterinary", v4, "Vaccines, vet, meds")
            elif c3 == "Marketing/Trucking ($/hd)":
                add(bk, bl, bu, rev, "Variable Costs", "Marketing & Trucking", v4, "Hauling & commission")
            elif c3 == "Yardage":
                add(bk, bl, bu, rev, "Fixed Costs", "Yardage (Utilities, Repairs, Labour, Depr.)", v4, "$0.50/hd/day x 313 days")
            elif c3 == "Interest":
                add(bk, bl, bu, rev, "Variable Costs", "Operating & Feeder Interest", v4, "Short-term financing")
            elif c3 == "Expected Cost of Gain":
                add(bk, bl, bu, rev, "Summary", "Expected Cost of Gain", v4, "Excl. feeder purchase & death loss")
            elif c3 == "Net Return":
                add(bk, bl, bu, rev, "Summary", "Expected Net Return", v4, "Sale value - all costs")

    # 2. Accelerated Ewe Flock (omafa_acceleweflock.xlsx)
    sheep_path = RAW_DIR / "omafa_acceleweflock.xlsx"
    if sheep_path.exists():
        wb = openpyxl.load_workbook(sheep_path, data_only=True, read_only=True)
        ws = wb["SHEEPF"] if "SHEEPF" in wb.sheetnames else wb[wb.sheetnames[0]]
        raw_rows = list(ws.iter_rows(values_only=True))
        wb.close()
        rev = "Revised: 2024"
        for r in raw_rows[:5]:
            for c in r:
                if c and "revised: 20" in str(c).lower():
                    rev = str(c).strip()
        bk, bl, bu = "omafa_sheep_ewe_flock", "OMAFA Ontario Accelerated Ewe Flock (400 Ewes)", "$/ewe"
        for r in raw_rows[:255]:
            c0 = str(r[0]).strip() if len(r) > 0 and r[0] is not None else ""
            v7 = r[7] if len(r) > 7 else None
            v3 = r[3] if len(r) > 3 else None
            v4 = r[4] if len(r) > 4 else None
            if c0 == "Number of Breeding Ewes":
                add(bk, bl, bu, rev, "Assumptions", "Default Flock Size (Ewes)", v4, "Breeding ewes")
            elif c0 == "Expected Total Revenue":
                add(bk, bl, bu, rev, "Revenue", "Expected Gross Revenue", v7, "Lamb, cull & wool sales")
            elif c0 == "Total Feed Costs":
                add(bk, bl, bu, rev, "Variable Costs", "Feed & Bedding", v7, "Lambs, ewes, rams & straw")
            elif c0 == "Total Animal Health Program Costs":
                add(bk, bl, bu, rev, "Variable Costs", "Animal Health & Vet", v7, "Vaccines, dewormer, vet")
            elif c0 == "Ram Purchase":
                add(bk, bl, bu, rev, "Variable Costs", "Livestock Replacement (Rams)", v7, "Breeding ram replacement")
            elif c0 == "Hired Labour":
                add(bk, bl, bu, rev, "Variable Costs", "Hired Labour", v7, "Flock labour")
            elif c0 == "Breeding":
                add(bk, bl, bu, rev, "Variable Costs", "Breeding Supplies", v7, "CIDR & hormone")
            elif c0 == "Utilities":
                add(bk, bl, bu, rev, "Variable Costs", "Utilities & Energy", v7, "Barn hydro & water")
            elif c0 == "Livestock Supplies":
                add(bk, bl, bu, rev, "Variable Costs", "Livestock Supplies", v7, "Barn & lambing supplies")
            elif c0 == "Custom Work/equipment rental":
                add(bk, bl, bu, rev, "Variable Costs", "Custom Work & Equipment Rental", v7, "Custom shearing/handling")
            elif c0 == "Guardian dogs":
                add(bk, bl, bu, rev, "Variable Costs", "Predation Control (Guardian Dogs)", v7, "Flock protection")
            elif c0 == "Marketing":
                add(bk, bl, bu, rev, "Variable Costs", "Marketing Fees", v7, "Sales commission")
            elif c0 == "Transportation":
                add(bk, bl, bu, rev, "Variable Costs", "Transportation & Hauling", v7, "Livestock hauling")
            elif c0 == "OSF checkoff":
                add(bk, bl, bu, rev, "Variable Costs", "Check-Off & Levy", v7, "Ontario Sheep Farmers")
            elif c0 == "Flock Identification":
                add(bk, bl, bu, rev, "Variable Costs", "Flock ID Tags", v7, "National ID tags")
            elif c0 == "Fuel":
                add(bk, bl, bu, rev, "Variable Costs", "Machinery Fuel", v7, "Diesel & gas")
            elif c0.startswith("Machinery Repair"):
                add(bk, bl, bu, rev, "Variable Costs", "Machinery Repairs", v7, "Equipment maintenance")
            elif c0.startswith("Building and Fence Repair"):
                add(bk, bl, bu, rev, "Variable Costs", "Building & Fence Repairs", v7, "Facility maintenance")
            elif c0 == "General Variable Costs":
                add(bk, bl, bu, rev, "Variable Costs", "General Variable Costs", v7, "Miscellaneous")
            elif c0 == "Operating Capital":
                add(bk, bl, bu, rev, "Variable Costs", "Operating Interest", v7, "Short-term operating credit")
                if isinstance(r[2] if len(r) > 2 else None, (int, float)):
                    add(bk, bl, bu, rev, "Assumptions", "Base Interest Rate (%)", r[2], "OMAFA worksheet rate")
            elif c0 == "Total Variable Costs":
                add(bk, bl, bu, rev, "Summary", "Total Variable Costs", v7, "Per ewe")
            elif c0 == "Depreciation":
                add(bk, bl, bu, rev, "Fixed Costs", "Depreciation", v7, "Buildings & machinery")
            elif c0 == "Interest on investment":
                add(bk, bl, bu, rev, "Fixed Costs", "Interest on Term Investment", v7, "Capital financing")
            elif c0 == "Insurance":
                add(bk, bl, bu, rev, "Fixed Costs", "Property & Liability Insurance", v7, "Barn & flock")
            elif c0 == "Total Fixed Costs":
                add(bk, bl, bu, rev, "Summary", "Total Fixed Costs", v7, "Per ewe")
            elif c0 == "Expected Net Revenue":
                add(bk, bl, bu, rev, "Summary", "Expected Net Return", v3, "Revenue - Variable - Fixed")

    if rows_out:
        con.executemany("INSERT INTO omafa_livestock_budgets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_out)
    return len(rows_out)


def _load_macro_and_trade_tables(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Load Phase 2 macro rates, StatCan trade/wage slices, Pink Sheet, futures, and curated tariff seeds."""
    macro_dir = RAW_DIR / "macro"
    seed_dir = DATA_DIR / "seed"
    out: dict[str, int] = {}

    # 1. Bank of Canada Valet rates
    con.execute("DROP TABLE IF EXISTS macro_rates_boc")
    con.execute(
        """
        CREATE TABLE macro_rates_boc (
            series_id VARCHAR,
            label VARCHAR,
            unit VARCHAR,
            obs_date VARCHAR,
            year INTEGER,
            month INTEGER,
            value DOUBLE
        )
        """
    )
    boc_path = macro_dir / "boc_rates.json"
    if boc_path.exists():
        recs = json.loads(boc_path.read_text(encoding="utf-8")).get("records", [])
        if recs:
            df = pd.DataFrame(recs)[["series_id", "label", "unit", "obs_date", "year", "month", "value"]]
            con.register("_tmp_boc", df)
            con.execute("INSERT INTO macro_rates_boc SELECT * FROM _tmp_boc")
            con.unregister("_tmp_boc")
    out["macro_rates_boc"] = con.execute("SELECT COUNT(*) FROM macro_rates_boc").fetchone()[0]

    # 1b. Bank of Canada GoC Term Premia (FVI_FINANCIAL_MARKETS_TP_GOC) & Oct 2026 MPR CPI
    con.execute("DROP TABLE IF EXISTS boc_term_premia")
    con.execute(
        """
        CREATE TABLE boc_term_premia (
            obs_date VARCHAR,
            year INTEGER,
            month INTEGER,
            tp_5y_acm DOUBLE,
            tp_10y_acm DOUBLE,
            tp_5y_sr DOUBLE,
            tp_10y_sr DOUBLE
        )
        """
    )
    con.execute("DROP TABLE IF EXISTS boc_mpr_cpi")
    con.execute(
        """
        CREATE TABLE boc_mpr_cpi (
            mpr_vintage VARCHAR,
            year INTEGER,
            cpi_yoy_pct DOUBLE
        )
        """
    )
    if boc_path.exists():
        boc_json = json.loads(boc_path.read_text(encoding="utf-8"))
        tp_recs = boc_json.get("term_premia_records", [])
        if tp_recs:
            df_tp = pd.DataFrame(tp_recs)[["obs_date", "year", "month", "tp_5y_acm", "tp_10y_acm", "tp_5y_sr", "tp_10y_sr"]]
            con.register("_tmp_tp", df_tp)
            con.execute("INSERT INTO boc_term_premia SELECT * FROM _tmp_tp")
            con.unregister("_tmp_tp")
        mpr_recs = boc_json.get("mpr_cpi_records", [])
        if mpr_recs:
            df_mpr = pd.DataFrame(mpr_recs)[["mpr_vintage", "year", "cpi_yoy_pct"]]
            con.register("_tmp_mpr", df_mpr)
            con.execute("INSERT INTO boc_mpr_cpi SELECT * FROM _tmp_mpr")
            con.unregister("_tmp_mpr")
    out["boc_term_premia"] = con.execute("SELECT COUNT(*) FROM boc_term_premia").fetchone()[0]
    out["boc_mpr_cpi"] = con.execute("SELECT COUNT(*) FROM boc_mpr_cpi").fetchone()[0]

    # 2. StatCan Trade (12-10-0099-01, 12-10-0175-01) & LFS Hourly Wages (14-10-0063-01)
    con.execute("DROP TABLE IF EXISTS trade_us_hs_provincial")
    con.execute(
        """
        CREATE TABLE trade_us_hs_provincial (
            ref_date VARCHAR,
            year INTEGER,
            month INTEGER,
            geo_code VARCHAR,
            trade_flow VARCHAR,
            hs_section VARCHAR,
            hs_label VARCHAR,
            value_cad DOUBLE
        )
        """
    )
    con.execute("DROP TABLE IF EXISTS trade_partner_napcs")
    con.execute(
        """
        CREATE TABLE trade_partner_napcs (
            ref_date VARCHAR,
            year INTEGER,
            month INTEGER,
            geo_code VARCHAR,
            trade_flow VARCHAR,
            napcs_group VARCHAR,
            partner VARCHAR,
            value_cad DOUBLE
        )
        """
    )
    con.execute("DROP TABLE IF EXISTS lfs_hourly_wages")
    con.execute(
        """
        CREATE TABLE lfs_hourly_wages (
            ref_date VARCHAR,
            year INTEGER,
            month INTEGER,
            geo_code VARCHAR,
            industry VARCHAR,
            hourly_wage_cad DOUBLE
        )
        """
    )
    tw_path = macro_dir / "statcan_trade_wages.json"
    if tw_path.exists():
        tw = json.loads(tw_path.read_text(encoding="utf-8"))
        for tbl, cols in [
            ("trade_us_hs_provincial", ["ref_date", "year", "month", "geo_code", "trade_flow", "hs_section", "hs_label", "value_cad"]),
            ("trade_partner_napcs", ["ref_date", "year", "month", "geo_code", "trade_flow", "napcs_group", "partner", "value_cad"]),
            ("lfs_hourly_wages", ["ref_date", "year", "month", "geo_code", "industry", "hourly_wage_cad"]),
        ]:
            recs = tw.get(tbl, [])
            if recs:
                df = pd.DataFrame(recs)[cols]
                con.register("_tmp_tw", df)
                con.execute(f"INSERT INTO {tbl} SELECT * FROM _tmp_tw")
                con.unregister("_tmp_tw")
    out["trade_us_hs_provincial"] = con.execute("SELECT COUNT(*) FROM trade_us_hs_provincial").fetchone()[0]
    out["trade_partner_napcs"] = con.execute("SELECT COUNT(*) FROM trade_partner_napcs").fetchone()[0]
    out["lfs_hourly_wages"] = con.execute("SELECT COUNT(*) FROM lfs_hourly_wages").fetchone()[0]

    # 3. World Bank Pink Sheet fertilizer & energy benchmarks
    con.execute("DROP TABLE IF EXISTS world_bank_fertilizer")
    con.execute(
        """
        CREATE TABLE world_bank_fertilizer (
            ref_date VARCHAR,
            year INTEGER,
            month INTEGER,
            commodity VARCHAR,
            unit VARCHAR,
            price_usd DOUBLE
        )
        """
    )
    wb_path = macro_dir / "world_bank_pink_sheet.json"
    if wb_path.exists():
        recs = json.loads(wb_path.read_text(encoding="utf-8")).get("records", [])
        if recs:
            df = pd.DataFrame(recs)[["ref_date", "year", "month", "commodity", "unit", "price_usd"]]
            con.register("_tmp_wb", df)
            con.execute("INSERT INTO world_bank_fertilizer SELECT * FROM _tmp_wb")
            con.unregister("_tmp_wb")
    out["world_bank_fertilizer"] = con.execute("SELECT COUNT(*) FROM world_bank_fertilizer").fetchone()[0]

    # 4. Optional Yahoo Finance CBOT/CME/NYMEX futures (USX cents already corrected to USD)
    con.execute("DROP TABLE IF EXISTS market_futures")
    con.execute(
        """
        CREATE TABLE market_futures (
            symbol VARCHAR,
            name VARCHAR,
            contract_group VARCHAR,
            exchange VARCHAR,
            raw_currency VARCHAR,
            unit_divisor_applied DOUBLE,
            unit VARCHAR,
            price_usd DOUBLE,
            pct_change_1m DOUBLE,
            pct_change_1y DOUBLE,
            as_of_date VARCHAR,
            impact_note VARCHAR
        )
        """
    )
    fut_path = macro_dir / "market_futures.json"
    if fut_path.exists():
        recs = json.loads(fut_path.read_text(encoding="utf-8")).get("records", [])
        if recs:
            cols = [
                "symbol", "name", "contract_group", "exchange", "raw_currency",
                "unit_divisor_applied", "unit", "price_usd", "pct_change_1m",
                "pct_change_1y", "as_of_date", "impact_note",
            ]
            df = pd.DataFrame(recs)[cols]
            con.register("_tmp_fut", df)
            con.execute("INSERT INTO market_futures SELECT * FROM _tmp_fut")
            con.unregister("_tmp_fut")
    out["market_futures"] = con.execute("SELECT COUNT(*) FROM market_futures").fetchone()[0]

    # 5. Self-contained Statutory Tariff & MFN Seed Tables (data/seed/*.json)
    for seed_file, tbl_name in [
        ("us_section338_tariffs.json", "tariff_us_section338"),
        ("canada_counter_tariffs.json", "tariff_canada_counter"),
        ("preferential_tariffs.json", "tariff_preferential"),
    ]:
        con.execute(f"DROP TABLE IF EXISTS {tbl_name}")
        sp = seed_dir / seed_file
        if sp.exists():
            recs = json.loads(sp.read_text(encoding="utf-8"))
            if recs:
                df = pd.DataFrame(recs)
                con.register("_tmp_seed", df)
                con.execute(f"CREATE TABLE {tbl_name} AS SELECT * FROM _tmp_seed")
                con.unregister("_tmp_seed")
                out[tbl_name] = len(recs)
                continue
        con.execute(f"CREATE TABLE {tbl_name} (placeholder VARCHAR)")
        out[tbl_name] = 0

    return out


def _load_census_ontario_cd_allocations(con: duckdb.DuckDBPyConnection) -> int:
    """Build 49-CD / 48-OMAFA-county disclosure-safe Goat (32-10-0373) & Grape (32-10-0315) shares."""
    con.execute("DROP TABLE IF EXISTS census_ontario_cd_allocations")
    con.execute(
        """
        CREATE TABLE census_ontario_cd_allocations (
            cduid VARCHAR PRIMARY KEY,
            car_uid VARCHAR,
            cd_name VARCHAR,
            is_omafa_county BOOLEAN,
            goat_status VARCHAR,
            goat_head_published DOUBLE,
            goat_farms_all DOUBLE,
            goat_naics_112420_farms DOUBLE,
            goat_head_allocated_naics DOUBLE,
            goat_share_naics_car DOUBLE,
            grape_status VARCHAR,
            grape_acres_published DOUBLE,
            grape_farms_all DOUBLE,
            grape_acres_allocated_car DOUBLE,
            grape_share_car DOUBLE
        )
        """
    )
    goats_csv = RAW_DIR / "32100373.csv"
    grapes_csv = RAW_DIR / "32100315.csv"
    if not goats_csv.exists() or not grapes_csv.exists():
        return 0

    # 1. Extract Ontario PR, 5 CARs, and 49 CDs for Goats (32-10-0373-01)
    g_rows = con.execute(
        f"""
        SELECT
            "DGUID", "GEO", "Unit of measure",
            TRY_CAST("VALUE" AS DOUBLE) AS val,
            COALESCE("STATUS", '') AS status
        FROM {_csv_src(goats_csv)}
        WHERE "Other livestock" = 'Goats'
          AND "Unit of measure" IN ('Number of animals', 'Number of farms reporting')
          AND ("DGUID" = '2021A000235' OR "DGUID" LIKE '2021S050135%' OR "DGUID" LIKE '2021A000335%')
        """
    ).fetchall()

    goat_car_tot: dict[str, float] = {}
    goat_cd: dict[str, dict[str, Any]] = {}
    for dguid, geo, uom, val, status in g_rows:
        if dguid.startswith("2021S050135"):
            car = dguid[-4:]
            if uom == "Number of animals" and val is not None:
                goat_car_tot[car] = float(val)
        elif dguid.startswith("2021A000335"):
            cduid = dguid[-4:]
            m = re.search(r"\[CD(\d{4})", geo)
            car = m.group(1) if m else ""
            rec = goat_cd.setdefault(
                cduid,
                {"cduid": cduid, "car_uid": car, "cd_name": geo.split(",")[0].strip(), "head": None, "farms": 0.0, "status": ""},
            )
            if uom == "Number of animals":
                rec["head"] = float(val) if val is not None else None
                rec["status"] = status or ("PUB" if val is not None else "F")
            elif uom == "Number of farms reporting" and val is not None:
                rec["farms"] = float(val)

    # Pull exact NAICS 112420 Goat farming counts from census_farm_types (0/49 suppressed, 364 commercial farms)
    naics_rows = con.execute(
        """
        SELECT boundary_uid, COALESCE(farm_count, 0.0)
        FROM census_farm_types
        WHERE geo_level = 'CD' AND LEFT(boundary_uid, 2) = '35'
          AND farm_type_clean = 'Goat farming'
        """
    ).fetchall()
    naics_map = {str(u): float(v) for u, v in naics_rows}

    # CAR-to-CD residual allocation for suppressed Goats CDs weighted by NAICS 112420
    for car, car_tot in goat_car_tot.items():
        cds_in_car = [r for r in goat_cd.values() if r["car_uid"] == car]
        pub_sum = sum(r["head"] for r in cds_in_car if r["head"] is not None)
        resid = max(0.0, car_tot - pub_sum)
        sup_cds = [r for r in cds_in_car if r["head"] is None]
        w_naics_sum = sum(naics_map.get(r["cduid"], 0.0) for r in sup_cds)
        w_all_sum = sum(r["farms"] for r in sup_cds)
        for r in cds_in_car:
            if r["head"] is not None:
                r["alloc_head"] = r["head"]
            elif w_naics_sum > 0:
                r["alloc_head"] = resid * (naics_map.get(r["cduid"], 0.0) / w_naics_sum)
            elif w_all_sum > 0:
                r["alloc_head"] = resid * (r["farms"] / w_all_sum)
            else:
                r["alloc_head"] = 0.0

    # 2. Extract Ontario PR, 5 CARs, and 49 CDs for Grapes (32-10-0315-01)
    gr_rows = con.execute(
        f"""
        SELECT
            "DGUID", "GEO", "Unit of measure",
            TRY_CAST("VALUE" AS DOUBLE) AS val,
            COALESCE("STATUS", '') AS status
        FROM {_csv_src(grapes_csv)}
        WHERE "Fruits" = 'Grapes'
          AND "Unit of measure" IN ('Acres', 'Number of farms reporting')
          AND ("DGUID" = '2021A000235' OR "DGUID" LIKE '2021S050135%' OR "DGUID" LIKE '2021A000335%')
        """
    ).fetchall()

    grape_pr_tot = 0.0
    grape_car_tot: dict[str, float | None] = {}
    grape_cd: dict[str, dict[str, Any]] = {}
    for dguid, geo, uom, val, status in gr_rows:
        if dguid == "2021A000235" and uom == "Acres" and val is not None:
            grape_pr_tot = float(val)
        elif dguid.startswith("2021S050135") and uom == "Acres":
            grape_car_tot[dguid[-4:]] = float(val) if val is not None else None
        elif dguid.startswith("2021A000335"):
            cduid = dguid[-4:]
            m = re.search(r"\[CD(\d{4})", geo)
            car = m.group(1) if m else ""
            rec = grape_cd.setdefault(
                cduid,
                {"cduid": cduid, "car_uid": car, "cd_name": geo.split(",")[0].strip(), "acres": None, "farms": 0.0, "status": ""},
            )
            if uom == "Acres":
                rec["acres"] = float(val) if val is not None else None
                rec["status"] = status or ("PUB" if val is not None else "F")
            elif uom == "Number of farms reporting" and val is not None:
                rec["farms"] = float(val)

    # Published CAR residuals first, then combined suppressed CAR residual (CARs 3502 + 3505)
    pub_car_sum = 0.0
    sup_car_cds: list[dict[str, Any]] = []
    for car, ctot in grape_car_tot.items():
        cds_in_car = [r for r in grape_cd.values() if r["car_uid"] == car]
        if ctot is not None:
            pub_car_sum += ctot
            pub_cd_sum = sum(r["acres"] for r in cds_in_car if r["acres"] is not None)
            resid = max(0.0, ctot - pub_cd_sum)
            sup_cds = [r for r in cds_in_car if r["acres"] is None]
            wf = sum(r["farms"] for r in sup_cds)
            for r in cds_in_car:
                if r["acres"] is not None:
                    r["alloc_acres"] = r["acres"]
                else:
                    r["alloc_acres"] = resid * (r["farms"] / wf) if wf > 0 else 0.0
        else:
            sup_car_cds.extend(cds_in_car)

    if sup_car_cds:
        pub_in_sup = sum(r["acres"] for r in sup_car_cds if r["acres"] is not None)
        comb_resid = max(0.0, grape_pr_tot - pub_car_sum - pub_in_sup)
        sup_only = [r for r in sup_car_cds if r["acres"] is None]
        wf_comb = sum(r["farms"] for r in sup_only)
        for r in sup_car_cds:
            if r["acres"] is not None:
                r["alloc_acres"] = r["acres"]
            else:
                r["alloc_acres"] = comb_resid * (r["farms"] / wf_comb) if wf_comb > 0 else 0.0

    # Normalize shares strictly across the 48 OMAFA counties (exclude Toronto 3520, which has 0 commercial goat farms)
    tot_goat_48 = sum(r.get("alloc_head", 0.0) for cid, r in goat_cd.items() if cid != "3520")
    tot_grape_48 = sum(r.get("alloc_acres", 0.0) for cid, r in grape_cd.items() if cid != "3520")

    rows_ins = []
    for cduid in sorted(set(goat_cd.keys()) | set(grape_cd.keys())):
        g = goat_cd.get(cduid, {})
        gr = grape_cd.get(cduid, {})
        is_omafa = cduid != "3520"
        g_alloc = float(g.get("alloc_head", 0.0))
        gr_alloc = float(gr.get("alloc_acres", 0.0))
        rows_ins.append(
            (
                cduid,
                g.get("car_uid") or gr.get("car_uid") or "",
                g.get("cd_name") or gr.get("cd_name") or cduid,
                is_omafa,
                g.get("status", ""),
                g.get("head"),
                float(g.get("farms", 0.0)),
                float(naics_map.get(cduid, 0.0)),
                round(g_alloc, 2),
                round((g_alloc / tot_goat_48) if (is_omafa and tot_goat_48 > 0) else 0.0, 6),
                gr.get("status", ""),
                gr.get("acres"),
                float(gr.get("farms", 0.0)),
                round(gr_alloc, 2),
                round((gr_alloc / tot_grape_48) if (is_omafa and tot_grape_48 > 0) else 0.0, 6),
            )
        )
    con.executemany(
        "INSERT INTO census_ontario_cd_allocations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows_ins,
    )
    return len(rows_ins)


def _load_productivity_anchors(con: duckdb.DuckDBPyConnection) -> int:
    """Load StatCan 36-10-0217-01 (KLEMS) & 36-10-0480-01 (Provincial Ag Productivity 1997–2024)."""
    con.execute("DROP TABLE IF EXISTS ag_productivity_anchors")
    con.execute(
        """
        CREATE TABLE ag_productivity_anchors (
            source_table VARCHAR,
            geo_code VARCHAR,
            year INTEGER,
            metric VARCHAR,
            value DOUBLE
        )
        """
    )
    klems_csv = RAW_DIR / "36100217.csv"
    if klems_csv.exists():
        con.execute(
            f"""
            INSERT INTO ag_productivity_anchors
            SELECT
                '36-10-0217-01' AS source_table,
                'CA' AS geo_code,
                TRY_CAST("REF_DATE" AS INTEGER) AS year,
                "Multifactor productivity and related variables" AS metric,
                TRY_CAST("VALUE" AS DOUBLE) AS value
            FROM {_csv_src(klems_csv)}
            WHERE "North American Industry Classification System (NAICS)" = 'Crop and animal production'
              AND "Multifactor productivity and related variables" IN (
                  'Gross output',
                  'Real gross output',
                  'Real gross domestic product (GDP)',
                  'Multifactor productivity based on gross output',
                  'Cost of intermediate inputs',
                  'Intermediate inputs',
                  'Labour compensation',
                  'Hours worked'
              )
              AND TRY_CAST("VALUE" AS DOUBLE) IS NOT NULL
            """
        )

    prov_csv = RAW_DIR / "36100480.csv"
    if prov_csv.exists():
        con.execute(
            f"""
            INSERT INTO ag_productivity_anchors
            SELECT
                '36-10-0480-01' AS source_table,
                g.geo_code,
                TRY_CAST(p."REF_DATE" AS INTEGER) AS year,
                p."Labour productivity and related measures" AS metric,
                TRY_CAST(p."VALUE" AS DOUBLE) AS value
            FROM {_csv_src(prov_csv)} p
            JOIN dim_geo g ON p."GEO" = g.geo_name
            WHERE p."Industry" = 'Crop and animal production [BS11A]'
              AND p."Labour productivity and related measures" IN (
                  'Real value added',
                  'Nominal value added',
                  'Labour productivity'
              )
              AND TRY_CAST(p."VALUE" AS DOUBLE) IS NOT NULL
            """
        )
    return con.execute("SELECT COUNT(*) FROM ag_productivity_anchors").fetchone()[0]


def _load_cimt_trade_marts(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Ingest live StatCan CIMT 71-607-X2021004 HS-10 imports (Prompt 2) & HS-8 exports (Prompt 6)."""
    cimt_dir = RAW_DIR / "cimt"
    out: dict[str, int] = {}

    # 1. Prompt 2 + Track C: Dynamic Latest-2-Year CIMT HS-10 Bilateral U.S. Import Shares (CA + All 10 Provinces)
    con.execute("DROP TABLE IF EXISTS cimt_counter_tariff_imports")
    con.execute("DROP TABLE IF EXISTS cimt_counter_tariff_imports_by_prov")
    con.execute(
        """
        CREATE TABLE cimt_counter_tariff_imports (
            channel_group VARCHAR PRIMARY KEY,
            opex_line VARCHAR,
            remission_eligible BOOLEAN,
            statutory_rate_pct DOUBLE,
            ca_us_share DOUBLE,
            on_us_share DOUBLE,
            ca_world_avg_cad DOUBLE,
            ca_us_avg_cad DOUBLE,
            on_world_avg_cad DOUBLE,
            on_us_avg_cad DOUBLE,
            n_years INTEGER
        )
        """
    )
    con.execute(
        """
        CREATE TABLE cimt_counter_tariff_imports_by_prov (
            geo_code VARCHAR,
            channel_group VARCHAR,
            opex_line VARCHAR,
            remission_eligible BOOLEAN,
            statutory_rate_pct DOUBLE,
            us_share DOUBLE,
            world_avg_cad DOUBLE,
            us_avg_cad DOUBLE,
            n_years INTEGER,
            PRIMARY KEY (geo_code, channel_group)
        )
        """
    )
    all_imp_files = sorted(str(p).replace("\\", "/") for p in cimt_dir.rglob("ODPFN014_*12N.csv")) if cimt_dir.exists() else []
    imp_files = all_imp_files[-2:] if all_imp_files else []
    if imp_files:
        n_imp_yrs = max(1, len(imp_files))
        flist = ", ".join(f"'{f}'" for f in imp_files)
        tagged_cte = f"""
            WITH raw AS (
                SELECT
                    LPAD(TRIM("HS10"), 10, '0') AS hs10,
                    LEFT(LPAD(TRIM("HS10"), 10, '0'), 8) AS hs8,
                    LEFT(LPAD(TRIM("HS10"), 10, '0'), 4) AS hs4,
                    TRIM("Country/Pays") AS ctry,
                    TRIM("Province") AS prov,
                    TRY_CAST("Value/Valeur" AS DOUBLE) AS val
                FROM read_csv_auto([{flist}], all_varchar=TRUE)
                WHERE LEFT(LPAD(TRIM("HS10"), 10, '0'), 4) IN (
                    '8433','8413','8431','7315','7318','7320','8205','8467',
                    '7313','7314','7317','7308','4407','4412','8302','8544',
                    '4819','3923','7010','7217','8716','8704'
                )
            ),
            tagged AS (
                SELECT
                    CASE
                        WHEN hs8 = '84339000' AND hs10 != '8433900010' THEN 'Mach_SubA_8433.90_ag'
                        WHEN hs8 = '84139100' THEN 'Mach_SubA_8413.91'
                        WHEN hs8 IN ('84312000','84314100','84314200','84314900') THEN 'Mach_SubA_8431_attach'
                        WHEN hs4 IN ('7315','7318','7320') THEN 'Mach_SubB_steel_7315_18_20'
                        WHEN hs8 IN ('82055910','82055920','82055990','82057010','82057090','84672200','84672900','84678100','84678900') THEN 'Mach_SubB_tools'
                        WHEN hs4 IN ('7313','7314','7317','7308') THEN 'Bldg_steel_fencing'
                        WHEN hs8 LIKE '44071%' OR hs4 = '4412' THEN 'Bldg_lumber_plywood'
                        WHEN hs8 IN ('83021000','83024110','83024200','83024900','85444900') THEN 'Bldg_hardware_wiring'
                        WHEN hs8 IN ('48191000','48194000') THEN 'Cont_cartons_4819'
                        WHEN hs8 = '39232190' AND hs10 NOT IN ('3923219010','3923219020','3923219030') THEN 'Cont_pe_bags_3923.21.90_ag'
                        WHEN hs8 = '70109000' THEN 'Cont_glass_7010.90'
                        WHEN hs4 = '7217' THEN 'Cont_baling_wire_7217'
                        WHEN hs8 IN ('87163910','87163920','87163930','87163990') THEN 'CapEx_trailers_8716.39'
                        WHEN hs8 = '84332000' THEN 'CapEx_mowers_8433.20'
                        WHEN hs4 = '8704' THEN 'CapEx_trucks_8704'
                        ELSE NULL
                    END AS channel_group,
                    ctry, prov, val
                FROM raw
            )
        """
        con.execute(
            f"""
            INSERT INTO cimt_counter_tariff_imports
            {tagged_cte}
            SELECT
                channel_group,
                CASE
                    WHEN channel_group LIKE 'Mach_%' THEN 'Machinery Repairs'
                    WHEN channel_group LIKE 'Bldg_%' THEN 'Building & Fence Repairs'
                    WHEN channel_group LIKE 'Cont_%' THEN 'Twine, Wire & Containers'
                    ELSE 'Machinery CapEx (Depreciation)'
                END AS opex_line,
                CASE
                    WHEN channel_group IN ('Mach_SubA_8433.90_ag','Mach_SubA_8413.91','Mach_SubA_8431_attach','Cont_cartons_4819','Cont_pe_bags_3923.21.90_ag','Cont_glass_7010.90','CapEx_mowers_8433.20') THEN TRUE
                    ELSE FALSE
                END AS remission_eligible,
                CASE
                    WHEN channel_group IN ('Mach_SubA_8433.90_ag','Mach_SubA_8431_attach','CapEx_mowers_8433.20') THEN 15.0
                    WHEN channel_group IN ('Mach_SubA_8413.91','Bldg_hardware_wiring','CapEx_trailers_8716.39','CapEx_trucks_8704') THEN 25.0
                    WHEN channel_group = 'Mach_SubB_tools' THEN 30.0
                    WHEN channel_group = 'Bldg_lumber_plywood' THEN 37.5
                    ELSE 50.0
                END AS statutory_rate_pct,
                ROUND(SUM(CASE WHEN ctry = 'US' THEN val ELSE 0.0 END) / NULLIF(SUM(val), 0.0), 4) AS ca_us_share,
                ROUND(SUM(CASE WHEN prov = 'ON' AND ctry = 'US' THEN val ELSE 0.0 END) / NULLIF(SUM(CASE WHEN prov = 'ON' THEN val ELSE 0.0 END), 0.0), 4) AS on_us_share,
                ROUND(SUM(val) / {n_imp_yrs}, 2) AS ca_world_avg_cad,
                ROUND(SUM(CASE WHEN ctry = 'US' THEN val ELSE 0.0 END) / {n_imp_yrs}, 2) AS ca_us_avg_cad,
                ROUND(SUM(CASE WHEN prov = 'ON' THEN val ELSE 0.0 END) / {n_imp_yrs}, 2) AS on_world_avg_cad,
                ROUND(SUM(CASE WHEN prov = 'ON' AND ctry = 'US' THEN val ELSE 0.0 END) / {n_imp_yrs}, 2) AS on_us_avg_cad,
                {n_imp_yrs} AS n_years
            FROM tagged
            WHERE channel_group IS NOT NULL
            GROUP BY 1
            """
        )
        con.execute(
            f"""
            INSERT INTO cimt_counter_tariff_imports_by_prov
            {tagged_cte},
            geo_tagged AS (
                SELECT 'CA' AS geo_code, channel_group, ctry, val FROM tagged WHERE channel_group IS NOT NULL
                UNION ALL
                SELECT prov AS geo_code, channel_group, ctry, val FROM tagged
                WHERE channel_group IS NOT NULL
                  AND prov IN ('AB','BC','MB','NB','NL','NS','ON','PE','QC','SK')
            )
            SELECT
                geo_code,
                channel_group,
                CASE
                    WHEN channel_group LIKE 'Mach_%' THEN 'Machinery Repairs'
                    WHEN channel_group LIKE 'Bldg_%' THEN 'Building & Fence Repairs'
                    WHEN channel_group LIKE 'Cont_%' THEN 'Twine, Wire & Containers'
                    ELSE 'Machinery CapEx (Depreciation)'
                END AS opex_line,
                CASE
                    WHEN channel_group IN ('Mach_SubA_8433.90_ag','Mach_SubA_8413.91','Mach_SubA_8431_attach','Cont_cartons_4819','Cont_pe_bags_3923.21.90_ag','Cont_glass_7010.90','CapEx_mowers_8433.20') THEN TRUE
                    ELSE FALSE
                END AS remission_eligible,
                CASE
                    WHEN channel_group IN ('Mach_SubA_8433.90_ag','Mach_SubA_8431_attach','CapEx_mowers_8433.20') THEN 15.0
                    WHEN channel_group IN ('Mach_SubA_8413.91','Bldg_hardware_wiring','CapEx_trailers_8716.39','CapEx_trucks_8704') THEN 25.0
                    WHEN channel_group = 'Mach_SubB_tools' THEN 30.0
                    WHEN channel_group = 'Bldg_lumber_plywood' THEN 37.5
                    ELSE 50.0
                END AS statutory_rate_pct,
                ROUND(SUM(CASE WHEN ctry = 'US' THEN val ELSE 0.0 END) / NULLIF(SUM(val), 0.0), 4) AS us_share,
                ROUND(SUM(val) / {n_imp_yrs}, 2) AS world_avg_cad,
                ROUND(SUM(CASE WHEN ctry = 'US' THEN val ELSE 0.0 END) / {n_imp_yrs}, 2) AS us_avg_cad,
                {n_imp_yrs} AS n_years
            FROM geo_tagged
            GROUP BY 1, 2
            ORDER BY 1, 2
            """
        )
    out["cimt_counter_tariff_imports"] = con.execute("SELECT COUNT(*) FROM cimt_counter_tariff_imports").fetchone()[0]
    out["cimt_counter_tariff_imports_by_prov"] = con.execute("SELECT COUNT(*) FROM cimt_counter_tariff_imports_by_prov").fetchone()[0]

    # 2. Prompt 6: 10-Province + Canada × 20-Sector Farm-Gate Raw-Equivalent Bilateral Export Exposure (2023–2025)
    con.execute("DROP TABLE IF EXISTS mart_prov_commodity_exposure")
    con.execute(
        """
        CREATE TABLE mart_prov_commodity_exposure (
            geo_code VARCHAR,
            commodity_id VARCHAR,
            avg_fcr_cad DOUBLE,
            fcr_share_of_prov DOUBLE,
            avg_gross_world_cad DOUBLE,
            avg_farm_eq_world_cad DOUBLE,
            capped_export_intensity DOUBLE,
            us_share_calibrated DOUBLE,
            cn_share_structural DOUBLE,
            cn_share_realized DOUBLE,
            mx_share_farm_eq DOUBLE,
            us_share_raw_only DOUBLE,
            cn_share_raw_only DOUBLE,
            qa_status VARCHAR,
            PRIMARY KEY (geo_code, commodity_id)
        )
        """
    )
    all_exp_files = sorted(str(p).replace("\\", "/") for p in cimt_dir.rglob("ODPFN016_*12N.csv")) if cimt_dir.exists() else []
    exp_files = all_exp_files[-3:] if all_exp_files else []
    if not exp_files:
        out["mart_prov_commodity_exposure"] = 0
        return out

    # Complete verified Prompt 6 Table 1 HS-8 override & HS-6 crosswalk with farm-gate raw-equivalent deflators
    crosswalk_rows: list[tuple[str, int, str, str, float]] = [
        # --- HS-8 OVERRIDES (Greenhouse vs Field Veg, Cannabis vs Ginseng, Christmas Trees) ---
        ("06042010", 8, "floriculture_nursery", "RAW", 1.00),
        ("06042090", 8, "floriculture_nursery", "RAW", 1.00),
        ("07020011", 8, "greenhouse_vegetables", "RAW", 0.90),
        ("07020080", 8, "greenhouse_vegetables", "RAW", 0.90),
        ("07070010", 8, "greenhouse_vegetables", "RAW", 0.90),
        ("07096011", 8, "greenhouse_vegetables", "RAW", 0.90),
        ("07096019", 8, "greenhouse_vegetables", "RAW", 0.90),
        ("07020019", 8, "field_vegetables", "RAW", 1.00),
        ("07020090", 8, "field_vegetables", "RAW", 1.00),
        ("07070090", 8, "field_vegetables", "RAW", 1.00),
        ("07096091", 8, "field_vegetables", "RAW", 1.00),
        ("07096092", 8, "field_vegetables", "RAW", 1.00),
        ("07096093", 8, "field_vegetables", "RAW", 1.00),
        ("07096099", 8, "field_vegetables", "RAW", 1.00),
        ("12119010", 8, "cannabis", "RAW", 1.00),
        ("12119090", 8, "other_crops", "RAW", 1.00),
        # --- HS-6 MAPPINGS ---
        # 1. Floriculture, Nursery & Sod
        ("060110", 6, "floriculture_nursery", "RAW", 1.00),
        ("060120", 6, "floriculture_nursery", "RAW", 1.00),
        ("060210", 6, "floriculture_nursery", "RAW", 1.00),
        ("060220", 6, "floriculture_nursery", "RAW", 1.00),
        ("060230", 6, "floriculture_nursery", "RAW", 1.00),
        ("060240", 6, "floriculture_nursery", "RAW", 1.00),
        ("060290", 6, "floriculture_nursery", "RAW", 1.00),
        ("060311", 6, "floriculture_nursery", "RAW", 1.00),
        ("060312", 6, "floriculture_nursery", "RAW", 1.00),
        ("060313", 6, "floriculture_nursery", "RAW", 1.00),
        ("060314", 6, "floriculture_nursery", "RAW", 1.00),
        ("060315", 6, "floriculture_nursery", "RAW", 1.00),
        ("060319", 6, "floriculture_nursery", "RAW", 1.00),
        ("060390", 6, "floriculture_nursery", "RAW", 1.00),
        # 3. Field Vegetables (Raw + Frozen)
        ("070310", 6, "field_vegetables", "RAW", 1.00),
        ("070320", 6, "field_vegetables", "RAW", 1.00),
        ("070390", 6, "field_vegetables", "RAW", 1.00),
        ("070410", 6, "field_vegetables", "RAW", 1.00),
        ("070420", 6, "field_vegetables", "RAW", 1.00),
        ("070490", 6, "field_vegetables", "RAW", 1.00),
        ("070511", 6, "field_vegetables", "RAW", 1.00),
        ("070519", 6, "field_vegetables", "RAW", 1.00),
        ("070521", 6, "field_vegetables", "RAW", 1.00),
        ("070529", 6, "field_vegetables", "RAW", 1.00),
        ("070610", 6, "field_vegetables", "RAW", 1.00),
        ("070690", 6, "field_vegetables", "RAW", 1.00),
        ("070810", 6, "field_vegetables", "RAW", 1.00),
        ("070820", 6, "field_vegetables", "RAW", 1.00),
        ("070920", 6, "field_vegetables", "RAW", 1.00),
        ("070940", 6, "field_vegetables", "RAW", 1.00),
        ("070951", 6, "field_vegetables", "RAW", 1.00),  # Mushrooms assigned cleanly without GH overlap
        ("070970", 6, "field_vegetables", "RAW", 1.00),
        ("070993", 6, "field_vegetables", "RAW", 1.00),
        ("070999", 6, "field_vegetables", "RAW", 1.00),
        ("071021", 6, "field_vegetables", "PROCESSED", 0.50),
        ("071022", 6, "field_vegetables", "PROCESSED", 0.50),
        ("071040", 6, "field_vegetables", "PROCESSED", 0.50),
        ("071080", 6, "field_vegetables", "PROCESSED", 0.50),
        # 4. Potatoes (Raw + Farm-Eq Deflated Fries/Flakes/Chips)
        ("070110", 6, "potatoes", "RAW", 1.00),
        ("070190", 6, "potatoes", "RAW", 1.00),
        ("200410", 6, "potatoes", "PROCESSED", 0.33),
        ("071010", 6, "potatoes", "PROCESSED", 0.45),
        ("110510", 6, "potatoes", "PROCESSED", 0.25),
        ("110520", 6, "potatoes", "PROCESSED", 0.25),
        ("200520", 6, "potatoes", "PROCESSED", 0.25),
        # 5. Fresh Fruit (Raw + IQF Frozen Berries)
        ("080610", 6, "fresh_fruit", "RAW", 1.00),
        ("080810", 6, "fresh_fruit", "RAW", 1.00),
        ("080830", 6, "fresh_fruit", "RAW", 1.00),
        ("080929", 6, "fresh_fruit", "RAW", 1.00),
        ("080930", 6, "fresh_fruit", "RAW", 1.00),
        ("081010", 6, "fresh_fruit", "RAW", 1.00),
        ("081020", 6, "fresh_fruit", "RAW", 1.00),
        ("081040", 6, "fresh_fruit", "RAW", 1.00),
        ("081110", 6, "fresh_fruit", "PROCESSED", 0.70),
        ("081120", 6, "fresh_fruit", "PROCESSED", 0.70),
        ("081190", 6, "fresh_fruit", "PROCESSED", 0.70),
        # 6. Soybeans
        ("120110", 6, "soybeans", "RAW", 1.00),
        ("120190", 6, "soybeans", "RAW", 1.00),
        ("150710", 6, "soybeans", "PROCESSED", 0.85),
        ("150790", 6, "soybeans", "PROCESSED", 0.85),
        ("230400", 6, "soybeans", "PROCESSED", 0.85),
        # 7. Corn
        ("100510", 6, "corn", "RAW", 1.00),
        ("100590", 6, "corn", "RAW", 1.00),
        # 8. Canola & Specialty Oilseeds (Raw Seed + Value-Deflated Oil & Meal Complex; 0.78 midpoint of 0.70-0.82)
        ("120510", 6, "canola", "RAW", 1.00),
        ("120590", 6, "canola", "RAW", 1.00),
        ("120400", 6, "canola", "RAW", 1.00),  # Flaxseed
        ("120750", 6, "canola", "RAW", 1.00),  # Mustard seed
        ("120600", 6, "canola", "RAW", 1.00),  # Sunflower seed
        ("151411", 6, "canola", "PROCESSED", 0.78),
        ("151419", 6, "canola", "PROCESSED", 0.78),
        ("230641", 6, "canola", "PROCESSED", 0.78),
        # 9. Wheat (ex-Durum) + Rye + Canary Seed
        ("100191", 6, "wheat_ex_durum", "RAW", 1.00),
        ("100199", 6, "wheat_ex_durum", "RAW", 1.00),
        ("100210", 6, "wheat_ex_durum", "RAW", 1.00),
        ("100290", 6, "wheat_ex_durum", "RAW", 1.00),
        ("100830", 6, "wheat_ex_durum", "RAW", 1.00),
        ("110100", 6, "wheat_ex_durum", "PROCESSED", 0.55),
        # 10. Durum Wheat
        ("100111", 6, "durum_wheat", "RAW", 1.00),
        ("100119", 6, "durum_wheat", "RAW", 1.00),
        ("110311", 6, "durum_wheat", "PROCESSED", 0.55),
        # 11. Oats (Raw + Milled)
        ("100410", 6, "oats", "RAW", 1.00),
        ("100490", 6, "oats", "RAW", 1.00),
        ("110412", 6, "oats", "PROCESSED", 0.48),
        ("110422", 6, "oats", "PROCESSED", 0.48),
        # 12. Barley (Raw + Malt)
        ("100310", 6, "barley", "RAW", 1.00),
        ("100390", 6, "barley", "RAW", 1.00),
        ("110710", 6, "barley", "PROCESSED", 0.55),
        # 13. Dry Peas, Dry Beans & Chickpeas
        ("071310", 6, "dry_peas", "RAW", 1.00),
        ("071320", 6, "dry_peas", "RAW", 1.00),
        ("071331", 6, "dry_peas", "RAW", 1.00),
        ("071332", 6, "dry_peas", "RAW", 1.00),
        ("071333", 6, "dry_peas", "RAW", 1.00),
        ("071339", 6, "dry_peas", "RAW", 1.00),
        # 14. Lentils
        ("071340", 6, "lentils", "RAW", 1.00),
        # 15. Beef Cattle (Live + Farm-Eq Deflated Boxed Beef & Drop-Credit Offal)
        ("010221", 6, "cattle", "RAW", 1.00),
        ("010229", 6, "cattle", "RAW", 1.00),
        ("020110", 6, "cattle", "PROCESSED", 0.78),
        ("020120", 6, "cattle", "PROCESSED", 0.78),
        ("020130", 6, "cattle", "PROCESSED", 0.78),
        ("020210", 6, "cattle", "PROCESSED", 0.78),
        ("020220", 6, "cattle", "PROCESSED", 0.78),
        ("020230", 6, "cattle", "PROCESSED", 0.78),
        ("020610", 6, "cattle", "PROCESSED", 0.78),
        ("020621", 6, "cattle", "PROCESSED", 0.78),
        ("020622", 6, "cattle", "PROCESSED", 0.78),
        ("020629", 6, "cattle", "PROCESSED", 0.78),
        ("021020", 6, "cattle", "PROCESSED", 0.65),
        ("160250", 6, "cattle", "PROCESSED", 0.65),
        # 16. Hogs (Live + Farm-Eq Deflated Pork Cuts & Offal)
        ("010310", 6, "hogs", "RAW", 1.00),
        ("010391", 6, "hogs", "RAW", 1.00),
        ("010392", 6, "hogs", "RAW", 1.00),
        ("020311", 6, "hogs", "PROCESSED", 0.68),
        ("020312", 6, "hogs", "PROCESSED", 0.68),
        ("020319", 6, "hogs", "PROCESSED", 0.68),
        ("020321", 6, "hogs", "PROCESSED", 0.68),
        ("020322", 6, "hogs", "PROCESSED", 0.68),
        ("020329", 6, "hogs", "PROCESSED", 0.68),
        ("020630", 6, "hogs", "PROCESSED", 0.68),
        ("020641", 6, "hogs", "PROCESSED", 0.68),
        ("020649", 6, "hogs", "PROCESSED", 0.68),
        ("021011", 6, "hogs", "PROCESSED", 0.58),
        ("021012", 6, "hogs", "PROCESSED", 0.58),
        ("021019", 6, "hogs", "PROCESSED", 0.58),
        ("160241", 6, "hogs", "PROCESSED", 0.58),
        ("160242", 6, "hogs", "PROCESSED", 0.58),
        ("160249", 6, "hogs", "PROCESSED", 0.58),
        # 17. Dairy (Fluid + SMP/Butter/Cheese)
        ("040110", 6, "dairy", "RAW", 1.00),
        ("040120", 6, "dairy", "RAW", 1.00),
        ("040140", 6, "dairy", "RAW", 1.00),
        ("040150", 6, "dairy", "RAW", 1.00),
        ("040210", 6, "dairy", "PROCESSED", 0.65),
        ("040221", 6, "dairy", "PROCESSED", 0.65),
        ("040229", 6, "dairy", "PROCESSED", 0.65),
        ("040410", 6, "dairy", "PROCESSED", 0.60),
        ("040510", 6, "dairy", "PROCESSED", 0.70),
        ("040610", 6, "dairy", "PROCESSED", 0.65),
        ("040690", 6, "dairy", "PROCESSED", 0.65),
        # 18. Poultry & Eggs
        ("010511", 6, "poultry_eggs", "RAW", 1.00),
        ("010512", 6, "poultry_eggs", "RAW", 1.00),
        ("010594", 6, "poultry_eggs", "RAW", 1.00),
        ("040711", 6, "poultry_eggs", "RAW", 1.00),
        ("040721", 6, "poultry_eggs", "RAW", 1.00),
        ("020711", 6, "poultry_eggs", "PROCESSED", 0.72),
        ("020712", 6, "poultry_eggs", "PROCESSED", 0.72),
        ("020713", 6, "poultry_eggs", "PROCESSED", 0.72),
        ("020714", 6, "poultry_eggs", "PROCESSED", 0.72),
        ("020724", 6, "poultry_eggs", "PROCESSED", 0.72),
        ("020725", 6, "poultry_eggs", "PROCESSED", 0.72),
        ("020726", 6, "poultry_eggs", "PROCESSED", 0.72),
        ("020727", 6, "poultry_eggs", "PROCESSED", 0.72),
        ("040811", 6, "poultry_eggs", "PROCESSED", 0.65),
        ("040819", 6, "poultry_eggs", "PROCESSED", 0.65),
        ("040899", 6, "poultry_eggs", "PROCESSED", 0.65),
        # 20. Other Crops (Maple, Hay, Ginseng 121120, Forage Seed, Tobacco)
        ("170220", 6, "other_crops", "RAW", 0.85),
        ("121120", 6, "other_crops", "RAW", 1.00),  # Ginseng roots
        ("121490", 6, "other_crops", "RAW", 1.00),  # Hay / forage
        ("120921", 6, "other_crops", "RAW", 1.00),
        ("120922", 6, "other_crops", "RAW", 1.00),
        ("120929", 6, "other_crops", "RAW", 1.00),
        ("240110", 6, "other_crops", "RAW", 1.00),
        ("240120", 6, "other_crops", "RAW", 1.00),
        # 21. Other Livestock (Sheep/Lambs, Honey, Mink/Fox Furs)
        ("010410", 6, "other_livestock", "RAW", 1.00),
        ("010420", 6, "other_livestock", "RAW", 1.00),
        ("020410", 6, "other_livestock", "PROCESSED", 0.72),
        ("020422", 6, "other_livestock", "PROCESSED", 0.72),
        ("040900", 6, "other_livestock", "RAW", 1.00),
        ("430110", 6, "other_livestock", "RAW", 1.00),
    ]
    df_xw = pd.DataFrame(crosswalk_rows, columns=["hs_code", "hs_level", "commodity_id", "stage", "phi_deflator"])
    con.register("_tmp_ag_xw", df_xw)

    # Map StatCan cash_receipts_annual raw_commodity -> commodity_id matching PRIMARY_AG_TARIFF_CONFIG
    from backend.forecast_engine.parameters import PRIMARY_AG_TARIFF_CONFIG

    fcr_map_rows = [
        (rc, cid)
        for cid, cfg in PRIMARY_AG_TARIFF_CONFIG.items()
        for rc in cfg["raw_commodities"]
    ]
    df_fcr_map = pd.DataFrame(fcr_map_rows, columns=["raw_commodity", "commodity_id"])
    con.register("_tmp_fcr_map", df_fcr_map)

    flist_exp = ", ".join(f"'{f}'" for f in exp_files)
    n_exp_yrs = max(1, len(exp_files))
    con.execute(
        f"""
        INSERT INTO mart_prov_commodity_exposure
        WITH raw_exp AS (
            SELECT
                CAST(LEFT("YearMonth/AnnéeMois", 4) AS INTEGER) AS ref_year,
                LPAD(TRIM("HS8"), 8, '0') AS hs8,
                LEFT(LPAD(TRIM("HS8"), 8, '0'), 6) AS hs6,
                TRIM("Province") AS geo_code,
                TRIM("Country/Pays") AS partner,
                TRY_CAST("Value/Valeur" AS DOUBLE) AS val_cad
            FROM read_csv_auto([{flist_exp}], all_varchar=TRUE)
            -- Hard seafood exclusion (HS Ch. 03, 1504 fish oils, 1604-1605 prepared fish, 230120 fishmeal)
            WHERE LEFT(LPAD(TRIM("HS8"), 8, '0'), 2) != '03'
              AND LEFT(LPAD(TRIM("HS8"), 8, '0'), 4) NOT IN ('1504', '1604', '1605')
              AND LEFT(LPAD(TRIM("HS8"), 8, '0'), 6) != '230120'
              AND TRIM("Province") IN ('AB','BC','MB','NB','NL','NS','ON','PE','QC','SK')
        ),
        mapped_prov AS (
            SELECT
                e.ref_year,
                e.geo_code,
                COALESCE(m8.commodity_id, m6.commodity_id) AS commodity_id,
                COALESCE(m8.stage, m6.stage) AS trade_stage,
                e.partner,
                e.val_cad,
                e.val_cad * COALESCE(m8.phi_deflator, m6.phi_deflator, 1.0) AS farm_eq_cad
            FROM raw_exp e
            LEFT JOIN _tmp_ag_xw m8 ON e.hs8 = m8.hs_code AND m8.hs_level = 8
            LEFT JOIN _tmp_ag_xw m6 ON e.hs6 = m6.hs_code AND m6.hs_level = 6 AND m8.hs_code IS NULL
            WHERE COALESCE(m8.commodity_id, m6.commodity_id) IS NOT NULL
        ),
        mapped_all AS (
            SELECT * FROM mapped_prov
            UNION ALL
            SELECT ref_year, 'CA' AS geo_code, commodity_id, trade_stage, partner, val_cad, farm_eq_cad
            FROM mapped_prov
        ),
        exp_agg AS (
            SELECT
                geo_code,
                commodity_id,
                SUM(val_cad) / {n_exp_yrs} AS avg_gross_world_cad,
                SUM(farm_eq_cad) / {n_exp_yrs} AS avg_farm_eq_world_cad,
                SUM(CASE WHEN partner = 'US' THEN farm_eq_cad ELSE 0.0 END) / NULLIF(SUM(farm_eq_cad), 0.0) AS us_share_farm_eq,
                SUM(CASE WHEN partner = 'CN' THEN farm_eq_cad ELSE 0.0 END) / NULLIF(SUM(farm_eq_cad), 0.0) AS cn_share_realized,
                SUM(CASE WHEN ref_year IN (2023, 2024) AND partner = 'CN' THEN farm_eq_cad ELSE 0.0 END)
                    / NULLIF(SUM(CASE WHEN ref_year IN (2023, 2024) THEN farm_eq_cad ELSE 0.0 END), 0.0) AS cn_share_structural,
                SUM(CASE WHEN partner = 'MX' THEN farm_eq_cad ELSE 0.0 END) / NULLIF(SUM(farm_eq_cad), 0.0) AS mx_share_farm_eq,
                SUM(CASE WHEN trade_stage = 'RAW' AND partner = 'US' THEN val_cad ELSE 0.0 END)
                    / NULLIF(SUM(CASE WHEN trade_stage = 'RAW' THEN val_cad ELSE 0.0 END), 0.0) AS us_share_raw_only,
                SUM(CASE WHEN trade_stage = 'RAW' AND partner = 'CN' THEN val_cad ELSE 0.0 END)
                    / NULLIF(SUM(CASE WHEN trade_stage = 'RAW' THEN val_cad ELSE 0.0 END), 0.0) AS cn_share_raw_only
            FROM mapped_all
            GROUP BY 1, 2
        ),
        fcr_prov_tot AS (
            SELECT geo_code, AVG(value_nominal) AS prov_total_fcr
            FROM cash_receipts_annual
            WHERE year BETWEEN 2023 AND 2025
              AND raw_commodity = 'Total farm cash receipts'
              AND geo_code IN ('CA','AB','BC','MB','NB','NL','NS','ON','PE','QC','SK')
            GROUP BY 1
        ),
        fcr_comm AS (
            SELECT
                c.geo_code,
                fm.commodity_id,
                SUM(COALESCE(c.value_nominal, 0.0)) / 3.0 AS avg_fcr_cad
            FROM cash_receipts_annual c
            JOIN _tmp_fcr_map fm ON c.raw_commodity = fm.raw_commodity
            WHERE c.year BETWEEN 2023 AND 2025
              AND c.geo_code IN ('CA','AB','BC','MB','NB','NL','NS','ON','PE','QC','SK')
            GROUP BY 1, 2
        )
        SELECT
            fc.geo_code,
            fc.commodity_id,
            ROUND(fc.avg_fcr_cad, 2) AS avg_fcr_cad,
            ROUND(fc.avg_fcr_cad / NULLIF(pt.prov_total_fcr, 0.0), 5) AS fcr_share_of_prov,
            ROUND(COALESCE(ea.avg_gross_world_cad, 0.0), 2) AS avg_gross_world_cad,
            ROUND(COALESCE(ea.avg_farm_eq_world_cad, 0.0), 2) AS avg_farm_eq_world_cad,
            ROUND(LEAST(COALESCE(ea.avg_farm_eq_world_cad, 0.0) / NULLIF(fc.avg_fcr_cad, 0.0), 1.0), 4) AS capped_export_intensity,
            CASE
                WHEN fc.commodity_id = 'cannabis' THEN 0.0
                WHEN fc.avg_fcr_cad / NULLIF(pt.prov_total_fcr, 0.0) < 0.01 AND fc.geo_code != 'CA' THEN NULL
                ELSE ROUND(COALESCE(ea.us_share_farm_eq, 0.0), 4)
            END AS us_share_calibrated,
            CASE
                WHEN fc.commodity_id = 'cannabis' THEN 0.0
                WHEN fc.avg_fcr_cad / NULLIF(pt.prov_total_fcr, 0.0) < 0.01 AND fc.geo_code != 'CA' THEN NULL
                ELSE ROUND(COALESCE(ea.cn_share_structural, ea.cn_share_realized, 0.0), 4)
            END AS cn_share_structural,
            CASE
                WHEN fc.commodity_id = 'cannabis' THEN 0.0
                WHEN fc.avg_fcr_cad / NULLIF(pt.prov_total_fcr, 0.0) < 0.01 AND fc.geo_code != 'CA' THEN NULL
                ELSE ROUND(COALESCE(ea.cn_share_realized, 0.0), 4)
            END AS cn_share_realized,
            ROUND(COALESCE(ea.mx_share_farm_eq, 0.0), 4) AS mx_share_farm_eq,
            ROUND(COALESCE(ea.us_share_raw_only, 0.0), 4) AS us_share_raw_only,
            ROUND(COALESCE(ea.cn_share_raw_only, 0.0), 4) AS cn_share_raw_only,
            CASE
                WHEN fc.commodity_id = 'cannabis' THEN 'CANNABIS_ZERO_TARIFF'
                WHEN fc.avg_fcr_cad / NULLIF(pt.prov_total_fcr, 0.0) < 0.01 AND fc.geo_code != 'CA' THEN 'NEGLIGIBLE / SUPPRESSED'
                WHEN COALESCE(ea.avg_farm_eq_world_cad, 0.0) > 1.25 * fc.avg_fcr_cad THEN 'FLAG: INTERPROV_ORIGIN_DISTORTION'
                ELSE 'CALIBRATED'
            END AS qa_status
        FROM fcr_comm fc
        JOIN fcr_prov_tot pt ON fc.geo_code = pt.geo_code
        LEFT JOIN exp_agg ea ON fc.geo_code = ea.geo_code AND fc.commodity_id = ea.commodity_id
        """
    )
    con.unregister("_tmp_ag_xw")
    con.unregister("_tmp_fcr_map")

    # Apply Prompt 6 interprovincial-slaughter guardrail (SK cattle -> AB slaughter pool; SK hogs -> MB pork pool)
    for src_prov, pool_prov, cid in [("SK", "AB", "cattle"), ("SK", "MB", "hogs")]:
        pool_row = con.execute(
            """
            SELECT capped_export_intensity, us_share_calibrated, cn_share_structural, cn_share_realized
            FROM mart_prov_commodity_exposure
            WHERE geo_code = ? AND commodity_id = ?
            """,
            [pool_prov, cid],
        ).fetchone()
        src_row = con.execute(
            """
            SELECT capped_export_intensity, us_share_calibrated, cn_share_structural, cn_share_realized
            FROM mart_prov_commodity_exposure
            WHERE geo_code = ? AND commodity_id = ?
            """,
            [src_prov, cid],
        ).fetchone()
        if pool_row and src_row and (src_row[0] or 0.0) < 0.25 and pool_row[1] is not None:
            # Blend 50% direct live export + 50% regional slaughter-pool export mix
            new_int = round(0.50 * (src_row[0] or 0.0) + 0.50 * (pool_row[0] or 0.0), 4)
            new_us = round(0.50 * (src_row[1] or pool_row[1]) + 0.50 * pool_row[1], 4)
            new_cn_s = round(0.50 * (src_row[2] or 0.0) + 0.50 * (pool_row[2] or 0.0), 4)
            new_cn_r = round(0.50 * (src_row[3] or 0.0) + 0.50 * (pool_row[3] or 0.0), 4)
            con.execute(
                """
                UPDATE mart_prov_commodity_exposure
                SET capped_export_intensity = ?,
                    us_share_calibrated = ?,
                    cn_share_structural = ?,
                    cn_share_realized = ?,
                    qa_status = ?
                WHERE geo_code = ? AND commodity_id = ?
                """,
                [new_int, new_us, new_cn_s, new_cn_r, f"BLENDED_INTERPROV_SLAUGHTER_{pool_prov}", src_prov, cid],
            )

    out["mart_prov_commodity_exposure"] = con.execute("SELECT COUNT(*) FROM mart_prov_commodity_exposure").fetchone()[0]
    return out


def _write_manifest(
    con: duckdb.DuckDBPyConnection,
    row_counts: dict[str, int],
    omafa_meta: dict[str, Any] | None = None,
) -> None:
    con.execute("DROP TABLE IF EXISTS etl_manifest")
    con.execute(
        """
        CREATE TABLE etl_manifest (
            source_id VARCHAR PRIMARY KEY,
            provider VARCHAR,
            table_number VARCHAR,
            product_id INTEGER,
            label VARCHAR,
            frequency VARCHAR,
            category VARCHAR,
            remote_release_time VARCHAR,
            cube_start_date VARCHAR,
            cube_end_date VARCHAR,
            row_count BIGINT,
            synced_at VARCHAR
        )
        """
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    rows = []
    for t in STATCAN_TABLES:
        meta = load_cached_metadata(t["product_id"]) or {}
        rows.append(
            (
                t["source_id"],
                "Statistics Canada",
                t["table_number"],
                t["product_id"],
                t["label"],
                t["frequency"],
                t["category"],
                meta.get("releaseTime"),
                meta.get("cubeStartDate"),
                meta.get("cubeEndDate"),
                row_counts.get(t["source_id"], 0),
                now_iso,
            )
        )

    if omafa_meta is None:
        mp = META_DIR / "omafa_county_fcr_meta.json"
        if mp.exists():
            omafa_meta = json.loads(mp.read_text(encoding="utf-8"))
    if omafa_meta:
        rows.append(
            (
                "omafa_county_fcr",
                "Ontario Data Catalogue (OMAFA)",
                "OMAFA-FCR-COUNTY",
                None,
                omafa_meta.get("title", "Ontario farm cash receipts by county and commodity"),
                "Annual",
                "Sub-Provincial Ontario",
                omafa_meta.get("last_modified"),
                "2011-01-01",
                "2025-01-01",
                row_counts.get("omafa_county_fcr", 0),
                now_iso,
            )
        )

    corn_mp = META_DIR / "omafa_corn_budget_meta.json"
    if corn_mp.exists():
        corn_meta = json.loads(corn_mp.read_text(encoding="utf-8"))
        rows.append(
            (
                "omafa_corn_budget",
                "Ontario Data Catalogue (OMAFA)",
                "OMAFA-CORN-COP",
                None,
                corn_meta.get("title", "Grain Corn-Conventional Enterprise Budget Tool"),
                "Annual Budget",
                "Enterprise Cost of Production",
                corn_meta.get("last_modified"),
                "2026-01-01",
                "2026-01-01",
                row_counts.get("omafa_corn_budget", 0),
                now_iso,
            )
        )

    # Phase 2 macro, trade, labour, Pink Sheet, and market futures manifest entries
    boc_mp = META_DIR / "boc_rates_meta.json"
    if boc_mp.exists():
        bm = json.loads(boc_mp.read_text(encoding="utf-8"))
        rows.append(
            (
                "macro_rates_boc",
                "Bank of Canada (Valet API)",
                "BOC-VALET-RATES",
                None,
                "Policy rate, Prime business rate, 5Y GoC Bond & USD/CAD FX",
                "Daily",
                "Forecast Macro & Rates",
                bm.get("fetched_at"),
                "2000-01-01",
                bm.get("max_date"),
                row_counts.get("macro_rates_boc", 0),
                now_iso,
            )
        )

    tw_mp = META_DIR / "statcan_trade_wages_meta.json"
    if tw_mp.exists():
        twm = json.loads(tw_mp.read_text(encoding="utf-8"))
        md = twm.get("max_dates", {})
        for sid, tnum, pid, lbl, cat in [
            ("trade_us_hs_provincial", "12-10-0099-01", 12100099, "Provincial US merchandise trade by HS section", "Trade & Tariffs"),
            ("trade_partner_napcs", "12-10-0175-01", 12100175, "Provincial merchandise trade by partner (US/China/Mexico)", "Trade & Tariffs"),
            ("lfs_hourly_wages", "14-10-0063-01", 14100063, "LFS Agriculture & All-Industry hourly wages", "Forecast Macro & Rates"),
        ]:
            rows.append(
                (
                    sid,
                    "Statistics Canada (WDS)",
                    tnum,
                    pid,
                    lbl,
                    "Monthly",
                    cat,
                    twm.get("fetched_at"),
                    "2020-01-01",
                    md.get(sid),
                    row_counts.get(sid, 0),
                    now_iso,
                )
            )

    wb_mp = META_DIR / "world_bank_pink_sheet_meta.json"
    if wb_mp.exists():
        wbm = json.loads(wb_mp.read_text(encoding="utf-8"))
        rows.append(
            (
                "world_bank_fertilizer",
                "World Bank CMO (Pink Sheet)",
                "WB-CMO-MONTHLY",
                None,
                "Global fertilizer (Urea, DAP, Potash) & energy benchmarks",
                "Monthly",
                "Forecast Macro & Rates",
                wbm.get("updated_label") or wbm.get("fetched_at"),
                "2010-01-01",
                wbm.get("max_date"),
                row_counts.get("world_bank_fertilizer", 0),
                now_iso,
            )
        )

    fut_mp = META_DIR / "market_futures_meta.json"
    if fut_mp.exists():
        fm = json.loads(fut_mp.read_text(encoding="utf-8"))
        rows.append(
            (
                "market_futures",
                "Yahoo Finance (CBOT / CME / NYMEX)",
                "YF-AG-FUTURES",
                None,
                "CBOT/CME grain, livestock & energy futures (USD-normalized)",
                "Daily (Optional)",
                "Forecast Macro & Rates",
                fm.get("fetched_at"),
                fm.get("max_date"),
                fm.get("max_date"),
                row_counts.get("market_futures", 0),
                now_iso,
            )
        )

    con.executemany(
        "INSERT INTO etl_manifest VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )


def build_database(omafa_meta: dict[str, Any] | None = None) -> dict[str, int]:
    """Rebuild data/farm_income.duckdb atomically from cached raw files."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = DB_PATH.with_suffix(".duckdb.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    con = duckdb.connect(str(tmp_db))
    counts: dict[str, int] = {}
    try:
        _create_dim_tables(con)
        counts["cpi_annual"] = _load_cpi(con)
        counts["net_farm_income"] = _load_net_farm_income(con)
        counts["value_added"] = _load_value_added(con)
        counts["cash_receipts_annual"] = _load_cash_receipts_annual(con)
        counts["cash_receipts_quarterly"] = _load_cash_receipts_quarterly(con)
        counts["operating_expenses"] = _load_operating_expenses(con)
        counts["direct_payments"] = _load_direct_payments(con)
        counts["farm_type_financials"] = _load_farm_type_financials(con)
        counts["farm_type_history_legacy"] = _load_farm_type_history_legacy(con)
        counts["farm_type_balance_sheet"] = _load_farm_type_balance_sheet(con)
        counts["balance_sheet"] = _load_balance_sheet(con)
        counts["farm_debt"] = _load_farm_debt(con)
        counts["farm_family_income"] = _load_farm_family_income(con)
        c_sub, c_ft = _load_census_subprovincial(con)
        counts["census_revenues"] = c_sub
        counts["census_expenses"] = c_sub
        counts["census_farm_types"] = c_ft
        c_on_alloc = _load_census_ontario_cd_allocations(con)
        counts["census_other_livestock"] = c_on_alloc
        counts["census_fruits"] = c_on_alloc
        c_prod = _load_productivity_anchors(con)
        counts["klems_productivity"] = c_prod
        counts["provincial_productivity"] = c_prod
        c_fppi, c_fipi = _load_price_indices(con)
        counts["fppi_monthly"] = c_fppi
        counts["fipi_quarterly"] = c_fipi
        counts["omafa_county_fcr"] = _load_omafa_county_fcr(con)
        counts["omafa_corn_budget"] = _load_omafa_corn_budget(con)
        counts["omafa_brm_benchmarks"] = _load_omafa_brm_benchmarks(con)
        counts["omafa_livestock_budgets"] = _load_omafa_livestock_budgets(con)
        counts.update(_load_macro_and_trade_tables(con))
        counts.update(_load_cimt_trade_marts(con))
        _write_manifest(con, counts, omafa_meta=omafa_meta)
        con.execute("CHECKPOINT")
    finally:
        con.close()

    # Atomic swap into place (prevents half-written DB state on crash/restart)
    os.replace(tmp_db, DB_PATH)
    return counts
