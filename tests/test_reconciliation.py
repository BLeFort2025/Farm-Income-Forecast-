"""Automated 100% accounting reconciliation and data quality verification suite."""

from __future__ import annotations

import duckdb
import pytest

from pipeline.config import DB_PATH


@pytest.fixture(scope="module")
def con():
    assert DB_PATH.exists(), f"Database not found at {DB_PATH}"
    c = duckdb.connect(str(DB_PATH), read_only=True)
    yield c
    c.close()


def test_manifest_populated(con):
    rows = con.execute("SELECT source_id, row_count FROM etl_manifest").fetchall()
    counts = dict(rows)
    assert len(counts) >= 16, f"Expected >= 16 tracked sources, got {len(counts)}"
    for sid in [
        "net_farm_income",
        "value_added",
        "cash_receipts_annual",
        "cash_receipts_quarterly",
        "operating_expenses",
        "direct_payments",
        "farm_type_financials",
        "balance_sheet",
        "farm_debt",
        "farm_family_income",
        "census_revenues",
        "fppi_monthly",
        "fipi_quarterly",
        "cpi_annual",
    ]:
        assert counts.get(sid, 0) > 0, f"Source {sid} has 0 rows!"


def test_net_farm_income_identities(con):
    """Verify NCI, RNI, and TNI reconcile 100% across all provinces (1971-2025)."""
    diffs = con.execute(
        """
        WITH p AS (
            SELECT
                year, geo_code,
                MAX(CASE WHEN component = 'Cash receipts, total' THEN value_nominal END) AS fcr,
                MAX(CASE WHEN component = 'Operating expenses after rebates' THEN value_nominal END) AS opex,
                MAX(CASE WHEN component = 'Net cash income' THEN value_nominal END) AS nci,
                MAX(CASE WHEN component = 'Income-in-kind' THEN value_nominal END) AS iik,
                MAX(CASE WHEN component = 'Depreciation charges' THEN value_nominal END) AS dep,
                MAX(CASE WHEN component = 'Realized net income' THEN value_nominal END) AS rni,
                MAX(CASE WHEN component = 'Value of inventory change' THEN value_nominal END) AS vic,
                MAX(CASE WHEN component = 'Net income, total' THEN value_nominal END) AS tni
            FROM net_farm_income
            WHERE year >= 1971
            GROUP BY year, geo_code
        )
        SELECT year, geo_code,
               ABS((fcr - opex) - nci) AS nci_diff,
               ABS((nci + iik - dep) - rni) AS rni_diff,
               ABS((rni + vic) - tni) AS tni_diff
        FROM p
        WHERE ABS((fcr - opex) - nci) > 5000
           OR ABS((nci + iik - dep) - rni) > 5000
           OR ABS((rni + vic) - tni) > 5000
        """
    ).fetchall()
    assert not diffs, f"Net Farm Income identity mismatches: {diffs[:10]}"


def test_provincial_additivity_nominal_and_real(con):
    """Verify 10 provinces sum cleanly to Canada for both nominal and CPI-deflated real NCI."""
    diffs = con.execute(
        """
        WITH prov_sum AS (
            SELECT year,
                   SUM(value_nominal) AS sum_nom,
                   SUM(value_real) AS sum_real
            FROM net_farm_income
            WHERE geo_code <> 'CA' AND component = 'Net cash income' AND year >= 1971
            GROUP BY year
        ),
        can AS (
            SELECT year, value_nominal AS can_nom, value_real AS can_real
            FROM net_farm_income
            WHERE geo_code = 'CA' AND component = 'Net cash income' AND year >= 1971
        )
        SELECT c.year,
               ABS(p.sum_nom - c.can_nom) AS nom_diff,
               ABS(p.sum_real - c.can_real) AS real_diff
        FROM can c JOIN prov_sum p ON c.year = p.year
        WHERE ABS(p.sum_nom - c.can_nom) > 100000
           OR ABS(p.sum_real - c.can_real) > 150000
        """
    ).fetchall()
    assert not diffs, f"Provincial additivity mismatches: {diffs[:10]}"


def test_cash_receipts_cross_table_reconciliation(con):
    """Verify 32-10-0045-01 matches 32-10-0052-01 and Crops + Livestock + Direct == Total FCR."""
    diffs = con.execute(
        """
        WITH fcr AS (
            SELECT year, geo_code,
                   MAX(CASE WHEN raw_commodity = 'Total farm cash receipts' THEN value_nominal END) AS tot,
                   MAX(CASE WHEN raw_commodity = 'Total crop receipts' THEN value_nominal END) AS crop,
                   MAX(CASE WHEN raw_commodity = 'Total livestock and livestock product receipts' THEN value_nominal END) AS lvst,
                   MAX(CASE WHEN raw_commodity = 'Total direct payments' THEN value_nominal END) AS dp
            FROM cash_receipts_annual
            WHERE year >= 2000
            GROUP BY year, geo_code
        ),
        nfi AS (
            SELECT year, geo_code, value_nominal AS nfi_tot
            FROM net_farm_income
            WHERE component = 'Cash receipts, total' AND year >= 2000
        )
        SELECT f.year, f.geo_code,
               ABS(f.tot - n.nfi_tot) AS cross_diff,
               ABS((COALESCE(f.crop,0) + COALESCE(f.lvst,0) + COALESCE(f.dp,0)) - f.tot) AS part_diff
        FROM fcr f JOIN nfi n ON f.year = n.year AND f.geo_code = n.geo_code
        WHERE ABS(f.tot - n.nfi_tot) > 10000
           OR ABS((COALESCE(f.crop,0) + COALESCE(f.lvst,0) + COALESCE(f.dp,0)) - f.tot) > 10000
        """
    ).fetchall()
    assert not diffs, f"Cash receipt reconciliation mismatches: {diffs[:10]}"


def test_operating_expenses_canonical_sum(con):
    """Verify canonical after-rebate operating expense lines sum 100% to StatCan total."""
    diffs = con.execute(
        """
        WITH sums AS (
            SELECT year, geo_code,
                   SUM(CASE WHEN is_canonical_after_rebates THEN COALESCE(value_nominal, 0) ELSE 0 END) AS item_sum,
                   MAX(CASE WHEN raw_item = 'Total operating expenses after rebates' THEN value_nominal END) AS tot
            FROM operating_expenses
            WHERE year >= 2015
            GROUP BY year, geo_code
        )
        SELECT year, geo_code, item_sum, tot, (item_sum - tot) AS diff
        FROM sums
        WHERE ABS(item_sum - tot) > 25000
        ORDER BY ABS(item_sum - tot) DESC
        """
    ).fetchall()
    assert not diffs, f"Operating expense canonical sum mismatches: {diffs[:10]}"


def test_atdp_farm_type_reconciliation(con):
    """Verify ATDP (32-10-0136-01) Total Revenues - Total Expenses == Net Operating Income."""
    diffs = con.execute(
        """
        WITH p AS (
            SELECT year, geo_code, farm_type, revenue_class,
                   MAX(CASE WHEN metric = 'Revenue - Total operating revenues' THEN value_nominal END) AS rev,
                   MAX(CASE WHEN metric = 'Expense - Total operating expenses' THEN value_nominal END) AS exp,
                   MAX(CASE WHEN metric = 'Net operating income' THEN value_nominal END) AS noi
            FROM farm_type_financials
            WHERE estimate_type = 'Average per farm'
              AND revenue_class = 'All revenue classes'
              AND year >= 2020
            GROUP BY year, geo_code, farm_type, revenue_class
        )
        SELECT year, geo_code, farm_type, rev, exp, noi, ABS((rev - exp) - noi) AS diff
        FROM p
        WHERE rev IS NOT NULL AND exp IS NOT NULL AND noi IS NOT NULL
          AND ABS((rev - exp) - noi) > 50
        """
    ).fetchall()
    assert not diffs, f"ATDP NOI reconciliation mismatches: {diffs[:10]}"


def test_balance_sheet_identity(con):
    """Verify Total Assets - Total Liabilities == Equity in 32-10-0056-01."""
    diffs = con.execute(
        """
        WITH p AS (
            SELECT year, geo_code,
                   MAX(CASE WHEN item = 'Total assets' THEN value_nominal END) AS assets,
                   MAX(CASE WHEN item = 'Total liabilities' THEN value_nominal END) AS liab,
                   MAX(CASE WHEN item = 'Equity' THEN value_nominal END) AS eq
            FROM balance_sheet
            WHERE year >= 2000
            GROUP BY year, geo_code
        )
        SELECT year, geo_code, ABS((assets - liab) - eq) AS diff
        FROM p
        WHERE ABS((assets - liab) - eq) > 25000
        """
    ).fetchall()
    assert not diffs, f"Balance sheet identity mismatches: {diffs[:10]}"


def test_farm_family_income_identity(con):
    """Verify Off-farm income + Net operating income == Total income in 32-10-0213-01."""
    diffs = con.execute(
        """
        WITH p AS (
            SELECT year, geo_code, sector, farm_type,
                   MAX(CASE WHEN metric = 'Total income' THEN value_nominal END) AS tot,
                   MAX(CASE WHEN metric = 'Off-farm income' THEN value_nominal END) AS off_farm,
                   MAX(CASE WHEN metric = 'Net operating income' THEN value_nominal END) AS noi
            FROM farm_family_income
            WHERE estimate_type = 'Average per farm family'
              AND revenue_class = 'All revenue classes'
              AND year >= 2020
            GROUP BY year, geo_code, sector, farm_type
        )
        SELECT year, geo_code, sector, farm_type, ABS((off_farm + noi) - tot) AS diff
        FROM p
        WHERE tot IS NOT NULL AND off_farm IS NOT NULL AND noi IS NOT NULL
          AND ABS((off_farm + noi) - tot) > 200
        """
    ).fetchall()
    assert not diffs, f"Farm family income identity mismatches: {diffs[:10]}"
