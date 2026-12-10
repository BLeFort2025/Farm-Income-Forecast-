"""Canonical registry of Statistics Canada, OMAFA, and Geospatial data sources."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
GEO_DIR = DATA_DIR / "geo"
META_DIR = RAW_DIR / "meta"
DB_PATH = DATA_DIR / "farm_income.duckdb"

STATCAN_WDS_BASE = "https://www150.statcan.gc.ca/t1/wds/rest"
STATCAN_GEO_MAPSERVER = (
    "https://geo.statcan.gc.ca/geo_wa/rest/services/2021/Cartographic_boundary_files/MapServer"
)
OMAFA_CKAN_PACKAGE_ID = "d4461f70-cab3-46c0-8adc-f4d77945a273"
OMAFA_CKAN_API = f"https://data.ontario.ca/api/3/action/package_show?id={OMAFA_CKAN_PACKAGE_ID}"
OMAFA_FINANCIAL_ANALYSIS_PKG_ID = "92bf10db-2a29-4ad4-91b5-29b6c2146798"
OMAFA_FINANCIAL_ANALYSIS_API = (
    f"https://data.ontario.ca/api/3/action/package_show?id={OMAFA_FINANCIAL_ANALYSIS_PKG_ID}"
)

# Every Statistics Canada cube tracked by the platform and live update monitor
STATCAN_TABLES: list[dict] = [
    {
        "source_id": "net_farm_income",
        "product_id": 32100052,
        "table_number": "32-10-0052-01",
        "label": "Net farm income",
        "frequency": "Annual",
        "category": "Core Income",
    },
    {
        "source_id": "value_added",
        "product_id": 32100048,
        "table_number": "32-10-0048-01",
        "label": "Agriculture value added account",
        "frequency": "Annual",
        "category": "Core Income",
    },
    {
        "source_id": "cash_receipts_annual",
        "product_id": 32100045,
        "table_number": "32-10-0045-01",
        "label": "Farm cash receipts, annual",
        "frequency": "Annual",
        "category": "Revenues & Commodities",
    },
    {
        "source_id": "cash_receipts_quarterly",
        "product_id": 32100046,
        "table_number": "32-10-0046-01",
        "label": "Farm cash receipts, quarterly",
        "frequency": "Quarterly",
        "category": "Revenues & Commodities",
    },
    {
        "source_id": "operating_expenses",
        "product_id": 32100049,
        "table_number": "32-10-0049-01",
        "label": "Farm operating expenses and depreciation charges",
        "frequency": "Annual",
        "category": "Expenses & Margins",
    },
    {
        "source_id": "direct_payments",
        "product_id": 32100106,
        "table_number": "32-10-0106-01",
        "label": "Direct payments to agriculture producers",
        "frequency": "Annual",
        "category": "Program Support",
    },
    {
        "source_id": "farm_type_financials",
        "product_id": 32100136,
        "table_number": "32-10-0136-01",
        "label": "Farm operating revenues and expenses (ATDP)",
        "frequency": "Annual",
        "category": "Farm-Type & Scale",
    },
    {
        "source_id": "farm_type_history_legacy",
        "product_id": 32100078,
        "table_number": "32-10-0078-01",
        "label": "Average farm revenues & expenses by farm type (1993–2014)",
        "frequency": "Annual (Historical)",
        "category": "Farm-Type & Scale",
    },
    {
        "source_id": "farm_type_balance_sheet",
        "product_id": 32100102,
        "table_number": "32-10-0102-01",
        "label": "Farm financial survey, balance sheet by farm type",
        "frequency": "Biennial",
        "category": "Balance Sheet & Debt",
    },
    {
        "source_id": "balance_sheet",
        "product_id": 32100056,
        "table_number": "32-10-0056-01",
        "label": "Balance sheet of the agricultural sector",
        "frequency": "Annual",
        "category": "Balance Sheet & Debt",
    },
    {
        "source_id": "farm_debt",
        "product_id": 32100051,
        "table_number": "32-10-0051-01",
        "label": "Farm debt outstanding by lender",
        "frequency": "Annual",
        "category": "Balance Sheet & Debt",
    },
    {
        "source_id": "farm_family_income",
        "product_id": 32100213,
        "table_number": "32-10-0213-01",
        "label": "Total income of farm families by source",
        "frequency": "Annual",
        "category": "Farm Family Income",
    },
    {
        "source_id": "census_revenues",
        "product_id": 32100240,
        "table_number": "32-10-0240-01",
        "label": "Operating revenues, Census of Agriculture 2021",
        "frequency": "Census (5-Year)",
        "category": "Sub-Provincial Census",
    },
    {
        "source_id": "census_expenses",
        "product_id": 32100241,
        "table_number": "32-10-0241-01",
        "label": "Operating expenses, Census of Agriculture 2021",
        "frequency": "Census (5-Year)",
        "category": "Sub-Provincial Census",
    },
    {
        "source_id": "census_farm_types",
        "product_id": 32100231,
        "table_number": "32-10-0231-01",
        "label": "Farms classified by farm type, Census of Agriculture 2021",
        "frequency": "Census (5-Year)",
        "category": "Sub-Provincial Census",
    },
    {
        "source_id": "census_other_livestock",
        "product_id": 32100373,
        "table_number": "32-10-0373-01",
        "label": "Other livestock inventories (Goats), Census of Agriculture 2021",
        "frequency": "Census (5-Year)",
        "category": "Sub-Provincial Census",
    },
    {
        "source_id": "census_fruits",
        "product_id": 32100315,
        "table_number": "32-10-0315-01",
        "label": "Fruits (Grapes, Apples, Berries), Census of Agriculture 2021",
        "frequency": "Census (5-Year)",
        "category": "Sub-Provincial Census",
    },
    {
        "source_id": "klems_productivity",
        "product_id": 36100217,
        "table_number": "36-10-0217-01",
        "label": "Multifactor productivity (KLEMS), Agriculture",
        "frequency": "Annual",
        "category": "Forecast Macro & Rates",
    },
    {
        "source_id": "provincial_productivity",
        "product_id": 36100480,
        "table_number": "36-10-0480-01",
        "label": "Provincial labour productivity & real value added, Agriculture",
        "frequency": "Annual",
        "category": "Forecast Macro & Rates",
    },
    {
        "source_id": "fppi_monthly",
        "product_id": 32100098,
        "table_number": "32-10-0098-01",
        "label": "Farm product price index (FPPI), monthly",
        "frequency": "Monthly",
        "category": "Prices & Inflation",
    },
    {
        "source_id": "fipi_quarterly",
        "product_id": 18100258,
        "table_number": "18-10-0258-01",
        "label": "Farm input price index (FIPI), quarterly",
        "frequency": "Quarterly",
        "category": "Prices & Inflation",
    },
    {
        "source_id": "cpi_annual",
        "product_id": 18100005,
        "table_number": "18-10-0005-01",
        "label": "Consumer Price Index, annual average",
        "frequency": "Annual",
        "category": "Prices & Inflation",
    },
]

STATCAN_BY_ID = {t["source_id"]: t for t in STATCAN_TABLES}
STATCAN_BY_PID = {t["product_id"]: t for t in STATCAN_TABLES}
