"""Shared helpers for individual expense deep-dives: matched annual FIPI & OMAFA BRM benchmarks."""

from __future__ import annotations

from typing import Any

from backend.db import query_dicts

# Exact mapping from plain-English expense line names (both Aggregate AES & ATDP Sector)
# to Statistics Canada Table 18-10-0258-01 (Farm Input Price Index) input groups
EXPENSE_TO_FIPI_GROUP: dict[str, str] = {
    # Crop inputs
    "Fertilizers & Lime": "Fertilizer",
    "Fertilizer & Lime": "Fertilizer",
    "Fertilizer": "Fertilizer",
    "Pesticides & Crop Protection": "Pesticides",
    "Pesticides": "Pesticides",
    "Seeds & Plants": "Commercial seed and plant",
    "Commercial Seed": "Commercial seed and plant",
    "Twine, Wire & Containers": "Twine, wire and containers",
    # Livestock & feed
    "Feed, Supplements & Bedding": "Commercial feed",
    "Commercial Feed": "Commercial feed",
    "Livestock Purchases": "Livestock purchases",
    "Vet, Medicine & Breeding": "Animal production",
    "Vet & Breeding Fees": "Animal production",
    # Machinery & energy
    "Machinery & Vehicle Fuel": "Machinery fuel",
    "Machinery Fuel": "Machinery fuel",
    "Machinery Repairs & Licenses": "Machine repairs",
    "Machinery Repairs": "Machine repairs",
    "Building & Fence Repairs": "Buildings",
    "Total Depreciation": "Depreciation on machinery and motor vehicles",
    "Machinery Depreciation": "Depreciation on machinery",
    "Building Depreciation": "Buildings",
    # Insurance & general
    "Farm & Crop Insurance": "Production insurance",
    "Crop & Hail Insurance": "Production insurance",
    "Stabilization Premiums": "Stabilization premiums",
    "Heating & Drying Fuel": "Machinery fuel",
    "Heating Fuel": "Machinery fuel",
    "Salaries & Wages": "General business costs",
    "Cash Wages & Room/Board": "General business costs",
    "Family Wages": "General business costs",
    "Non-Family Wages": "General business costs",
    "Land, Building & Quota Rent": "General business costs",
    "Cash Land Rent": "General business costs",
    "Share Rent": "General business costs",
    "Interest & Bank Charges": "General business costs",
    "Interest on Debt": "General business costs",
    "Custom Work & Machine Rental": "General business costs",
    "Custom Work": "General business costs",
    "Property Taxes": "General business costs",
    "Electricity": "General business costs",
    "Business Insurance": "General business costs",
    "Legal & Accounting": "General business costs",
    "Marketing & Elevating Fees": "General business costs",
}


def get_annual_fipi_series(geo: str) -> dict[str, list[dict[str, Any]]]:
    """Return annual average FIPI index (2012=100) per input_group for the province (fallback CA)."""
    rows = query_dicts(
        """
        SELECT input_group, year, AVG(index_value) AS index_value
        FROM fipi_quarterly
        WHERE geo_code = ? AND index_value IS NOT NULL
        GROUP BY input_group, year
        ORDER BY input_group, year
        """,
        [geo],
    )
    if not rows and geo != "CA":
        rows = query_dicts(
            """
            SELECT input_group, year, AVG(index_value) AS index_value
            FROM fipi_quarterly
            WHERE geo_code = 'CA' AND index_value IS NOT NULL
            GROUP BY input_group, year
            ORDER BY input_group, year
            """
        )
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["input_group"], []).append(
            {"year": int(r["year"]), "index_value": round(float(r["index_value"]), 2)}
        )
    return out


def get_omafa_brm_benchmarks(farm_type: str | None = None) -> dict[str, Any]:
    """Return OMAFA Ontario Farm Financial Analysis sub-commodity benchmarks (2012-2024)."""
    rows = query_dicts(
        """
        SELECT slug, sub_commodity, farm_type, description, year, farm_count, metric, pct_of_revenue
        FROM omafa_subcommodity_benchmarks
        ORDER BY sub_commodity, year, metric
        """
    )
    if not rows:
        return {"available": False, "sub_commodities": []}

    by_slug: dict[str, dict[str, Any]] = {}
    for r in rows:
        slug = r["slug"]
        entry = by_slug.setdefault(
            slug,
            {
                "slug": slug,
                "sub_commodity": r["sub_commodity"],
                "farm_type": r["farm_type"],
                "description": r["description"],
                "matches_sector": (farm_type is not None and farm_type != "All Farm Types" and r["farm_type"] == farm_type),
                "years": {},
            },
        )
        yr = int(r["year"])
        ym = entry["years"].setdefault(yr, {"year": yr, "farm_count": r["farm_count"], "metrics": {}})
        ym["metrics"][r["metric"]] = r["pct_of_revenue"]

    sub_list = []
    for entry in by_slug.values():
        yr_list = [entry["years"][y] for y in sorted(entry["years"].keys())]
        sub_list.append(
            {
                "slug": entry["slug"],
                "sub_commodity": entry["sub_commodity"],
                "farm_type": entry["farm_type"],
                "description": entry["description"],
                "matches_sector": entry["matches_sector"],
                "history": yr_list,
            }
        )
    sub_list.sort(key=lambda x: (0 if x["matches_sector"] else 1, x["sub_commodity"]))
    return {"available": True, "sub_commodities": sub_list}
