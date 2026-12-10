"""Executive Farm Income Overview, Accounting Bridge, Value Added, and YoY Driver Attribution."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from backend.db import query_dicts

router = APIRouter(prefix="/api", tags=["overview"])


def _val_col(basis: str) -> str:
    return "value_real" if basis == "real" else "value_nominal"


@router.get("/overview")
def get_overview(
    geo: str = Query("CA"),
    compare_geo: str | None = Query(None),
    year: int = Query(2025),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
    full_history: bool = Query(False),
) -> dict[str, Any]:
    vcol = _val_col(basis)
    min_year = 1926 if full_history else 1971

    # Core Net Farm Income series for primary geo
    nfi_rows = query_dicts(
        f"""
        SELECT year, component, {vcol} AS val
        FROM net_farm_income
        WHERE geo_code = ? AND year >= ?
        ORDER BY year
        """,
        [geo, min_year],
    )
    by_year: dict[int, dict[str, float | None]] = {}
    for r in nfi_rows:
        by_year.setdefault(int(r["year"]), {})[r["component"]] = r["val"]

    # Value added series
    va_rows = query_dicts(
        f"""
        SELECT year, component, {vcol} AS val
        FROM value_added
        WHERE geo_code = ? AND year >= ?
        ORDER BY year
        """,
        [geo, max(1981, min_year)],
    )
    va_by_year: dict[int, dict[str, float | None]] = {}
    for r in va_rows:
        va_by_year.setdefault(int(r["year"]), {})[r["component"]] = r["val"]

    # Cash receipts category split (Crops, Livestock, Direct Payments)
    cr_rows = query_dicts(
        f"""
        SELECT year, raw_commodity, {vcol} AS val
        FROM cash_receipts_annual
        WHERE geo_code = ?
          AND raw_commodity IN (
            'Total farm cash receipts',
            'Total crop receipts',
            'Total livestock and livestock product receipts',
            'Total direct payments'
          )
          AND year >= 1971
        ORDER BY year
        """,
        [geo],
    )
    cr_by_year: dict[int, dict[str, float | None]] = {}
    for r in cr_rows:
        cr_by_year.setdefault(int(r["year"]), {})[r["raw_commodity"]] = r["val"]

    def get_metric(yr: int, key: str) -> float | None:
        if key == "nva":
            return va_by_year.get(yr, {}).get("Net value added")
        if key == "gva":
            return va_by_year.get(yr, {}).get("Gross value added")
        if key == "crops":
            return cr_by_year.get(yr, {}).get("Total crop receipts")
        if key == "livestock":
            return cr_by_year.get(yr, {}).get("Total livestock and livestock product receipts")
        if key == "direct_payments":
            return cr_by_year.get(yr, {}).get("Total direct payments")
        if key == "market_cash_income":
            nci = by_year.get(yr, {}).get("Net cash income")
            dp = cr_by_year.get(yr, {}).get("Total direct payments")
            return (nci - dp) if (nci is not None and dp is not None) else None
        if key == "operating_margin":
            fcr = by_year.get(yr, {}).get("Cash receipts, total")
            nci = by_year.get(yr, {}).get("Net cash income")
            return (nci / fcr * 100.0) if (fcr and nci is not None) else None
        if key == "expense_ratio":
            fcr = by_year.get(yr, {}).get("Cash receipts, total")
            opex = by_year.get(yr, {}).get("Operating expenses after rebates")
            return (opex / fcr * 100.0) if (fcr and opex is not None) else None
        return by_year.get(yr, {}).get(key)

    def build_kpi(label: str, key: str, unit: str = "currency") -> dict[str, Any]:
        curr = get_metric(year, key)
        prior = get_metric(year - 1, key)
        five_vals = [get_metric(y, key) for y in range(year - 5, year)]
        five_vals_clean = [v for v in five_vals if v is not None]
        avg_5 = sum(five_vals_clean) / len(five_vals_clean) if five_vals_clean else None
        yoy_diff = (curr - prior) if (curr is not None and prior is not None) else None
        yoy_pct = (yoy_diff / abs(prior) * 100.0) if (yoy_diff is not None and prior and abs(prior) > 1) else None
        vs_5yr_pct = ((curr - avg_5) / abs(avg_5) * 100.0) if (curr is not None and avg_5 and abs(avg_5) > 1) else None
        return {
            "key": key,
            "label": label,
            "unit": unit,
            "current": curr,
            "prior": prior,
            "five_year_avg": avg_5,
            "yoy_diff": yoy_diff,
            "yoy_pct": yoy_pct,
            "vs_5yr_pct": vs_5yr_pct,
        }

    kpis = {
        "nci": build_kpi("Net Cash Income", "Net cash income"),
        "rni": build_kpi("Realized Net Income", "Realized net income"),
        "tni": build_kpi("Total Net Income", "Net income, total"),
        "nva": build_kpi("Net Value Added", "nva"),
        "fcr": build_kpi("Total Farm Cash Receipts", "Cash receipts, total"),
        "opex": build_kpi("Operating Expenses (After Rebates)", "Operating expenses after rebates"),
        "direct_payments": build_kpi("Direct Program Payments", "direct_payments"),
        "market_cash_income": build_kpi("Market Cash Income (Excl. Programs)", "market_cash_income"),
        "operating_margin": build_kpi("Cash Operating Margin", "operating_margin", unit="percent"),
        "expense_ratio": build_kpi("Operating Expense Ratio", "expense_ratio", unit="percent"),
    }

    # Accounting waterfall for selected year
    crops = get_metric(year, "crops") or 0.0
    livestock = get_metric(year, "livestock") or 0.0
    dp = get_metric(year, "direct_payments") or 0.0
    fcr = get_metric(year, "Cash receipts, total") or 0.0
    opex = get_metric(year, "Operating expenses after rebates") or 0.0
    nci = get_metric(year, "Net cash income") or 0.0
    iik = get_metric(year, "Income-in-kind") or 0.0
    dep = get_metric(year, "Depreciation charges") or 0.0
    rni = get_metric(year, "Realized net income") or 0.0
    vic = get_metric(year, "Value of inventory change") or 0.0
    tni = get_metric(year, "Net income, total") or 0.0

    accounting_waterfall = [
        {"label": "Crop Receipts", "value": crops, "kind": "add", "drill": "commodities"},
        {"label": "Livestock Receipts", "value": livestock, "kind": "add", "drill": "commodities"},
        {"label": "Direct Payments", "value": dp, "kind": "program", "drill": "commodities"},
        {"label": "Total Cash Receipts", "value": fcr, "kind": "subtotal", "drill": "commodities"},
        {"label": "Operating Expenses", "value": -opex, "kind": "subtract", "drill": "expenses"},
        {"label": "Net Cash Income", "value": nci, "kind": "total", "drill": "drivers"},
        {"label": "Income-in-Kind", "value": iik, "kind": "add", "drill": "overview"},
        {"label": "Depreciation", "value": -dep, "kind": "subtract", "drill": "expenses"},
        {"label": "Realized Net Income", "value": rni, "kind": "subtotal", "drill": "drivers"},
        {"label": "Inventory Change", "value": vic, "kind": "add" if vic >= 0 else "subtract", "drill": "overview"},
        {"label": "Total Net Income", "value": tni, "kind": "total", "drill": "drivers"},
    ]

    # Value added distribution for selected year
    va_y = va_by_year.get(year, {})
    value_added_breakdown = {
        "total_production": va_y.get("Total value of production"),
        "input_expenses": va_y.get("Expenses on inputs"),
        "business_taxes": va_y.get("Business taxes"),
        "gross_value_added": va_y.get("Gross value added"),
        "depreciation": va_y.get("Depreciation"),
        "net_value_added": va_y.get("Net value added"),
        "distribution": [
            {"label": "Unincorporated Operator Returns", "value": va_y.get("Unincorporated operator returns")},
            {"label": "Corporation Profits", "value": va_y.get("Corporation profits")},
            {"label": "Non-Family Wages", "value": va_y.get("Non-family wages")},
            {"label": "Family Wages", "value": va_y.get("Family wages")},
            {"label": "Interest Paid", "value": va_y.get("Interest")},
            {"label": "Rent to Non-Operators", "value": va_y.get("Cash and share rent to non-operators")},
        ],
    }

    # Historical time series
    all_years = sorted(y for y in by_year.keys() if y >= min_year)
    history = []
    for y in all_years:
        fcr_y = by_year[y].get("Cash receipts, total")
        opex_y = by_year[y].get("Operating expenses after rebates")
        nci_y = by_year[y].get("Net cash income")
        dp_y = cr_by_year.get(y, {}).get("Total direct payments")
        history.append(
            {
                "year": y,
                "fcr": fcr_y,
                "opex": opex_y,
                "nci": nci_y,
                "rni": by_year[y].get("Realized net income"),
                "tni": by_year[y].get("Net income, total"),
                "nva": va_by_year.get(y, {}).get("Net value added"),
                "direct_payments": dp_y,
                "market_cash_income": (nci_y - dp_y) if (nci_y is not None and dp_y is not None) else None,
                "operating_margin": (nci_y / fcr_y * 100.0) if (fcr_y and nci_y is not None) else None,
            }
        )

    # Optional compare_geo history & latest summary
    compare_payload = None
    if compare_geo and compare_geo != geo:
        cmp_rows = query_dicts(
            f"""
            SELECT year, component, {vcol} AS val
            FROM net_farm_income
            WHERE geo_code = ? AND year >= ?
            ORDER BY year
            """,
            [compare_geo, min_year],
        )
        cmp_by_y: dict[int, dict[str, float | None]] = {}
        for r in cmp_rows:
            cmp_by_y.setdefault(int(r["year"]), {})[r["component"]] = r["val"]
        cmp_va = query_dicts(
            f"SELECT year, {vcol} AS val FROM value_added WHERE geo_code = ? AND component = 'Net value added' AND year >= ?",
            [compare_geo, max(1981, min_year)],
        )
        cmp_va_map = {int(r["year"]): r["val"] for r in cmp_va}
        compare_payload = {
            "geo_code": compare_geo,
            "current": {
                "nci": cmp_by_y.get(year, {}).get("Net cash income"),
                "rni": cmp_by_y.get(year, {}).get("Realized net income"),
                "tni": cmp_by_y.get(year, {}).get("Net income, total"),
                "nva": cmp_va_map.get(year),
                "fcr": cmp_by_y.get(year, {}).get("Cash receipts, total"),
                "opex": cmp_by_y.get(year, {}).get("Operating expenses after rebates"),
            },
            "history": [
                {
                    "year": y,
                    "nci": cmp_by_y.get(y, {}).get("Net cash income"),
                    "rni": cmp_by_y.get(y, {}).get("Realized net income"),
                    "tni": cmp_by_y.get(y, {}).get("Net income, total"),
                    "nva": cmp_va_map.get(y),
                    "fcr": cmp_by_y.get(y, {}).get("Cash receipts, total"),
                    "operating_margin": (
                        cmp_by_y[y]["Net cash income"] / cmp_by_y[y]["Cash receipts, total"] * 100.0
                        if cmp_by_y.get(y, {}).get("Cash receipts, total")
                        and cmp_by_y.get(y, {}).get("Net cash income") is not None
                        else None
                    ),
                }
                for y in sorted(cmp_by_y.keys())
            ],
        }

    # Latest quarterly YTD pulse (2026 Q1-Q3 vs 2025 Q1-Q3)
    latest_q = query_dicts(
        """
        SELECT MAX(year) AS max_yr,
               MAX(CASE WHEN year = (SELECT MAX(year) FROM cash_receipts_quarterly) THEN quarter END) AS max_q
        FROM cash_receipts_quarterly
        """
    )[0]
    ytd_pulse = None
    if latest_q and latest_q["max_yr"] and latest_q["max_q"]:
        my, mq = int(latest_q["max_yr"]), int(latest_q["max_q"])
        q_rows = query_dicts(
            """
            SELECT year, raw_commodity, SUM(value_nominal) AS ytd_val
            FROM cash_receipts_quarterly
            WHERE geo_code = ?
              AND year IN (?, ?)
              AND quarter <= ?
              AND raw_commodity IN (
                'Total farm cash receipts',
                'Total crop receipts',
                'Total livestock and livestock product receipts',
                'Total receipts from direct payments'
              )
            GROUP BY year, raw_commodity
            """,
            [geo, my, my - 1, mq],
        )
        q_map: dict[tuple[int, str], float] = {(int(r["year"]), r["raw_commodity"]): float(r["ytd_val"] or 0.0) for r in q_rows}
        ytd_items = []
        for raw, lbl in [
            ("Total farm cash receipts", "Total Farm Cash Receipts"),
            ("Total crop receipts", "Crop Receipts"),
            ("Total livestock and livestock product receipts", "Livestock Receipts"),
            ("Total receipts from direct payments", "Direct Payments"),
        ]:
            cur_v = q_map.get((my, raw))
            pri_v = q_map.get((my - 1, raw))
            diff = (cur_v - pri_v) if (cur_v is not None and pri_v is not None) else None
            pct = (diff / abs(pri_v) * 100.0) if (diff is not None and pri_v and abs(pri_v) > 1) else None
            ytd_items.append({"label": lbl, "current": cur_v, "prior": pri_v, "diff": diff, "pct": pct})
        ytd_pulse = {
            "year": my,
            "prior_year": my - 1,
            "through_quarter": mq,
            "period_label": f"Q1–Q{mq} {my} vs. Q1–Q{mq} {my - 1}",
            "items": ytd_items,
        }

    return {
        "geo": geo,
        "year": year,
        "basis": basis,
        "kpis": kpis,
        "accounting_waterfall": accounting_waterfall,
        "value_added": value_added_breakdown,
        "history": history,
        "compare": compare_payload,
        "ytd_pulse": ytd_pulse,
    }


@router.get("/drivers")
def get_driver_attribution(
    geo: str = Query("CA"),
    year: int = Query(2025),
    compare_to: str = Query("prior"),  # 'prior' | '5yr_avg' | YYYY
    measure: str = Query("nci", pattern="^(nci|rni|tni)$"),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
    top_n: int = Query(5, ge=3, le=12),
) -> dict[str, Any]:
    """100%-reconciled variance waterfall decomposing exact drivers of farm income change."""
    vcol = _val_col(basis)
    measure_map = {
        "nci": ("Net cash income", "Net Cash Income"),
        "rni": ("Realized net income", "Realized Net Income"),
        "tni": ("Net income, total", "Total Net Income"),
    }
    comp_name, measure_label = measure_map[measure]

    if compare_to == "prior":
        base_years = [year - 1]
        base_label = str(year - 1)
    elif compare_to == "5yr_avg":
        base_years = list(range(year - 5, year))
        base_label = f"{year - 5}–{year - 1} Avg"
    else:
        try:
            byr = int(compare_to)
            base_years = [byr]
            base_label = str(byr)
        except ValueError:
            base_years = [year - 1]
            base_label = str(year - 1)

    placeholders = ",".join("?" for _ in base_years)

    # Top-level Net Farm Income components
    nfi_curr = {
        r["component"]: float(r["val"] or 0.0)
        for r in query_dicts(
            f"SELECT component, {vcol} AS val FROM net_farm_income WHERE geo_code = ? AND year = ?",
            [geo, year],
        )
    }
    nfi_base = {
        r["component"]: float(r["val"] or 0.0)
        for r in query_dicts(
            f"""
            SELECT component, AVG({vcol}) AS val
            FROM net_farm_income
            WHERE geo_code = ? AND year IN ({placeholders})
            GROUP BY component
            """,
            [geo, *base_years],
        )
    }

    start_val = nfi_base.get(comp_name, 0.0)
    end_val = nfi_curr.get(comp_name, 0.0)
    net_change = end_val - start_val

    # Commodity receipt changes (use leaf commodities — excluding subtotals that double count)
    # Specifically: in 32-10-0045-01, every leaf item under Crops/Livestock/Direct Payments is additive
    cr_curr = query_dicts(
        f"""
        SELECT raw_commodity, commodity, category, subgroup, depth, is_leaf, {vcol} AS val
        FROM cash_receipts_annual
        WHERE geo_code = ? AND year = ?
        """,
        [geo, year],
    )
    cr_base = query_dicts(
        f"""
        SELECT raw_commodity, AVG({vcol}) AS val
        FROM cash_receipts_annual
        WHERE geo_code = ? AND year IN ({placeholders})
        GROUP BY raw_commodity
        """,
        [geo, *base_years],
    )
    cr_base_map = {r["raw_commodity"]: float(r["val"] or 0.0) for r in cr_base}
    cr_curr_map = {r["raw_commodity"]: float(r["val"] or 0.0) for r in cr_curr}

    # Category totals for guaranteed 100% reconciliation
    cat_totals = {
        "Crops": (
            cr_curr_map.get("Total crop receipts", 0.0) - cr_base_map.get("Total crop receipts", 0.0)
        ),
        "Livestock": (
            cr_curr_map.get("Total livestock and livestock product receipts", 0.0)
            - cr_base_map.get("Total livestock and livestock product receipts", 0.0)
        ),
        "Direct Payments": (
            cr_curr_map.get("Total direct payments", 0.0) - cr_base_map.get("Total direct payments", 0.0)
        ),
    }

    # Build full line-item lists for Crops, Livestock, Direct Payments using StatCan leaf rows
    crop_movers = []
    lvst_movers = []
    dp_movers = []
    for r in cr_curr:
        if not r["is_leaf"]:
            continue
        cur_v = float(r["val"] or 0.0)
        bas_v = cr_base_map.get(r["raw_commodity"], 0.0)
        diff = cur_v - bas_v
        entry = {
            "name": r["commodity"],
            "raw_name": r["raw_commodity"],
            "bucket": r["category"],
            "subgroup": r["subgroup"],
            "base": bas_v,
            "current": cur_v,
            "raw_diff": diff,
            "income_impact": diff,
            "pct_change": (diff / abs(bas_v) * 100.0) if abs(bas_v) > 1 else None,
        }
        if r["category"] == "Crops":
            crop_movers.append(entry)
        elif r["category"] == "Livestock":
            lvst_movers.append(entry)
        elif r["category"] == "Direct Payments":
            dp_movers.append(entry)

    # Canonical after-rebate operating expense movers (impact on income is NEGATIVE of expense increase!)
    ex_curr = query_dicts(
        f"""
        SELECT raw_item, item, pillar, {vcol} AS val
        FROM operating_expenses
        WHERE geo_code = ? AND year = ? AND is_canonical_after_rebates = TRUE
        """,
        [geo, year],
    )
    ex_base = query_dicts(
        f"""
        SELECT raw_item, AVG({vcol}) AS val
        FROM operating_expenses
        WHERE geo_code = ? AND year IN ({placeholders}) AND is_canonical_after_rebates = TRUE
        GROUP BY raw_item
        """,
        [geo, *base_years],
    )
    ex_base_map = {r["raw_item"]: float(r["val"] or 0.0) for r in ex_base}
    total_opex_diff = nfi_curr.get("Operating expenses after rebates", 0.0) - nfi_base.get(
        "Operating expenses after rebates", 0.0
    )

    exp_movers = []
    for r in ex_curr:
        cur_v = float(r["val"] or 0.0)
        bas_v = ex_base_map.get(r["raw_item"], 0.0)
        diff = cur_v - bas_v
        exp_movers.append(
            {
                "name": r["item"],
                "raw_name": r["raw_item"],
                "bucket": "Operating Expenses",
                "subgroup": r["pillar"],
                "base": bas_v,
                "current": cur_v,
                "raw_diff": diff,
                "income_impact": -diff,  # Rising cost reduces net income
                "pct_change": (diff / abs(bas_v) * 100.0) if abs(bas_v) > 1 else None,
            }
        )

    def pick_top_with_residual(items: list[dict], target_total_impact: float, other_label: str, bucket: str, limit: int):
        ranked = sorted(items, key=lambda x: abs(x["income_impact"]), reverse=True)
        picked = [x for x in ranked[:limit] if abs(x["income_impact"]) >= 500_000]
        picked_sum = sum(x["income_impact"] for x in picked)
        residual = target_total_impact - picked_sum
        steps = [
            {
                "label": x["name"],
                "bucket": bucket,
                "impact": x["income_impact"],
                "kind": "positive" if x["income_impact"] >= 0 else "negative",
            }
            for x in picked
        ]
        if abs(residual) >= 1000:
            steps.append(
                {
                    "label": other_label,
                    "bucket": bucket,
                    "impact": residual,
                    "kind": "positive" if residual >= 0 else "negative",
                }
            )
        return steps

    steps: list[dict[str, Any]] = [
        {"label": f"{base_label} {measure_label}", "bucket": "Baseline", "impact": start_val, "kind": "start"}
    ]
    steps.extend(pick_top_with_residual(crop_movers, cat_totals["Crops"], "Other Crops", "Crops", top_n))
    steps.extend(pick_top_with_residual(lvst_movers, cat_totals["Livestock"], "Other Livestock", "Livestock", max(3, top_n - 1)))

    # Direct payments as a crisp block (either top 2 + other, or single clean bar if small)
    if abs(cat_totals["Direct Payments"]) >= 1_000_000:
        steps.extend(
            pick_top_with_residual(dp_movers, cat_totals["Direct Payments"], "Other Program Payments", "Direct Payments", 2)
        )
    elif abs(cat_totals["Direct Payments"]) >= 1000:
        steps.append(
            {
                "label": "Direct Program Payments",
                "bucket": "Direct Payments",
                "impact": cat_totals["Direct Payments"],
                "kind": "positive" if cat_totals["Direct Payments"] >= 0 else "negative",
            }
        )

    steps.extend(
        pick_top_with_residual(exp_movers, -total_opex_diff, "Other Operating Expenses", "Operating Expenses", top_n)
    )

    if measure in ("rni", "tni"):
        iik_diff = nfi_curr.get("Income-in-kind", 0.0) - nfi_base.get("Income-in-kind", 0.0)
        dep_diff = nfi_curr.get("Depreciation charges", 0.0) - nfi_base.get("Depreciation charges", 0.0)
        if abs(iik_diff) >= 1000:
            steps.append(
                {"label": "Income-in-Kind", "bucket": "Non-Cash", "impact": iik_diff, "kind": "positive" if iik_diff >= 0 else "negative"}
            )
        if abs(dep_diff) >= 1000:
            steps.append(
                {"label": "Depreciation", "bucket": "Non-Cash", "impact": -dep_diff, "kind": "positive" if -dep_diff >= 0 else "negative"}
            )
    if measure == "tni":
        vic_diff = nfi_curr.get("Value of inventory change", 0.0) - nfi_base.get("Value of inventory change", 0.0)
        steps.append(
            {"label": "Value of Inventory Change", "bucket": "Inventory", "impact": vic_diff, "kind": "positive" if vic_diff >= 0 else "negative"}
        )

    # Reconcile any sub-million rounding residue (e.g. if minor suppressed lines exist)
    driver_steps = [s for s in steps if s["kind"] not in ("start", "end")]
    reconciled_sum = sum(s["impact"] for s in driver_steps)
    rounding_gap = net_change - reconciled_sum
    if abs(rounding_gap) >= 1000:
        steps.append(
            {
                "label": "Other / Rounding Adjustment",
                "bucket": "Adjustment",
                "impact": rounding_gap,
                "kind": "positive" if rounding_gap >= 0 else "negative",
            }
        )

    steps.append({"label": f"{year} {measure_label}", "bucket": "Result", "impact": end_val, "kind": "end"})

    # Net-Score summary strip
    all_driver_impacts = [s["impact"] for s in steps if s["kind"] in ("positive", "negative")]
    total_positive = sum(x for x in all_driver_impacts if x > 0)
    total_negative = sum(x for x in all_driver_impacts if x < 0)

    # Pillar summary (Crops / Livestock / Direct Payments / Operating Expenses / Non-cash)
    pillar_summary = [
        {"label": "Crop Receipts", "impact": cat_totals["Crops"]},
        {"label": "Livestock Receipts", "impact": cat_totals["Livestock"]},
        {"label": "Direct Payments", "impact": cat_totals["Direct Payments"]},
        {"label": "Operating Expenses (Inverse)", "impact": -total_opex_diff},
    ]
    if measure in ("rni", "tni"):
        pillar_summary.append(
            {
                "label": "Depreciation & Income-in-Kind",
                "impact": (nfi_curr.get("Income-in-kind", 0.0) - nfi_base.get("Income-in-kind", 0.0))
                - (nfi_curr.get("Depreciation charges", 0.0) - nfi_base.get("Depreciation charges", 0.0)),
            }
        )
    if measure == "tni":
        pillar_summary.append(
            {
                "label": "Inventory Change",
                "impact": nfi_curr.get("Value of inventory change", 0.0) - nfi_base.get("Value of inventory change", 0.0),
            }
        )

    full_line_items = sorted(
        [*crop_movers, *lvst_movers, *dp_movers, *exp_movers],
        key=lambda x: abs(x["income_impact"]),
        reverse=True,
    )

    return {
        "geo": geo,
        "year": year,
        "compare_label": base_label,
        "measure": measure,
        "measure_label": measure_label,
        "basis": basis,
        "start_value": start_val,
        "end_value": end_val,
        "net_change": net_change,
        "net_change_pct": (net_change / abs(start_val) * 100.0) if abs(start_val) > 1 else None,
        "total_positive_drivers": total_positive,
        "total_negative_drags": total_negative,
        "reconciliation_check": round((start_val + total_positive + total_negative) - end_val, 2),
        "pillar_summary": pillar_summary,
        "waterfall_steps": steps,
        "full_line_items": full_line_items,
    }
