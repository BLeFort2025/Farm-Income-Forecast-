"""Phase 2 Farm Income Forecasting, Real-Time Shock Modeling & Ontario Enterprise Budgets Router."""

from __future__ import annotations

import csv
import io
import threading
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend.db import query_dicts
from backend.forecast_engine.baseline import build_all_provincial_baselines
from backend.forecast_engine.enterprise_budgets import (
    EnterpriseStressRequest,
    get_enterprise_catalog,
    stress_test_enterprise_budget,
)
from backend.forecast_engine.shocks import SCENARIO_PRESETS, ShockRequest, simulate_forecast
from pipeline.config import DB_PATH

router = APIRouter(prefix="/api/forecast", tags=["forecast"])

_BASELINE_LOCK = threading.Lock()
_BASELINE_CACHE: dict[str, Any] = {"mtime": 0.0, "data": None}


def get_cached_baseline() -> dict[str, Any]:
    """Return cached 10-year provincial baseline, auto-rebuilding only if farm_income.duckdb changes."""
    mtime = DB_PATH.stat().st_mtime if DB_PATH.exists() else 0.0
    with _BASELINE_LOCK:
        if _BASELINE_CACHE["data"] is None or _BASELINE_CACHE["mtime"] != mtime:
            _BASELINE_CACHE["data"] = build_all_provincial_baselines(horizon=10)
            _BASELINE_CACHE["mtime"] = mtime
        return _BASELINE_CACHE["data"]


@router.get("/baseline")
def get_forecast_baseline(
    geo: str = Query("CA"),
    horizon: int = Query(5, ge=5, le=10),
    basis: str = Query("nominal", pattern="^(nominal|real)$"),
    rate_path_mode: str = Query("neutral_tp_blend", pattern="^(neutral_tp_blend|spot_hold)$"),
) -> dict[str, Any]:
    """Return empirical baseline trajectory (2015–2025 actuals + 2026 nowcast + 2027–2030/35) with MC bands."""
    try:
        base = get_cached_baseline()
        req = ShockRequest(geo=geo, horizon=horizon, basis=basis, rate_path_mode=rate_path_mode)
        return simulate_forecast(base, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/simulate")
def run_forecast_simulation(req: ShockRequest) -> dict[str, Any]:
    """Evaluate real-time macro, input, price, tariff, FX, BRM & COP shocks (<40 ms)."""
    try:
        base = get_cached_baseline()
        return simulate_forecast(base, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/presets")
def get_forecast_presets() -> dict[str, Any]:
    """Return strictly partitioned Prospective 2026/2027+ Shocks vs 2025 Historical Counterfactuals."""
    return {
        "prospective": [p for p in SCENARIO_PRESETS if p["regime"] == "prospective_2026"],
        "historical_counterfactuals": [
            p for p in SCENARIO_PRESETS if p["regime"] == "historical_2025_counterfactual"
        ],
        "all": SCENARIO_PRESETS,
    }


@router.get("/markets")
def get_market_and_macro_signals() -> dict[str, Any]:
    """Return live BoC rates, optional USD-normalized CBOT/CME futures, and World Bank Pink Sheet benchmarks."""
    base = get_cached_baseline()
    futures = query_dicts("SELECT * FROM market_futures ORDER BY contract_group, symbol")

    # Latest World Bank Pink Sheet fertilizer & energy benchmarks (with YoY comparison)
    wb_latest = query_dicts(
        """
        WITH ranked AS (
            SELECT commodity, unit, ref_date, price_usd,
                   ROW_NUMBER() OVER (PARTITION BY commodity ORDER BY ref_date DESC) AS rn
            FROM world_bank_fertilizer
        ),
        cur AS (SELECT commodity, unit, ref_date, price_usd FROM ranked WHERE rn = 1),
        prev AS (SELECT commodity, price_usd AS price_1y_ago FROM ranked WHERE rn = 13)
        SELECT c.commodity, c.unit, c.ref_date, c.price_usd,
               ROUND((c.price_usd - p.price_1y_ago) / NULLIF(p.price_1y_ago, 0) * 100.0, 2) AS yoy_pct
        FROM cur c
        LEFT JOIN prev p ON c.commodity = p.commodity
        ORDER BY c.commodity
        """
    )

    return {
        "boc_rates": base["boc_latest"],
        "futures": futures,
        "world_bank": wb_latest,
        "futures_unit_note": "CBOT grains (ZC=F, ZS=F, ZW=F) and CME livestock (LE=F, HE=F) quoted in US cents (USX) are automatically divided by 100 to USD/bu and USD/lb.",
    }


@router.get("/enterprise-budgets")
def list_enterprise_budgets() -> dict[str, Any]:
    """List live OMAFA crop/livestock calculators and curated Ontario crop benchmarks with vintage tags."""
    base = get_cached_baseline()
    live_prime = float(base["boc_latest"].get("V80691311", {}).get("value", 4.95))
    return {
        "live_prime_pct": round(live_prime, 2),
        "budgets": get_enterprise_catalog(),
    }


@router.post("/enterprise-budgets/stress")
def run_enterprise_budget_stress(req: EnterpriseStressRequest) -> dict[str, Any]:
    """Stress-test an Ontario per-acre or per-head enterprise budget with 100% line-item reconciliation."""
    try:
        base = get_cached_baseline()
        live_prime = float(base["boc_latest"].get("V80691311", {}).get("value", 4.95))
        on_ardl = base["opex_2026"]["ON"]["ardl"]
        on_eff_rate = float(on_ardl.get("eff_rate_now_pct", 5.10))
        on_yr1_pt = float(on_ardl.get("b2", 0.422)) + float(on_ardl.get("b3", 0.003))
        return stress_test_enterprise_budget(
            req,
            live_prime_pct=live_prime,
            live_ontario_eff_rate_pct=on_eff_rate,
            live_ontario_yr1_passthrough=on_yr1_pt,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/export/csv")
def export_simulation_csv(req: ShockRequest) -> StreamingResponse:
    """Export baseline vs shocked forecast trajectory and attribution bridge as a clean CSV."""
    try:
        base = get_cached_baseline()
        sim = simulate_forecast(base, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            f"OFA Canadian Farm Income Explorer — Phase 2 Forecast & Shock Export | "
            f"Geo: {sim['geo_name']} ({sim['geo']}) | Horizon: {sim['horizon']} yrs | Basis: {sim['basis']} | Mode: {sim['anchor_mode']}"
        ]
    )
    writer.writerow(
        [
            "Year",
            "Baseline_FCR_CAD",
            "Shocked_FCR_CAD",
            "Baseline_OpEx_CAD",
            "Shocked_OpEx_CAD",
            "Baseline_NCI_CAD",
            "Shocked_NCI_CAD",
            "NCI_Delta_CAD",
            "Baseline_RNI_CAD",
            "Shocked_RNI_CAD",
            "RNI_Delta_CAD",
            "Baseline_TNI_CAD",
            "Shocked_TNI_CAD",
            "Baseline_DSCR",
            "Shocked_DSCR",
            "Baseline_FFSC_Zone",
            "Shocked_FFSC_Zone",
            "Baseline_DAR_Pct",
            "Shocked_DAR_Pct",
            "Baseline_Prob_DSCR_Below_110_Pct",
            "Shocked_Prob_DSCR_Below_110_Pct",
            "BRM_Offset_CAD",
            "APP_Interest_Savings_CAD",
            "AgriStability_Fee_Delta_CAD",
            "COP_PassThrough_CAD",
            "Interest_Impact_CAD",
        ]
    )
    for b, s in zip(sim["baseline_series"], sim["shocked_series"]):
        a = s["attribution"]
        writer.writerow(
            [
                b["year"],
                b["fcr"],
                s["fcr"],
                b["opex"],
                s["opex"],
                b["nci"],
                s["nci"],
                a["nci_delta"],
                b["rni"],
                s["rni"],
                a["rni_delta"],
                b["tni"],
                s["tni"],
                b["dscr"],
                s["dscr"],
                b.get("solvency_zone", ""),
                s.get("solvency_zone", ""),
                b.get("dar_pct", ""),
                s.get("dar_pct", ""),
                b.get("prob_dscr_below_110_pct", b["distress_pct"]),
                s.get("prob_dscr_below_110_pct", s["distress_pct"]),
                a["brm_offset_delta"],
                a.get("app_interest_savings_delta", 0.0),
                a.get("agristability_fee_delta", 0.0),
                a["cop_passthrough_delta"],
                a["interest_cost_delta"],
            ]
        )

    buf.seek(0)
    fname = f"ofa_farm_income_forecast_{sim['geo']}_{sim['horizon']}yr_{sim['basis']}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
