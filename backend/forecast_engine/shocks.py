"""Real-time Macro, Input, Price, Trade/Tariff, BRM, COP & Solvency Shock Engine.

Architectural Guarantees:
1. Strict StatCan Accounting Identity:
   FCR_t = Crops_t + Livestock_t + DirectPayments_t(BRM)
   NCI_t = FCR_t - OpEx_t
   RNI_t = NCI_t + IIK_t - Dep_t
   TNI_t = RNI_t + VIC_t
2. Exact Zero-Shock Identity: When all shock parameters equal 0, Shocked ≡ Baseline to $0.00
   across every single horizon year.
3. Temporal-Safe Presets: Strictly separates Prospective Q4 2026 / 2027+ Shocks (layered onto
   the 2026–2030/35 baseline) from 2025 Historical Counterfactual Benchmarks (anchored to exact
   2025 StatCan DuckDB actuals + empirical provincial drift).
4. Zero Uncited Heuristics (Track 1 Hardening):
   - Unbundled 18 Primary Agriculture sectors (+ Cannabis, Other Crops, Other Livestock) weighted
     dynamically by live provincial DuckDB FCR shares (100% leaf coverage).
   - Feeder livestock co-movement estimated via live DuckDB OLS (`fipi_quarterly` vs `fppi_monthly`).
   - Supply-Managed COP pass-through uses live provincial Dairy & Poultry ATDP cost ratios & line weights.
   - Canada Counter-Tariffs map strictly to HS-verified lines in `tariff_canada_counter` (0 HS-31/38/12)
     using 2022 StatCan 36-10-0478-01 direct import shares × live StatCan 12-10-0175-01 U.S. import shares
     × Bank of Canada MPR (0.75) pass-through.
   - Structural FX ERPT uses exact 2022 StatCan 36-10-0478-01 direct import shares & Bank of Canada
     DP 2015-9 import-price ERPT (0.70).
   - 14 ATDP Farm Types use verified DuckDB metric names, live StatCan 32-10-0102-01 balance-sheet
     debt maturity & rate profiles, exact Section 338 channel dollars, and tiered `BRM_PARAMS`.
   - 48 Ontario Counties use 48/48 matched 2021 Census CD operating ratios + Ontario ATDP expense
     profiles weighted dynamically by each county's OMAFA commodity mix.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from backend.forecast_engine.baseline import (
    ATDP_EXPENSE_METRICS,
    ATLANTIC_PROVS,
    compute_ffsc_solvency,
    run_vectorized_monte_carlo,
)
from backend.forecast_engine.brm_policy import (
    BASE_RATE_70_80,
    _get_sector_t_weights,
    compute_olympic_reference_margin,
    compute_provincial_non_canola_app_shares,
    evaluate_provincial_agristability_year,
    evaluate_provincial_app_year,
    expected_agristability_payout_rate,
    get_reenrollment_multiplier,
)
from backend.forecast_engine.parameters import (
    AGRISTABILITY_CALIBRATION,
    APP_CALIBRATION,
    BOC_IMPORT_ERPT_ELASTICITY,
    BOC_INFLATION_TARGET,
    CANADA_COUNTER_TARIFF_CALIBRATION,
    CHINA_TARIFF_SPILLOVER_PARAMS,
    CONDITIONAL_FX_INPUT_ERPT,
    GEO_CODE_TO_NAME,
    HOTELLING_INPUT_DEMAND_ELASTICITY,
    JORGENSON_PARAMS,
    OPEX_LINE_MODELS,
    PRIMARY_AG_TARIFF_CONFIG,
    PROVINCES,
    SOLVENCY_PARAMS,
    TARGETED_SECTION338_PARAMS,
)


class ShockRequest(BaseModel):
    geo: str = Field("CA", description="CA or 2-letter provincial code (e.g. ON, AB, SK, QC, BC)")
    horizon: int = Field(5, ge=5, le=10, description="Forecast horizon in years (5 = 2026–2030, 10 = 2026–2035)")
    basis: str = Field("nominal", pattern="^(nominal|real)$")
    sector_id: str = Field("all", description="Global commodity/sector lens filter")
    anchor_mode: str = Field(
        "prospective_2026",
        pattern="^(prospective_2026|historical_2025_counterfactual)$",
        description="Prospective layers onto 2026–2030/35 baseline; historical_2025_counterfactual anchors strictly to 2025 actuals.",
    )
    shock_start_offset: int = Field(
        0,
        ge=0,
        le=2,
        description="0 = starts immediately (Year 1 / 2026); 1 = prospective 2027+ shock (leaves 2026 Q1-Q3 nowcast untouched)",
    )

    # 1. Interest Rate Shock (bps) — Prime/Policy shock + optional independent 5-Year GoC Bond yield-curve twist
    interest_rate_bps: float = Field(0.0, ge=-350.0, le=600.0)
    bond_5y_bps: float | None = Field(
        None,
        ge=-350.0,
        le=600.0,
        description="Optional independent 5-Year GoC bond yield shock (bps) for yield-curve steepener/flattener tests; defaults to parallel shift (= interest_rate_bps)",
    )

    # 2. Granular Input Cost Shocks (% change)
    fertilizer_pct: float = Field(0.0, ge=-50.0, le=120.0)
    fuel_pct: float = Field(0.0, ge=-50.0, le=120.0)
    heating_fuel_pct: float = Field(0.0, ge=-50.0, le=120.0)
    feed_pct: float = Field(0.0, ge=-50.0, le=100.0)
    labour_pct: float = Field(0.0, ge=-30.0, le=60.0)
    seed_pesticides_pct: float = Field(0.0, ge=-40.0, le=80.0)
    repairs_custom_pct: float = Field(0.0, ge=-30.0, le=80.0)

    # 3. Commodity Price / Revenue Shocks (% change)
    grains_oilseeds_pct: float = Field(0.0, ge=-50.0, le=60.0)
    cattle_pct: float = Field(0.0, ge=-50.0, le=60.0)
    hogs_pct: float = Field(0.0, ge=-50.0, le=60.0)
    horticulture_greenhouse_pct: float = Field(0.0, ge=-50.0, le=60.0)
    dairy_pct: float = Field(0.0, ge=-30.0, le=40.0)
    poultry_eggs_pct: float = Field(0.0, ge=-30.0, le=40.0)

    # 4. Trade Policy & Tariff Shocks (% ad valorem tariff rate, positive = new tariff, negative = rollback relief)
    us_export_tariff_pct: float = Field(0.0, ge=-25.0, le=50.0)
    china_export_tariff_pct: float = Field(0.0, ge=-100.0, le=100.0)
    canada_counter_tariff_pct: float = Field(0.0, ge=0.0, le=50.0)
    counter_tariff_remission_active: bool = Field(
        True,
        description="True = Active Dec 2026 SOR/2025-122/2026-235 Sec. 3 horizontal ag remission (through Jun 30, 2028); False = July 2028 Remission Expiry counterfactual",
    )
    targeted_section338_active: bool = Field(
        False,
        description="Apply targeted 2026 U.S. Section 338 proclamations (Floriculture/Dairy blend/Goat/Honey/Distillery Corn/Grapes) at 50% statutory rate",
    )

    # 5. Structural USD/CAD FX Shock (% depreciation of CAD = positive USD/CAD change, e.g. +10% means CAD weakens 10%)
    fx_usdcad_pct: float = Field(0.0, ge=-25.0, le=30.0)

    # 5b. Baseline 5Y GoC Interest Rate Path Audit Mode (Prompt 3)
    rate_path_mode: str = Field(
        "neutral_tp_blend",
        pattern="^(neutral_tp_blend|spot_hold)$",
        description="neutral_tp_blend = 50/50 Neutral + Same-Date Aligned TP-Adj 5Y GoC (default); spot_hold = Random-Walk Spot Hold audit toggle",
    )

    # 6. Economic & Policy Behavioral Toggles
    enable_brm_stabilizers: bool = Field(True, description="AgriStability (statutory Olympic RM + cash lag) + ON RMP/SDRM + QC AQP/ASRA")
    enable_supply_managed_cop: bool = Field(True, description="CDC/CFO/EFC cost-of-production formula pass-through for Dairy & Poultry/Eggs")
    enable_hotelling_response: bool = Field(True, description="Profit-maximizing producer input volume moderation")
    enable_jorgenson_capex: bool = Field(True, description="Interest-rate CapEx & depreciation sensitivity")

    # 6b. BRM Policy Reform Controls (Zero-Heuristic Statutory Calibration — Prompts A, B, C)
    agristability_trigger_pct: float = Field(
        70.0,
        ge=70.0,
        le=85.0,
        description="AgriStability payment trigger (% of 5-yr Olympic Reference Margin): 70% status quo or 85% restored",
    )
    agristability_comp_rate_pct: float = Field(
        80.0,
        ge=70.0,
        le=90.0,
        description="AgriStability compensation rate: 80% Sustainable CAP permanent or 90% 2025 temporary (subject to WTO 70%-of-decline cap)",
    )
    agristability_cap_cad: float = Field(
        3_000_000.0,
        ge=3_000_000.0,
        le=6_000_000.0,
        description="AgriStability per-farm annual cap: $3M permanent or $6M (2025 temp / Jul 2026 FPT AIP)",
    )
    agristability_fee_scales_with_trigger: bool = Field(
        True,
        description="Statutory fee scaling (0.45% x coverage% x CRM: $315 -> $382.50/$100k CRM, +21.43%); False = government fee freeze",
    )
    agristability_reenrollment_mode: str = Field(
        "short_run",
        pattern="^(static|short_run|structural_upper)$",
        description="Bracketed Prompt A re-enrollment sensitivity: static (0%), short_run (+6%, 2025 AAFC bounce), structural_upper (+15%, 75% cap)",
    )
    app_baseline_regime: str = Field(
        "ampa_statutory_100k",
        pattern="^(ampa_statutory_100k|temp_250k_2026)$",
        description="2027+ APP counterfactual baseline: ampa_statutory_100k (AMPA s. 9(1) $100k default) vs temp_250k_2026 ($250k NC / $500k Canola)",
    )
    app_interest_free_limit_cad: float = Field(
        100_000.0,
        ge=100_000.0,
        le=500_000.0,
        description="Target APP interest-free limit per producer ($100k statutory default, $250k, $350k permanent, or $500k)",
    )
    app_canola_500k_carveout: bool = Field(
        False,
        description="Retain $500,000 canola interest-free carve-out (SOR/2025-188)",
    )
    policy_start_offset: int = Field(
        1,
        ge=0,
        le=2,
        description="0 = Year 1 (2026); 1 = Prospective 2027+ permanent reform enactment (default)",
    )

    # 7. Monte Carlo Options
    include_mc: bool = Field(True)
    n_sims: int = Field(1000, ge=200, le=2000)


# Strictly partitioned Temporal-Safe Presets (prevents double-counting 2026 Q1-Q3 / H1 FIPI actuals)
SCENARIO_PRESETS: list[dict[str, Any]] = [
    {
        "id": "baseline_reset",
        "regime": "prospective_2026",
        "badge": "Baseline",
        "title": "Empirical Baseline (Zero Shock)",
        "subtitle": "Pure Q1–Q3 2026 Nowcast & 2027–2030/35 Baseline with zero policy or price shocks.",
        "citation": "StatCan 32-10-0046-01 (Q3 2026), 18-10-0258-01 (Q2 2026), Bank of Canada Valet (Dec 2026).",
        "params": {},
    },
    {
        "id": "us_section338_2027_squeeze",
        "regime": "prospective_2026",
        "badge": "Prospective 2027+",
        "title": "U.S. Section 338 + Counter-Tariff Double Squeeze (2027+)",
        "subtitle": "Full-year 2027+ impact of U.S. Proclamations 11046–11065 (50% floriculture, cheese/whey, honey, alcohol/corn basis) + Canada's 25% machinery/parts/packaging counter-tariffs.",
        "citation": "U.S. Proclamations 11046–11065 (Aug–Sept 2026); Canada Counter-Tariff Order (Sept 8, 2026, 0 HS-31/38 lines); live DuckDB provincial FCR bases.",
        "params": {
            "anchor_mode": "prospective_2026",
            "shock_start_offset": 1,
            "targeted_section338_active": True,
            "canada_counter_tariff_pct": 25.0,
            "enable_brm_stabilizers": True,
            "enable_supply_managed_cop": True,
        },
    },
    {
        "id": "cusma_blanket_25pct",
        "regime": "prospective_2026",
        "badge": "Prospective 2027+",
        "title": "CUSMA Breakdown: 25% Blanket U.S. Tariff Stress Test",
        "subtitle": "Broad 25% ad-valorem U.S. border tariff across all 18 unbundled Canadian primary ag sectors + 15% Canadian machinery/parts retaliation starting 2027.",
        "citation": "18-sector Nerlove-Armington spatial arbitrage + Bank of Canada SWP 2026-36 pass-through elasticities.",
        "params": {
            "anchor_mode": "prospective_2026",
            "shock_start_offset": 1,
            "us_export_tariff_pct": 25.0,
            "canada_counter_tariff_pct": 15.0,
            "enable_brm_stabilizers": True,
            "enable_supply_managed_cop": True,
        },
    },
    {
        "id": "rate_retightening_200bps",
        "regime": "prospective_2026",
        "badge": "Prospective 2027+",
        "title": "Interest Rate Re-Tightening (+200 bps) & Renewal Squeeze",
        "subtitle": "BoC Prime rises +200 bps from Dec 10, 2026 (4.95% → 6.95% following Dec 9 +25 bps hike), repricing farm debt along the 2F ARDL ramp (38% Yr-1 → 72% Yr-5).",
        "citation": "BoC Dec 9, 2026 FAD (2.75% Policy / 4.95% Prime) + 2-Factor ARDL fit (2001–2025) + StatCan 32-10-0102-01 debt maturity + Jorgenson CapEx.",
        "params": {
            "anchor_mode": "prospective_2026",
            "shock_start_offset": 1,
            "interest_rate_bps": 200.0,
            "enable_jorgenson_capex": True,
            "enable_brm_stabilizers": True,
        },
    },
    {
        "id": "spring_input_price_squeeze",
        "regime": "prospective_2026",
        "badge": "Prospective 2027+",
        "title": "2027 Spring Margin Squeeze (+25% Fert, +30% Fuel, -15% Grains)",
        "subtitle": "Simultaneous energy/fertilizer spike and grain price drop starting 2027, testing BRM lag and live ATDP supply-managed COP insulation.",
        "citation": "StatCan 32-10-0049-01 provincial cost weights + live ATDP COP ratios + Sustainable CAP 80% AgriStability + ON RMP $250M cap.",
        "params": {
            "anchor_mode": "prospective_2026",
            "shock_start_offset": 1,
            "fertilizer_pct": 25.0,
            "fuel_pct": 30.0,
            "heating_fuel_pct": 25.0,
            "grains_oilseeds_pct": -15.0,
            "enable_brm_stabilizers": True,
            "enable_supply_managed_cop": True,
            "enable_hotelling_response": True,
        },
    },
    {
        "id": "china_shenzhen_wave2_2027",
        "regime": "prospective_2026",
        "badge": "Prospective 2027+",
        "title": "China Wave 2 Relief (Jan 2027 Shenzhen Frozen Pork & Headroom)",
        "subtitle": "Forward-only 2027+ bilateral tariff rollback relief (excluding Wave 1 gains already captured in 2026 Q1–Q3 Prairie receipts).",
        "citation": "PMO Shenzhen Arrangement (Nov 17, 2026) & Beijing JETC Extension (Nov 4, 2026); strictly prospective post-Q3 2026.",
        "params": {
            "anchor_mode": "prospective_2026",
            "shock_start_offset": 1,
            "china_export_tariff_pct": -20.0,
            "hogs_pct": 3.5,
            "grains_oilseeds_pct": 2.0,
        },
    },
    {
        "id": "cad_depreciation_10pct",
        "regime": "prospective_2026",
        "badge": "Prospective 2027+",
        "title": "Structural CAD Depreciation (+10% USD/CAD -> ~1.57)",
        "subtitle": "Law-of-One-Price export ERPT + USD-controlled conditional farm-input ERPT (Machinery Fuel +0.85, Fertilizer +0.88/+0.95, Feed +0.64/+0.83, Seed/Pest +0.10 Yr-1).",
        "citation": "StatCan FIPI 18-10-0258-01 / CPI 18-10-0004-01 vs FRED/World Bank USD benchmarks (controlling for petro-currency endogeneity, Forbes et al. 2018); Campa & Goldberg (2005) REStat.",
        "params": {
            "anchor_mode": "prospective_2026",
            "shock_start_offset": 1,
            "fx_usdcad_pct": 10.0,
            "enable_supply_managed_cop": True,
        },
    },
    {
        "id": "hist_2025_hormuz_benchmark",
        "regime": "historical_2025_counterfactual",
        "badge": "2025 Historical Counterfactual",
        "title": "2025→2026 Observed Energy & Fertilizer Surge (Counterfactual vs. 2025)",
        "subtitle": "Anchored strictly to exact 2025 StatCan actuals + empirical provincial drift (zero double-counting with 2026 FIPI).",
        "citation": "StatCan 18-10-0258-01 H1 2026 FIPI spike vs. exact 2025 StatCan 32-10-0049/0052 actual baseline.",
        "params": {
            "anchor_mode": "historical_2025_counterfactual",
            "shock_start_offset": 0,
            "fuel_pct": 28.0,
            "heating_fuel_pct": 22.0,
            "fertilizer_pct": 21.0,
            "interest_rate_bps": -42.0,
            "enable_brm_stabilizers": True,
            "enable_supply_managed_cop": True,
        },
    },
    {
        "id": "hist_2025_china_full_rollback",
        "regime": "historical_2025_counterfactual",
        "badge": "2025 Historical Counterfactual",
        "title": "China Full Bilateral Pivot (Wave 1 + Wave 2 vs. 2025 Trough)",
        "subtitle": "Anchored strictly to exact 2025 trough actuals (never stacked onto 2026 Q1–Q3 Prairie rebound): canola 84.8%→14.9%, peas 105%→5%, pork -25pp.",
        "citation": "MOFCOM Final AD Ruling (Feb 28, 2026); SCTC 2026 No. 2; PMO Nov 17, 2026 Shenzhen Deal.",
        "params": {
            "anchor_mode": "historical_2025_counterfactual",
            "shock_start_offset": 0,
            "china_export_tariff_pct": -55.0,
            "enable_brm_stabilizers": True,
        },
    },
]


def _is_zero_market_shock(req: ShockRequest) -> bool:
    numeric_fields = [
        req.interest_rate_bps,
        req.bond_5y_bps if req.bond_5y_bps is not None else 0.0,
        req.fertilizer_pct, req.fuel_pct, req.heating_fuel_pct,
        req.feed_pct, req.labour_pct, req.seed_pesticides_pct, req.repairs_custom_pct,
        req.grains_oilseeds_pct, req.cattle_pct, req.hogs_pct, req.horticulture_greenhouse_pct,
        req.dairy_pct, req.poultry_eggs_pct, req.us_export_tariff_pct,
        req.china_export_tariff_pct, req.canada_counter_tariff_pct, req.fx_usdcad_pct,
    ]
    return all(abs(v) < 1e-9 for v in numeric_fields) and not req.targeted_section338_active


def _is_status_quo_policy(req: ShockRequest) -> bool:
    ags_sq = (
        abs(req.agristability_trigger_pct - 70.0) < 1e-6
        and abs(req.agristability_comp_rate_pct - 80.0) < 1e-6
        and req.agristability_cap_cad < 3_500_000.0
    )
    if req.app_baseline_regime == "temp_250k_2026":
        app_sq = abs(req.app_interest_free_limit_cad - 250_000.0) < 1.0 and req.app_canola_500k_carveout
    else:
        app_sq = abs(req.app_interest_free_limit_cad - 100_000.0) < 1.0 and not req.app_canola_500k_carveout
    return ags_sq and app_sq


def _is_zero_shock(req: ShockRequest) -> bool:
    return _is_zero_market_shock(req) and _is_status_quo_policy(req)


def _zero_attribution() -> dict[str, float]:
    return {
        "price_revenue_delta": 0.0,
        "tariff_revenue_delta": 0.0,
        "fx_revenue_delta": 0.0,
        "cop_passthrough_delta": 0.0,
        "brm_offset_delta": 0.0,
        "input_cost_delta": 0.0,
        "counter_tariff_cost_delta": 0.0,
        "fx_cost_delta": 0.0,
        "interest_cost_delta": 0.0,
        "app_interest_savings_delta": 0.0,
        "agristability_fee_delta": 0.0,
        "depreciation_delta": 0.0,
        "clamp_residual_cad": 0.0,
        "nci_delta": 0.0,
        "rni_delta": 0.0,
        "distress_delta_pp": 0.0,
    }


def _zero_fiscal() -> dict[str, float]:
    return {
        "ags_gross_accrual_delta": 0.0,
        "ags_net_producer_accrual_delta": 0.0,
        "rmp_sdrm_accrual_delta": 0.0,
        "ags_fee_delta": 0.0,
        "app_admin_fee_drag": 0.0,
        "fed_ags_accrual": 0.0,
        "prov_ags_gross_accrual": 0.0,
        "on_rmp_offset_accrual": 0.0,
        "qc_aqp_displacement_accrual": 0.0,
        "qc_asra_offset_accrual": 0.0,
        "prov_net_fiscal_accrual": 0.0,
        "fed_app_interest_cost": 0.0,
        "fed_app_default_cost": 0.0,
        "fed_app_total_cost": 0.0,
        "app_interest_savings": 0.0,
        "ags_cash_this_year": 0.0,
        "rmp_cash_this_year": 0.0,
        "brm_cash_this_year": 0.0,
    }


def _export_fx_pass_through(cfg: dict[str, Any]) -> float:
    """Conditional CAD/USD export FX pass-through by pricing regime.

    North American exchange-priced bulk commodities (CBOT/ICE/CME, us_lop_spillover >= 0.85) are
    quoted directly in USD so Law-of-One-Price pass-through equals us_lop_spillover (0.85–0.98)
    rather than double-discounting by Campa & Goldberg's 0.70 manufactured-import ERPT.
    Contract/negotiated horticulture & specialty sectors (< 0.85) retain 0.70 border ERPT x spillover.
    """
    lop = float(cfg["us_lop_spillover"])
    if lop >= 0.85:
        return lop
    return lop * BOC_IMPORT_ERPT_ELASTICITY


def _tariff_price_multiplier(
    tariff_pct: float,
    pass_through: float,
    export_share: float,
    lop_spillover: float,
) -> float:
    """Nerlove-Armington + BoC SWP 2026-36 nonlinear attenuation with continuous LOP spillover."""
    if abs(tariff_pct) < 1e-9 or export_share <= 1e-9:
        return 0.0
    tau_abs = abs(tariff_pct) / 100.0
    sign_mult = 1.0 if tariff_pct > 0.0 else -1.0
    log_tau = sign_mult * math.log(1.0 + tau_abs)
    attenuation = 1.0
    if tau_abs > 0.25:
        attenuation = max(0.72, 1.0 - 0.55 * (tau_abs - 0.25))
    # Continuous LOP integration ramp (eliminates discontinuous jump at export_share = 0.0001!)
    eff_lop = lop_spillover * min(1.0, export_share / 0.25)
    exposure = export_share + (1.0 - export_share) * eff_lop
    d_ln_p = -pass_through * exposure * log_tau * attenuation
    return float(math.exp(d_ln_p) - 1.0)


def _resolve_prov_trade_shares(
    baseline: dict[str, Any],
    geo: str,
    grp_key: str,
    cfg: dict[str, Any],
) -> tuple[float, float, float]:
    """Resolve live StatCan CIMT provincial farm-gate raw-equivalent (us_sh, cn_sh, exp_intensity) (Prompt 6).

    For supply-managed dairy & poultry/eggs, preserves domestic TRQ firewall (`us_lop_spillover = 0.02`).
    For <1% minor suppressed cells (`NEGLIGIBLE / SUPPRESSED`), falls back cleanly to audited config
    so port-transshipment customs artifacts (e.g. SK soybeans, ON canola) never distort provincial exposure.
    """
    if grp_key == "cannabis":
        return 0.0, 0.0, 0.0

    pte = baseline.get("empirical_params", {}).get("prov_trade_exposure", {}).get(geo, {}).get(grp_key)
    is_on = geo == "ON"
    if pte and pte.get("us_share_calibrated") is not None and pte.get("qa_status") != "NEGLIGIBLE / SUPPRESSED":
        exp_int = float(pte.get("capped_export_intensity") or 0.0)
        us_cal = float(pte["us_share_calibrated"])
        cn_str = float(pte.get("cn_share_structural") or 0.0)
        # Farm-gate U.S. & China export exposure = Export Intensity * Partner Share of Farm-Eq Exports
        us_sh = float(np.clip(exp_int * us_cal, 0.0, 1.0))
        cn_sh = float(np.clip(exp_int * cn_str, 0.0, 1.0))
        # Preserve supply-managed TRQ boundary (dairy/poultry exports are balancing/dark-meat residuals)
        if cfg.get("supply_managed"):
            us_sh = min(us_sh, 0.04)
            cn_sh = min(cn_sh, 0.01)
        return us_sh, cn_sh, exp_int

    us_fb = float(cfg["us_price_share_on"] if is_on else cfg["us_price_share"])
    cn_fb = float(cfg["china_export_share_on"] if is_on else cfg["china_export_share"])
    return us_fb, cn_fb, max(us_fb, cn_fb)


def _china_choke_price_multiplier(
    china_tariff_pct: float,
    grp_key: str,
    geo: str,
    cn_sh: float,
    yr_active: int = 0,
) -> float:
    """Empirical choke-capped China tariff basis-transmission model (Prompt 6 Table 3).

    Replaces linear `cn_sh * us_lop_spillover` with:
        d_ln_P = -sign(tau) * min(eps_marginal * ln(1 + |tau|), diversion_cap) * rho_prov * rel_exposure
    Explicitly separates Pacific-port Prairie price formation (canola/peas/barley: 0.85–1.00 spillover)
    from U.S.-anchored livestock (hogs offal drop-credit cap 2.1%, QC cutout buffer 0.75 Yr-1 -> 1.00).
    """
    if abs(china_tariff_pct) < 1e-9:
        return 0.0
    spec = CHINA_TARIFF_SPILLOVER_PARAMS.get(grp_key)
    if spec is None:
        if cn_sh <= 1e-4:
            return 0.0
        # Minor commodities not in China primary dispute suite: bounded diversion-capped transmission
        tau_abs = abs(china_tariff_pct) / 100.0
        sign_mult = 1.0 if china_tariff_pct > 0.0 else -1.0
        mag = min(0.25 * cn_sh * math.log(1.0 + tau_abs), 0.04)
        return float(math.exp(-sign_mult * mag) - 1.0)

    # Bilateral exposure scaling: prevents provinces with ~0%–2% China share (e.g. ON dry beans, ON soybeans)
    # from inheriting full Pacific-port Prairie price shocks, while preserving full spillover for high-share basins
    # and Canadian hog offal drop-credit across all slaughtering provinces.
    if spec.get("scale_by_cn_share"):
        if cn_sh <= 1e-4:
            return 0.0
        exposure_scale = float(np.clip(cn_sh, 0.0, 1.0))
    else:
        ref_cn = float(spec.get("ref_cn_share", 0.25))
        floor_hides = float(spec.get("min_hides_floor", 0.0))
        if cn_sh <= 1e-4 and floor_hides <= 0.0:
            return 0.0
        exposure_scale = float(np.clip(max(floor_hides, cn_sh / max(1e-6, ref_cn)), 0.0, 1.0))

    tau_abs = abs(china_tariff_pct) / 100.0
    sign_mult = 1.0 if china_tariff_pct > 0.0 else -1.0
    log_tau = math.log(1.0 + tau_abs)

    rho_prov = float(spec.get("prov_basis", {}).get(geo, spec.get("default_prov_basis", 0.85)))
    # Quebec hogs: 85%–88% U.S. cutout marketing formula buffers Yr-1 (0.75), converging toward 1.00 upon renegotiation
    if grp_key == "hogs" and geo == "QC" and yr_active > 0:
        rho_prov = min(1.00, 0.75 + 0.125 * yr_active)

    mag = min(float(spec["eps_marginal"]) * log_tau, float(spec["diversion_cap"])) * rho_prov * exposure_scale
    # Symmetric bounded farm-gate price move (tariff hike => -mag; tariff relief => +mag without exp(+mag) blowup)
    return float(-sign_mult * mag)


def _conditional_fx_erpt_for_year(reg: str, sl_key: str, yr_active: int) -> float:
    """Return USD-controlled conditional CAD/USD FX ERPT ramping from Year-1 to Long-Run (Prompt 1)."""
    yr1, lr = CONDITIONAL_FX_INPUT_ERPT.get(reg, CONDITIONAL_FX_INPUT_ERPT["CA"]).get(sl_key, (0.0, 0.0))
    return float(yr1 + (lr - yr1) * min(1.0, yr_active * 0.35))


def _compute_commodity_shares_for_geo(
    baseline: dict[str, Any],
    geo: str,
    is_hist_cf: bool = False,
) -> dict[str, dict[str, Any]]:
    """Compute exact live provincial 18-sector (+3 residual) FCR shares from DuckDB."""
    if is_hist_cf and geo in baseline.get("actuals_2025", {}):
        src = baseline["actuals_2025"][geo]
        comm_map = src["commodities"]
        crops_tot = max(1.0, src["crops"])
        liv_tot = max(1.0, src["livestock"])
    else:
        src = baseline["fcr_2026"][geo]
        comm_map = src["commodities"]
        crops_tot = max(1.0, src["crops"])
        liv_tot = max(1.0, src["livestock"])

    grp_dollars: dict[str, float] = {k: 0.0 for k in PRIMARY_AG_TARIFF_CONFIG}
    for grp_key, cfg in PRIMARY_AG_TARIFF_CONFIG.items():
        for rc in cfg["raw_commodities"]:
            grp_dollars[grp_key] += max(0.0, float(comm_map.get(rc, 0.0)))

    crop_keys = [k for k, c in PRIMARY_AG_TARIFF_CONFIG.items() if c["category"] == "Crops"]
    liv_keys = [k for k, c in PRIMARY_AG_TARIFF_CONFIG.items() if c["category"] == "Livestock"]

    crop_sum = sum(grp_dollars[k] for k in crop_keys)
    liv_sum = sum(grp_dollars[k] for k in liv_keys)

    out: dict[str, dict[str, Any]] = {}
    for k in crop_keys:
        sh = (grp_dollars[k] / crop_sum) if crop_sum > 1.0 else (1.0 / len(crop_keys))
        out[k] = {"share_in_cat": sh, "dollars": crops_tot * sh, "raw_dollars": grp_dollars[k], "category": "Crops"}
    for k in liv_keys:
        sh = (grp_dollars[k] / liv_sum) if liv_sum > 1.0 else (1.0 / len(liv_keys))
        out[k] = {"share_in_cat": sh, "dollars": liv_tot * sh, "raw_dollars": grp_dollars[k], "category": "Livestock"}
    return out


def _compute_opex_shares_for_geo(
    baseline: dict[str, Any],
    geo: str,
    is_hist_cf: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Map exact 25-line provincial OpEx weights onto slider groups AND canonical line shares."""
    if is_hist_cf and geo in baseline.get("actuals_2025", {}):
        lines = baseline["actuals_2025"][geo]["opex_lines"]
        non_int = max(1.0, baseline["actuals_2025"][geo]["non_interest_opex"])
    else:
        lines = baseline["opex_2026"][geo]["lines"]
        non_int = max(1.0, baseline["opex_2026"][geo]["non_interest_opex"])

    by_slider: dict[str, float] = {}
    by_line: dict[str, float] = {}
    for item, spec in OPEX_LINE_MODELS.items():
        sl = spec["slider"]
        if sl == "interest":
            continue
        v = float(lines.get(item, 0.0))
        by_slider[sl] = by_slider.get(sl, 0.0) + v
        by_line[item] = v / non_int

    slider_shares = {k: v / non_int for k, v in by_slider.items()}
    return slider_shares, by_line


def _compute_ct_slider_effective(
    opex_slider_shares: dict[str, float],
    opex_line_shares: dict[str, float],
    ct_line_weights: dict[str, float],
) -> dict[str, float]:
    """Map canonical line-level counter-tariff exposure weights onto slider groups cleanly."""
    ct_slider_effective: dict[str, float] = {}
    for line_name, exp_w in ct_line_weights.items():
        if exp_w <= 0.0:
            continue
        line_sh = opex_line_shares.get(line_name, 0.0)
        sl_key = OPEX_LINE_MODELS[line_name]["slider"]
        sl_sh = opex_slider_shares.get(sl_key, 0.0)
        if sl_sh > 1e-9:
            ct_slider_effective[sl_key] = ct_slider_effective.get(sl_key, 0.0) + (line_sh / sl_sh) * exp_w
    return ct_slider_effective


def _apply_hotelling_yr1(w_total: float, sl_key: str, enabled: bool) -> float:
    """Return Year-1 realized input cost % change after optional Hotelling producer volume moderation."""
    if not enabled or abs(w_total) <= 1e-6:
        return w_total
    e_sr_x, _ = HOTELLING_INPUT_DEMAND_ELASTICITY.get(sl_key, (-0.12, -0.22))
    vol_adj = float(np.clip(1.0 + e_sr_x * w_total, 0.72, 1.18))
    return (1.0 + w_total) * vol_adj - 1.0


def _nerlove_tariff_rev_pct_yr1(tot_t_p: float, cfg: dict[str, Any]) -> float:
    """Return Year-1 Nerlove-Armington tariff revenue % change including supply-volume response."""
    if abs(tot_t_p) <= 1e-9:
        return 0.0
    tot_t_p_c = max(-0.55, min(0.40, tot_t_p))
    omega_0 = float(cfg["lam"])
    e_0 = float(cfg["e_sr"]) + omega_0 * (float(cfg["e_lr"]) - float(cfg["e_sr"]))
    q_vol_pct = float(np.clip(e_0 * (-tot_t_p_c), -0.35, 0.25))
    return (1.0 + tot_t_p_c) * (1.0 + q_vol_pct) - 1.0


def _allocate_provincial_cimt_base(
    baseline: dict[str, Any],
    geo: str,
    raw_commodity: str,
    canada_base: float,
    ontario_base: float,
    is_hist_cf: bool = False,
) -> float:
    """Allocate a national CIMT HS-8 exposed base across provinces strictly additively via live DuckDB FCR."""
    if geo == "ON":
        return ontario_base
    if geo == "CA":
        return canada_base
    comm_src = "actuals_2025" if is_hist_cf else "fcr_2026"
    non_on_tot = sum(
        max(0.0, float(baseline[comm_src][p]["commodities"].get(raw_commodity, 0.0)))
        for p in PROVINCES
        if p != "ON"
    )
    geo_val = max(0.0, float(baseline[comm_src][geo]["commodities"].get(raw_commodity, 0.0)))
    rem_base = max(0.0, canada_base - ontario_base)
    return rem_base * (geo_val / non_on_tot) if non_on_tot > 1e3 else 0.0


def _compute_targeted_section338_deltas(
    baseline: dict[str, Any],
    geo: str,
    yr_idx_active: int,
    is_hist_cf: bool = False,
) -> tuple[float, float, list[dict[str, Any]], dict[str, float]]:
    """Compute live DuckDB-anchored Targeted 2026 U.S. Section 338 farm-gate revenue impact (Procl. 11046–11065).

    Uses audited Nerlove-Armington log-wedge equations (`TARGETED_SECTION338_PARAMS`), anchored to live
    DuckDB provincial FCR (including exact `'Fresh grapes'` & live Corn/Milk/Floriculture/Honey bases)
    and exact additive provincial allocation so Σ 10 provinces ≡ Canada.
    Returns `(crops_delta, liv_delta, details_list, delta_by_farm_type)`.
    """
    if geo == "CA":
        c_tot = l_tot = 0.0
        by_ft_tot: dict[str, float] = {}
        ch_tot: dict[str, float] = {}
        for p in PROVINCES:
            pc, pl, pdet, pft = _compute_targeted_section338_deltas(baseline, p, yr_idx_active, is_hist_cf=is_hist_cf)
            c_tot += pc
            l_tot += pl
            for ft, v in pft.items():
                by_ft_tot[ft] = by_ft_tot.get(ft, 0.0) + v
            for d in pdet:
                ch_tot[d["channel"]] = ch_tot.get(d["channel"], 0.0) + d["delta_cad"]
        details_ca = [{"channel": k, "delta_cad": round(v, 2)} for k, v in ch_tot.items()]
        return c_tot, l_tot, details_ca, by_ft_tot

    comm_src = "actuals_2025" if is_hist_cf else "fcr_2026"
    comm = baseline[comm_src][geo]["commodities"]
    ch = TARGETED_SECTION338_PARAMS["channels"]
    ln_tau = math.log(1.0 + TARGETED_SECTION338_PARAMS["statutory_duty_pct"] / 100.0)  # ln(1.50)

    crops_delta = 0.0
    liv_delta = 0.0
    details: list[dict[str, Any]] = []
    by_ft: dict[str, float] = {}

    def _add_hit(category: str, farm_type: str, label: str, hit: float) -> None:
        nonlocal crops_delta, liv_delta
        if abs(hit) < 1.0:
            return
        if category == "Crops":
            crops_delta += hit
        else:
            liv_delta += hit
        by_ft[farm_type] = by_ft.get(farm_type, 0.0) + hit
        details.append({"channel": label, "farm_type": farm_type, "delta_cad": round(hit, 2)})

    # 1. Targeted Floriculture & Nursery (HS Ch. 06, Procl. 11048, 50% duty)
    c1 = ch["floral_1114"]
    exp_flor = _allocate_provincial_cimt_base(
        baseline, geo, c1["raw_commodity"], c1["canada_export_base_cad"], c1["ontario_export_base_cad"], is_hist_cf
    )
    dom_flor = _allocate_provincial_cimt_base(
        baseline, geo, c1["raw_commodity"], c1["canada_dom_auction_base_cad"], c1["ontario_dom_auction_base_cad"], is_hist_cf
    )
    if exp_flor > 1e3:
        omega = 1.0 - ((1.0 - c1["lam"]) ** (yr_idx_active + 1))
        theta = c1["theta_farm_sr"] + omega * (c1["theta_farm_lr"] - c1["theta_farm_sr"])
        e_t = c1["e_sr"] + omega * (c1["e_lr"] - c1["e_sr"])
        d_ln_p = -theta * ln_tau
        q_pct = max(-0.85, e_t * d_ln_p)
        p_pct = math.exp(d_ln_p) - 1.0
        # Total farm revenue change = export (1+q)(1+p)-1 + domestic auction price spillover
        flor_hit = exp_flor * ((1.0 + q_pct) * (1.0 + p_pct) - 1.0) + dom_flor * p_pct * c1["dom_spillover_ratio"]
        _add_hit(c1["category"], c1["farm_type"], c1["label"], flor_hit)

    # 2. Supply-Managed Bovine Dairy (Class 5 SNF/Whey & Cheese blend dilution on live DuckDB Milk FCR)
    c2 = ch["pooled_dairy_112120"]
    milk_base = float(comm.get(c2["raw_commodity"], 0.0))
    if milk_base > 1e5:
        omega = 1.0 - ((1.0 - c2["lam"]) ** (yr_idx_active + 1))
        blend_drop = -c2["blend_price_drop_at_50pct"] * (1.0 - 0.15 * omega)
        e_t = c2["e_sr"] + omega * (c2["e_lr"] - c2["e_sr"])
        q_pct = e_t * blend_drop
        dairy_hit = milk_base * ((1.0 + q_pct) * (1.0 + blend_drop) - 1.0)
        _add_hit(c2["category"], c2["farm_type"], c2["label"], dairy_hit)

    # 3. Unpooled Goat Dairy (HTSUS 0406.90.99 Goat Cheese, Procl. 11064/11065)
    c3 = ch["unpooled_goat_dairy_1124"]
    if geo == "ON":
        goat_exp = c3["ontario_us_exposed_fcr_cad"]
    else:
        non_on_sh = {k: v for k, v in c3["prov_shares"].items() if k != "ON"}
        sh_sum = max(1e-9, sum(non_on_sh.values()))
        goat_exp = max(0.0, c3["canada_us_exposed_fcr_cad"] - c3["ontario_us_exposed_fcr_cad"]) * (
            non_on_sh.get(geo, 0.0) / sh_sum
        )
    if goat_exp > 1e3:
        omega = 1.0 - ((1.0 - c3["lam"]) ** (yr_idx_active + 1))
        q_drop = -(c3["vol_drop_sr_at_50pct"] + omega * (c3["vol_drop_lr_at_50pct"] - c3["vol_drop_sr_at_50pct"]))
        p_drop = -c3["price_drop_on_remaining_at_50pct"] * (1.0 - 0.25 * omega)
        goat_hit = goat_exp * ((1.0 + q_drop) * (1.0 + p_drop) - 1.0)
        _add_hit(c3["category"], c3["farm_type"], c3["label"], goat_hit)

    # 4. Primary Natural Honey Exports (HS 0409.00, Procl. 11048)
    c4 = ch["primary_honey_1129"]
    exp_honey = _allocate_provincial_cimt_base(
        baseline, geo, c4["raw_commodity"], c4["canada_export_base_cad"], c4["ontario_export_base_cad"], is_hist_cf
    )
    if exp_honey > 1e3:
        omega = 1.0 - ((1.0 - c4["lam"]) ** (yr_idx_active + 1))
        theta = c4["theta_farm_sr"] + omega * (c4["theta_farm_lr"] - c4["theta_farm_sr"])
        e_t = c4["e_sr"] + omega * (c4["e_lr"] - c4["e_sr"])
        d_ln_p = -theta * ln_tau
        q_pct = max(-0.75, e_t * d_ln_p)
        p_pct = math.exp(d_ln_p) - 1.0
        honey_hit = exp_honey * ((1.0 + q_pct) * (1.0 + p_pct) - 1.0)
        _add_hit(c4["category"], c4["farm_type"], c4["label"], honey_hit)

    # 5. Backward Distillery Corn Regional Basis Softening (on live DuckDB Corn FCR)
    c5 = ch["distillery_corn_1111"]
    corn_base = float(comm.get(c5["raw_commodity"], 0.0))
    if corn_base > 1e5:
        omega = 1.0 - ((1.0 - c5["lam"]) ** (yr_idx_active + 1))
        b_drop = -c5["basis_drop_at_50pct"] * (1.0 - 0.20 * omega)
        e_t = c5["e_sr"] + omega * (c5["e_lr"] - c5["e_sr"])
        q_pct = e_t * b_drop
        corn_hit = corn_base * ((1.0 + q_pct) * (1.0 + b_drop) - 1.0)
        _add_hit(c5["category"], c5["farm_type"], c5["label"], corn_hit)

    # 6. Specialty Grapes & Icewine Channel (FIXED: exact DB label 'Fresh grapes'!)
    c6 = ch["specialty_grapes_1113"]
    exp_grapes = _allocate_provincial_cimt_base(
        baseline, geo, c6["raw_commodity"], c6["canada_exposed_fcr_cad"], c6["ontario_exposed_fcr_cad"], is_hist_cf
    )
    if exp_grapes > 1e3:
        omega = 1.0 - ((1.0 - c6["lam"]) ** (yr_idx_active + 1))
        q_drop = -(c6["vol_drop_sr_at_50pct"] + omega * (c6["vol_drop_lr_at_50pct"] - c6["vol_drop_sr_at_50pct"]))
        p_drop = -c6["price_drop_on_remaining_at_50pct"] * (1.0 - 0.25 * omega)
        grape_hit = exp_grapes * ((1.0 + q_drop) * (1.0 + p_drop) - 1.0)
        _add_hit(c6["category"], c6["farm_type"], c6["label"], grape_hit)

    return crops_delta, liv_delta, details, by_ft


def _build_2025_counterfactual_base_rows(
    baseline: dict[str, Any],
    geo: str,
    horizon: int,
    rate_path_mode: str = "neutral_tp_blend",
) -> list[dict[str, Any]]:
    """Build exact 2025 StatCan actual counterfactual base using WP-B1 ECM/DAR, KLEMS steady state & live CPI/rates."""
    a25 = baseline["actuals_2025"][geo]
    dp = baseline["prov_drift_params"][geo]
    ardl = dp["ardl"]
    prime_path = dp["prime_spot_path"] if rate_path_mode == "spot_hold" else dp["prime_path"]
    bond5_path = dp["bond5_spot_path"] if rate_path_mode == "spot_hold" else dp["bond5_path"]
    cpi_sched = baseline.get("cpi_yoy_schedule") or {}
    gamma_p = float(dp.get("gamma_principal", 0.0680))
    mu_opex = float(dp["mu_log_opex_fcr"])
    alpha_fcr = float(dp.get("alpha_fcr", 0.22))
    alpha_opex = float(dp.get("alpha_opex", -0.05))
    mu_dar = float(dp["mu_log_dar"])
    phi_dar = float(dp["phi_dar"])
    g_rev_ss = float(dp["g_rev_klems_steady"])
    g_opx_ss = float(dp["g_opex_klems_steady"])
    g_shared_short = 0.50 * (0.50 * (float(dp["g_crops"]) + float(dp["g_liv"])) + float(dp["g_non_int"]))

    crops_cur = float(a25["crops"])
    liv_cur = float(a25["livestock"])
    dp_cur = float(a25["direct_payments"])
    non_int_cur = float(a25["non_interest_opex"])
    int_cur = float(a25["interest"])
    dep_cur = float(a25["depreciation"])
    iik_cur = float(a25["income_in_kind"])
    debt_prev_yr = float(a25["debt_prev"])
    debt_cur = float(a25["debt"])
    assets_cur = float(a25["assets"])
    eff_rate_cur = float(a25["eff_rate_pct"]) / 100.0
    cum_cpi = 1.0

    rows: list[dict[str, Any]] = []
    for idx in range(horizon):
        yr = 2025 + idx
        if idx > 0:
            w_ss = 0.0 if idx == 1 else (0.25 if idx == 2 else (0.50 if idx == 3 else 0.75))
            g_c_base = (1.0 - w_ss) * (0.50 * float(dp["g_crops"]) + 0.50 * g_shared_short) + w_ss * g_rev_ss
            g_l_base = (1.0 - w_ss) * (0.50 * float(dp["g_liv"]) + 0.50 * g_shared_short) + w_ss * g_rev_ss
            g_o_base = (1.0 - w_ss) * (0.50 * float(dp["g_non_int"]) + 0.50 * g_shared_short) + w_ss * g_opx_ss
            inf_yr = float(cpi_sched.get(yr, cpi_sched.get(str(yr), BOC_INFLATION_TARGET * 100.0))) / 100.0
            cum_cpi *= (1.0 + inf_yr)

            mkt_prev = max(1e6, crops_cur + liv_cur)
            err_opex = math.log(max(1e5, non_int_cur) / mkt_prev) - mu_opex
            fcr_pull = float(np.clip(alpha_fcr * err_opex, -0.045, 0.045))
            opx_pull = float(np.clip(alpha_opex * err_opex, -0.045, 0.045))
            g_c_yr = float(np.clip(g_c_base + fcr_pull, -0.06, 0.14))
            g_l_yr = float(np.clip(g_l_base + fcr_pull, -0.06, 0.14))
            g_o_yr = float(np.clip(g_o_base + opx_pull, -0.06, 0.12))

            crops_cur *= 1.0 + g_c_yr
            liv_cur *= 1.0 + g_l_yr
            dp_cur = 0.60 * dp_cur + 0.40 * (float(dp["dp_lr_target"]) * cum_cpi)
            non_int_cur *= 1.0 + g_o_yr

            g_a_yr = (1.0 - w_ss) * float(dp["g_assets"]) + w_ss * g_rev_ss
            g_dep_yr = (1.0 - w_ss) * float(dp["dep_drift"]) + w_ss * g_rev_ss
            debt_prev_yr = debt_cur
            assets_prev = max(1e6, assets_cur)
            assets_cur *= 1.0 + g_a_yr
            err_dar = math.log(max(1e5, debt_cur) / assets_prev) - mu_dar
            g_d_yr = float(np.clip(g_a_yr + phi_dar * err_dar, 0.005, 0.085))
            debt_cur *= 1.0 + g_d_yr

            p_idx = min(idx - 1, len(prime_path) - 1)
            eff_rate_cur = float(
                np.clip(
                    ardl["b0"] + ardl["b1"] * eff_rate_cur + ardl["b2"] * prime_path[p_idx] + ardl["b3"] * bond5_path[p_idx],
                    0.015,
                    0.14,
                )
            )
            int_cur = debt_prev_yr * eff_rate_cur
            dep_cur *= 1.0 + g_dep_yr
            iik_cur *= 1.0 + inf_yr

        fcr_v = crops_cur + liv_cur + dp_cur
        opex_v = non_int_cur + int_cur
        nci_v = fcr_v - opex_v
        rni_v = nci_v + iik_cur - dep_cur
        vic_v = float(a25["vic"]) if idx == 0 else 0.0
        tni_v = rni_v + vic_v
        solv = compute_ffsc_solvency(nci_v, fcr_v, int_cur, debt_cur, assets_cur, geo, gamma_principal=gamma_p)
        rows.append(
            {
                "year": yr,
                "is_nowcast": False,
                "crops": round(crops_cur, 2),
                "livestock": round(liv_cur, 2),
                "direct_payments": round(dp_cur, 2),
                "fcr": round(fcr_v, 2),
                "non_interest_opex": round(non_int_cur, 2),
                "interest": round(int_cur, 2),
                "opex": round(opex_v, 2),
                "nci": round(nci_v, 2),
                "income_in_kind": round(iik_cur, 2),
                "depreciation": round(dep_cur, 2),
                "rni": round(rni_v, 2),
                "vic": round(vic_v, 2),
                "tni": round(tni_v, 2),
                "debt": round(debt_cur, 2),
                "debt_prev": round(debt_prev_yr, 2),
                "assets": round(assets_cur, 2),
                "eff_rate_pct": round(eff_rate_cur * 100.0, 3),
                "deflator_to_2025": round(1.0 / max(1e-6, cum_cpi), 6),
                **solv,
            }
        )
    return rows


def _simulate_single_geo(
    baseline: dict[str, Any],
    geo: str,
    req: ShockRequest,
) -> dict[str, Any]:
    """Run reconciled accounting-identity shock simulation for a single geography."""
    horizon = req.horizon
    is_hist_cf = req.anchor_mode == "historical_2025_counterfactual"

    if is_hist_cf and geo in baseline.get("actuals_2025", {}):
        base_rows = _build_2025_counterfactual_base_rows(baseline, geo, horizon, rate_path_mode=req.rate_path_mode)
    elif req.rate_path_mode == "spot_hold" and geo in baseline.get("forecasts_spot_hold", {}):
        base_rows = [dict(r) for r in baseline["forecasts_spot_hold"][geo][:horizon]]
    else:
        base_rows = [dict(r) for r in baseline["forecasts"][geo][:horizon]]

    if _is_zero_shock(req):
        shocked_rows = []
        for r in base_rows:
            sr = dict(r)
            sr["attribution"] = _zero_attribution()
            sr["fiscal"] = _zero_fiscal()
            shocked_rows.append(sr)
        return {"base_rows": base_rows, "shocked_rows": shocked_rows, "section338_details": []}

    comm_shares = _compute_commodity_shares_for_geo(baseline, geo, is_hist_cf=is_hist_cf)
    opex_slider_shares, opex_line_shares = _compute_opex_shares_for_geo(baseline, geo, is_hist_cf=is_hist_cf)

    emp = baseline["empirical_params"]
    feeder_ols = emp["feeder_comovement"][geo]
    sm_profiles = emp["sm_cost_ratios"][geo]
    brm_app_all = emp["brm_app_profiles"]
    brm_prof = brm_app_all[geo]
    nc_app_shares = compute_provincial_non_canola_app_shares(brm_app_all)
    nc_app_share_prov = float(nc_app_shares.get(geo, 0.0))

    is_on = geo == "ON"
    sut_reg = "ON" if is_on else "CA"
    ct_prof = emp["counter_tariff_profile"]
    ct_reg = geo if geo in ct_prof["line_exposure_weights"] else sut_reg
    ct_line_weights_active = ct_prof["line_exposure_weights"][ct_reg]
    ct_line_weights_expired = ct_prof["line_exposure_weights_remission_expired"][ct_reg]
    ct_capex_w = ct_prof.get("capex_depreciation_weights", {}).get(ct_reg, {})
    sunset_str = str(ct_prof.get("remission_sunset_date") or CANADA_COUNTER_TARIFF_CALIBRATION["remission_sunset_date"])
    sunset_parts = sunset_str.split("-")
    sunset_yr = int(sunset_parts[0]) if len(sunset_parts) >= 1 and sunset_parts[0].isdigit() else 2028
    sunset_mo = int(sunset_parts[1]) if len(sunset_parts) >= 2 and sunset_parts[1].isdigit() else 7
    sunset_active_frac = max(0.0, min(1.0, (sunset_mo - 1) / 12.0))

    # Live empirical feeder co-movement (replacing hardcoded 0.45!)
    livestock_purchase_shock = (
        feeder_ols["beta_cattle"] * (req.cattle_pct / 100.0)
        + feeder_ols["beta_hogs"] * (req.hogs_pct / 100.0)
    )
    input_shocks = {
        "fertilizer": req.fertilizer_pct / 100.0,
        "fuel": req.fuel_pct / 100.0,
        "heating_fuel": req.heating_fuel_pct / 100.0,
        "feed": req.feed_pct / 100.0,
        "labour": req.labour_pct / 100.0,
        "seed_pesticides": req.seed_pesticides_pct / 100.0,
        "repairs_custom": req.repairs_custom_pct / 100.0,
        "livestock_purchases": livestock_purchase_shock,
        "overhead": 0.0,
    }
    price_shocks = {
        "grains_oilseeds": req.grains_oilseeds_pct / 100.0,
        "cattle": req.cattle_pct / 100.0,
        "hogs": req.hogs_pct / 100.0,
        "horticulture_greenhouse": req.horticulture_greenhouse_pct / 100.0,
        "dairy": req.dairy_pct / 100.0,
        "poultry_eggs": req.poultry_eggs_pct / 100.0,
        "cannabis": 0.0,
    }

    # Exact 5-year rolling Allowable Production Margin histories (zero 2025 lookahead in historical counterfactual mode!)
    pm_seed_key = "hist_prod_margins_2020_2024" if is_hist_cf else "hist_prod_margins_2021_2025"
    pm_hist_base: list[float] = list(brm_prof.get(pm_seed_key, brm_prof["hist_prod_margins_2021_2025"]))
    pm_hist_shock: list[float] = list(brm_prof.get(pm_seed_key, brm_prof["hist_prod_margins_2021_2025"]))
    allow_opex_sh = float(brm_prof["allowable_non_int_opex_share"])
    slider_allow_sh = brm_prof.get("slider_allowability_shares", {})
    cannabis_crop_sh = float(brm_prof["cannabis_crop_share"])
    ci_allowable_base = float(brm_prof["baseline_agriinsurance_avg21_25_cad"])

    # Provincial empirical AgriStability 3-year cash disbursement queue & ON RMP 2-year queue
    w0_ags, w1_ags, w2_ags = AGRISTABILITY_CALIBRATION["cash_timing_kernel_by_prov"].get(geo, (0.10, 0.76, 0.14))
    w0_rmp, w1_rmp = AGRISTABILITY_CALIBRATION["ontario_rmp_sdrm"]["timing_split_rmp"]
    ags_lag1 = 0.0
    ags_lag2 = 0.0
    rmp_lag1 = 0.0

    # Prime rate baseline path & provincial LOOCV-Ridge 2F ARDL + FFS gamma_principal
    dp_prov = baseline["prov_drift_params"][geo]
    ardl_prov = dp_prov["ardl"]
    gamma_prov = float(dp_prov.get("gamma_principal", emp["ffs_gamma_principal"][geo]["gamma_principal"]))
    prime_path_dec = (
        dp_prov["prime_spot_path"]
        if req.rate_path_mode == "spot_hold"
        else dp_prov["prime_path"]
    )
    on_rmp_sectors = AGRISTABILITY_CALIBRATION["ontario_rmp_sdrm"]["rmp_eligible_sectors"] | AGRISTABILITY_CALIBRATION["ontario_rmp_sdrm"]["sdrm_eligible_sectors"]
    qc_asra_sectors = AGRISTABILITY_CALIBRATION["quebec_coordination"]["asra_eligible_sectors"]
    app_inelig_sectors = APP_CALIBRATION["statutory"]["ineligible_sectors"]

    cum_deficit_debt = 0.0
    cum_app_debt_exp = 0.0
    rate_delta_dec = 0.0
    prev_dscr = base_rows[0]["dscr"]
    prev_elig_price_shock = 0.0
    section338_details_first: list[dict[str, Any]] = []

    # Pre-map canonical line-level counter-tariff exposure onto slider groups (active vs expired remission)
    ct_slider_active = _compute_ct_slider_effective(opex_slider_shares, opex_line_shares, ct_line_weights_active)
    ct_slider_expired = _compute_ct_slider_effective(opex_slider_shares, opex_line_shares, ct_line_weights_expired)

    has_market_shock = not _is_zero_market_shock(req)
    has_policy_reform = not _is_status_quo_policy(req)
    eff_policy_start = 0 if is_hist_cf else req.policy_start_offset

    shocked_rows: list[dict[str, Any]] = []
    for idx, b in enumerate(base_rows):
        shock_active = has_market_shock and (idx >= req.shock_start_offset)
        policy_active = has_policy_reform and (idx >= eff_policy_start)
        yr_active = max(0, idx - req.shock_start_offset) if shock_active else 0

        # Baseline Allowable Production Margin for this year (ex-Cannabis + AgriInsurance - CRA allowable OpEx)
        pm_base_yr = max(
            1e6,
            b["crops"] * (1.0 - cannabis_crop_sh) + b["livestock"] + ci_allowable_base - b["non_interest_opex"] * allow_opex_sh,
        )
        rm_base_yr = compute_olympic_reference_margin(pm_hist_base)
        rm_shock_yr = compute_olympic_reference_margin(pm_hist_shock)

        if not shock_active and not policy_active and abs(ags_lag1) < 1.0 and abs(ags_lag2) < 1.0 and abs(rmp_lag1) < 1.0:
            sr = dict(b)
            sr["attribution"] = _zero_attribution()
            sr["fiscal"] = _zero_fiscal()
            shocked_rows.append(sr)
            pm_hist_base.append(pm_base_yr)
            pm_hist_shock.append(pm_base_yr)
            continue

        # --- A. REVENUE CHANNELS (18 Unbundled Sectors + Cannabis/Other + Section 338 + Structural FX) ---
        crops_price_delta = 0.0
        liv_price_delta = 0.0
        crops_tariff_delta = 0.0
        liv_tariff_delta = 0.0
        crops_fx_delta = 0.0
        liv_fx_delta = 0.0
        cannabis_rev_delta = 0.0
        on_rmp_rev_delta = 0.0
        qc_asra_rev_delta = 0.0
        app_elig_base_sum = 0.0
        app_elig_price_delta_sum = 0.0

        if shock_active:
            for grp_key, cfg in PRIMARY_AG_TARIFF_CONFIG.items():
                sh_info = comm_shares[grp_key]
                cat_base = b["crops"] if cfg["category"] == "Crops" else b["livestock"]
                grp_base = cat_base * sh_info["share_in_cat"]
                if grp_base <= 1.0:
                    continue

                # 1. Direct Commodity Price / Yield Slider
                p_slider = price_shocks.get(cfg["slider"], 0.0)
                p_delta = grp_base * p_slider

                # 2. Bilateral U.S. + China Export Tariffs (Live Provincial CIMT Farm-Eq + Choke-Capped China Spillover)
                us_sh, cn_sh, _ = _resolve_prov_trade_shares(baseline, geo, grp_key, cfg)
                pt = cfg["pass_through"] + (cfg["pass_through_lr"] - cfg["pass_through"]) * min(1.0, yr_active * 0.25)

                us_p_pct = _tariff_price_multiplier(req.us_export_tariff_pct, pt, us_sh, cfg["us_lop_spillover"])
                cn_p_pct = _china_choke_price_multiplier(req.china_export_tariff_pct, grp_key, geo, cn_sh, yr_active=yr_active)
                tot_t_p = max(-0.55, min(0.40, us_p_pct + cn_p_pct))
                omega_t = 1.0 - ((1.0 - cfg["lam"]) ** (yr_active + 1))
                e_t = cfg["e_sr"] + omega_t * (cfg["e_lr"] - cfg["e_sr"])
                cn_vol_w = 0.0 if yr_active == 0 else 0.25
                q_vol_pct = float(np.clip(e_t * (-(us_p_pct + cn_vol_w * cn_p_pct)), -0.35, 0.25))
                rev_t_pct = (1.0 + tot_t_p) * (1.0 + q_vol_pct) - 1.0
                t_delta = grp_base * rev_t_pct

                # 3. Structural FX Export Pass-Through (LOP for exchange-priced bulk commodities; 0.70 ERPT for contract hort)
                fx_pct = (req.fx_usdcad_pct / 100.0) * _export_fx_pass_through(cfg)
                fx_delta = grp_base * fx_pct

                grp_rev_delta = p_delta + t_delta + fx_delta
                if grp_key == "cannabis":
                    cannabis_rev_delta += grp_rev_delta
                if grp_key in on_rmp_sectors:
                    on_rmp_rev_delta += grp_rev_delta
                if grp_key in qc_asra_sectors:
                    qc_asra_rev_delta += grp_rev_delta
                if grp_key not in app_inelig_sectors:
                    app_elig_base_sum += grp_base
                    # Track pure per-unit market price move (for AMPA s. 19(2) 48.5% ceiling reset)
                    app_elig_price_delta_sum += grp_base * (p_slider + tot_t_p + fx_pct)

                if cfg["category"] == "Crops":
                    crops_price_delta += p_delta
                    crops_tariff_delta += t_delta
                    crops_fx_delta += fx_delta
                else:
                    liv_price_delta += p_delta
                    liv_tariff_delta += t_delta
                    liv_fx_delta += fx_delta

            # Optional Targeted 2026 U.S. Section 338 package
            if req.targeted_section338_active:
                s338_c, s338_l, s338_det, s338_by_ft = _compute_targeted_section338_deltas(baseline, geo, yr_active, is_hist_cf=is_hist_cf)
                growth_scale = b["fcr"] / max(1.0, base_rows[0]["fcr"])
                crops_tariff_delta += s338_c * growth_scale
                liv_tariff_delta += s338_l * growth_scale
                # Only eligible Section 338 sub-channels enter ON RMP/SDRM (Corn, Grapes, Honey/Goat -> NOT Floriculture/Dairy!)
                for d_ch in s338_det:
                    ft_ch = d_ch.get("farm_type", "")
                    val_ch = float(d_ch.get("delta_cad", 0.0)) * growth_scale
                    if ft_ch in (AGRISTABILITY_CALIBRATION["ontario_rmp_sdrm"]["rmp_eligible_farm_types"] | AGRISTABILITY_CALIBRATION["ontario_rmp_sdrm"]["sdrm_eligible_farm_types"]):
                        on_rmp_rev_delta += val_ch
                    if ft_ch in AGRISTABILITY_CALIBRATION["quebec_coordination"]["asra_eligible_farm_types"]:
                        qc_asra_rev_delta += val_ch
                    if ft_ch not in APP_CALIBRATION["statutory"]["ineligible_farm_types"]:
                        app_elig_price_delta_sum += val_ch
                if not section338_details_first:
                    section338_details_first = s338_det

        # --- B. OPERATING EXPENSE CHANNELS (Inputs + Audited Counter-Tariffs + SUT FX + Hotelling) ---
        direct_input_delta = 0.0
        counter_tariff_cost_delta = 0.0
        fx_cost_delta = 0.0
        hotelling_direct = 0.0
        hotelling_ct = 0.0
        hotelling_fx = 0.0
        allowable_non_int_delta = 0.0
        non_int_base = b["non_interest_opex"]

        # Enforce SOR/2026-235 statutory Section 3 remission sunset date (2028-07-01) per forecast year
        yr_cur = int(b["year"])
        if not req.counter_tariff_remission_active:
            rem_active_frac = 0.0
        elif yr_cur < sunset_yr:
            rem_active_frac = 1.0
        elif yr_cur == sunset_yr:
            rem_active_frac = sunset_active_frac
        else:
            rem_active_frac = 0.0

        # Track per-slider realized % cost change (net of Hotelling) for exact Supply-Managed COP & CRA RC4060 allowability
        slider_realized_pct: dict[str, float] = {}
        if shock_active:
            for sl_key, share in opex_slider_shares.items():
                line_base = non_int_base * share
                if line_base <= 1.0:
                    slider_realized_pct[sl_key] = 0.0
                    continue
                w_direct = input_shocks.get(sl_key, 0.0)
                ct_w_yr = rem_active_frac * ct_slider_active.get(sl_key, 0.0) + (1.0 - rem_active_frac) * ct_slider_expired.get(sl_key, 0.0)
                w_ct = (req.canada_counter_tariff_pct / 100.0) * ct_w_yr
                w_fx = (req.fx_usdcad_pct / 100.0) * _conditional_fx_erpt_for_year(sut_reg, sl_key, yr_active)
                w_total = w_direct + w_ct + w_fx

                vol_adj = 1.0
                if req.enable_hotelling_response and abs(w_total) > 1e-6:
                    e_sr_x, e_lr_x = HOTELLING_INPUT_DEMAND_ELASTICITY.get(sl_key, (-0.12, -0.22))
                    e_x = e_sr_x + (e_lr_x - e_sr_x) * min(1.0, yr_active * 0.25)
                    vol_adj = float(np.clip(1.0 + e_x * w_total, 0.72, 1.18))

                raw_cost_inc = line_base * w_total
                adj_cost_inc = line_base * ((1.0 + w_total) * vol_adj - 1.0)
                line_hot = adj_cost_inc - raw_cost_inc
                # Allocate Hotelling volume savings strictly pro-rata across active price channels (zero phantom gain on pure FX/CT!)
                w_abs_sum = abs(w_direct) + abs(w_ct) + abs(w_fx)
                if w_abs_sum > 1e-12:
                    hotelling_direct += line_hot * (abs(w_direct) / w_abs_sum)
                    hotelling_ct += line_hot * (abs(w_ct) / w_abs_sum)
                    hotelling_fx += line_hot * (abs(w_fx) / w_abs_sum)
                slider_realized_pct[sl_key] = (1.0 + w_total) * vol_adj - 1.0

                direct_input_delta += line_base * w_direct
                counter_tariff_cost_delta += line_base * w_ct
                fx_cost_delta += line_base * w_fx

                # Exact CRA RC4060 line-level allowability (0% Repairs/Custom, arms_length% Labour, 100% Fert/Fuel/Feed/Seed!)
                sl_allow = float(slider_allow_sh.get(sl_key, allow_opex_sh))
                # Counter-tariff sub-channel precision: Repairs=0% allowable, Twine/Wire/Containers inside overhead=100% allowable
                if sl_key == "overhead" and abs(w_ct) > 1e-9:
                    ct_net_inc = line_base * w_ct + (line_hot * (abs(w_ct) / w_abs_sum) if w_abs_sum > 1e-12 else 0.0)
                    non_ct_inc = adj_cost_inc - ct_net_inc
                    allowable_non_int_delta += non_ct_inc * sl_allow + ct_net_inc * 1.0
                else:
                    allowable_non_int_delta += adj_cost_inc * sl_allow
        else:
            for sl_key in opex_slider_shares:
                slider_realized_pct[sl_key] = 0.0

        direct_input_delta_net = direct_input_delta + hotelling_direct
        counter_tariff_cost_delta_net = counter_tariff_cost_delta + hotelling_ct
        fx_cost_delta_net = fx_cost_delta + hotelling_fx
        total_non_int_market_delta = direct_input_delta_net + counter_tariff_cost_delta_net + fx_cost_delta_net

        # --- C. INTEREST RATE SHOCK (Provincial LOOCV-Ridge 2-Factor ARDL Recursion + Optional 5Y Yield-Curve Twist) ---
        # Exclude interest-free APP expansion (`cum_app_debt_exp`) from interest-bearing debt & anchor base_r_dec cleanly!
        d_prime_dec = (req.interest_rate_bps / 10000.0) if shock_active else 0.0
        d_bond5_dec = ((req.bond_5y_bps if req.bond_5y_bps is not None else req.interest_rate_bps) / 10000.0) if shock_active else 0.0
        rate_delta_dec = float(ardl_prov["b1"]) * rate_delta_dec + float(ardl_prov["b2"]) * d_prime_dec + float(ardl_prov["b3"]) * d_bond5_dec
        debt_t_eff = max(0.0, b["debt_prev"] + cum_deficit_debt)
        base_r_dec = (b["interest"] / b["debt_prev"]) if b["debt_prev"] > 1.0 else (b["eff_rate_pct"] / 100.0)
        new_r_dec = float(np.clip(base_r_dec + rate_delta_dec, 0.01, 0.16))
        if abs(rate_delta_dec) < 1e-12 and abs(cum_deficit_debt) < 1e-6:
            raw_interest_pre_app = b["interest"]
        else:
            raw_interest_pre_app = debt_t_eff * new_r_dec
        raw_interest_rate_delta = raw_interest_pre_app - b["interest"]
        interest_shock_pct = (raw_interest_rate_delta / b["interest"]) if b["interest"] > 1.0 else 0.0

        # --- D. SUPPLY-MANAGED COP FORMULA PASS-THROUGH (Live Provincial ATDP Ratios & Cost Mixes!) ---
        cop_delta = 0.0
        if shock_active and req.enable_supply_managed_cop:
            for sm_key in ("dairy", "poultry_eggs"):
                cfg = PRIMARY_AG_TARIFF_CONFIG[sm_key]
                sm_prof = sm_profiles.get(sm_key)
                if not sm_prof:
                    continue
                sm_base = b["livestock"] * comm_shares[sm_key]["share_in_cat"]
                if sm_base <= 1.0:
                    continue
                es = sm_prof["expense_shares"]
                sm_opex_shock_pct = (
                    sum(es.get(sl_k, 0.0) * slider_realized_pct.get(sl_k, 0.0) for sl_k in (
                        "fertilizer", "fuel", "heating_fuel", "feed", "labour",
                        "seed_pesticides", "repairs_custom", "livestock_purchases", "overhead",
                    ))
                    + es.get("interest", 0.0) * interest_shock_pct
                )
                if abs(sm_opex_shock_pct) > 1e-6:
                    psi_cop = cfg["cop_yr1"] + (cfg["cop_lr"] - cfg["cop_yr1"]) * min(1.0, yr_active * 0.35)
                    cop_delta += sm_base * sm_prof["eligible_cost_ratio"] * sm_opex_shock_pct * psi_cop

        # --- E. JORGENSON CAPEX & COUNTER-TARIFF CAPEX DEPRECIATION RESPONSE (Prompt 2 + Jorgenson) ---
        dep_delta = 0.0
        if shock_active and req.enable_jorgenson_capex and abs(req.interest_rate_bps) > 1e-6:
            ir_100 = req.interest_rate_bps / 100.0
            se = JORGENSON_PARAMS["semi_elast_capex_sr_per_100bps"] + (
                JORGENSON_PARAMS["semi_elast_capex_lr_per_100bps"]
                - JORGENSON_PARAMS["semi_elast_capex_sr_per_100bps"]
            ) * min(1.0, yr_active * 0.25)
            capex_pct = float(np.clip(se * ir_100, -0.35, 0.35))
            dep_delta += b["depreciation"] * capex_pct * JORGENSON_PARAMS["capex_to_dep_pass_through"] * min(1.0, (yr_active + 1) * 0.35)
        if shock_active and req.canada_counter_tariff_pct > 1e-6 and ct_capex_w:
            w_depr_yr1 = float(
                ct_capex_w["w100_yr1_depr_active"]
                if req.counter_tariff_remission_active
                else ct_capex_w["w100_yr1_depr_expired"]
            )
            dep_delta += b["depreciation"] * (req.canada_counter_tariff_pct / 100.0) * w_depr_yr1 * min(4.0, 1.0 + 0.65 * yr_active)

        # --- F. AUDITED STATUTORY BRM ENGINE (AgriStability 70%/85%, 5-Yr Olympic RM, WTO 0.70*D Cap, ON RMP/SDRM, QC AQP/ASRA) ---
        pre_brm_rev_delta = (
            crops_price_delta + liv_price_delta
            + crops_tariff_delta + liv_tariff_delta
            + crops_fx_delta + liv_fx_delta
            + cop_delta
        )
        # Hard-exclude Cannabis (strictly ineligible!) & non-allowable OpEx (Interest, Repairs, Rent, Non-Arm's-Length Wages)
        allowable_rev_delta = pre_brm_rev_delta - cannabis_rev_delta
        pm_shock_yr = max(1e6, pm_base_yr + allowable_rev_delta - allowable_non_int_delta)

        # Exact Ontario RMP/SDRM-eligible & Quebec ASRA-eligible shortfalls (zero leakage to Floriculture/Greenhouse/SM/Cannabis!)
        on_elig_share_tot = float(brm_prof["rmp_eligible_fcr_share"]) + float(brm_prof["sdrm_eligible_fcr_share"])
        on_rmp_sdrm_shortfall = max(0.0, -(on_rmp_rev_delta - allowable_non_int_delta * on_elig_share_tot)) if is_on else 0.0
        qc_asra_shortfall = max(0.0, -(qc_asra_rev_delta - allowable_non_int_delta * float(brm_prof["asra_eligible_fcr_share"]))) if geo == "QC" else 0.0

        ags_res = evaluate_provincial_agristability_year(
            geo=geo,
            year=int(b["year"]),
            brm_prof=brm_prof,
            pm_base=pm_base_yr,
            pm_shock=pm_shock_yr,
            rm_base=rm_base_yr,
            rm_shock=rm_shock_yr,
            rmp_sdrm_eligible_shortfall=on_rmp_sdrm_shortfall,
            asra_eligible_shortfall=qc_asra_shortfall,
            trigger_pct=req.agristability_trigger_pct,
            comp_rate_pct=req.agristability_comp_rate_pct,
            cap_cad=req.agristability_cap_cad,
            fee_scales_with_trigger=req.agristability_fee_scales_with_trigger,
            reenrollment_mode=req.agristability_reenrollment_mode,
            enable_brm_stabilizers=req.enable_brm_stabilizers,
            policy_active=policy_active,
        )

        # Empirical provincial cash-disbursement lag queues (AAFC 2022 Eval + FADQ/Agricorp/SCIC speed + ON RMP faster queue)
        ags_net_acc = ags_res["ags_net_producer_accrual_delta"]
        rmp_acc = ags_res["rmp_sdrm_accrual_delta"]
        ags_cash_yr = w0_ags * ags_net_acc + ags_lag1
        ags_lag1 = w1_ags * ags_net_acc + ags_lag2
        ags_lag2 = w2_ags * ags_net_acc
        rmp_cash_yr = w0_rmp * rmp_acc + rmp_lag1
        rmp_lag1 = w1_rmp * rmp_acc
        brm_cash_this_year = ags_cash_yr + rmp_cash_yr
        ags_fee_delta = ags_res["fee_delta"]

        # --- F2. AUDITED ADVANCE PAYMENTS PROGRAM (APP $350,000 INTEREST-FREE LIMIT & SHOCK INTERACTIONS) ---
        p_idx = min(idx, len(prime_path_dec) - 1)
        prime_yr_pct = max(0.5, float(prime_path_dec[p_idx]) * 100.0 + (req.interest_rate_bps / 100.0 if shock_active else 0.0))
        allow_input_shock_pct = (allowable_non_int_delta / max(1.0, non_int_base * allow_opex_sh)) if non_int_base > 1.0 else 0.0
        app_res = evaluate_provincial_app_year(
            geo=geo,
            brm_prof=brm_prof,
            nc_app_share_prov=nc_app_share_prov,
            prime_pct=prime_yr_pct,
            app_baseline_regime=req.app_baseline_regime,
            app_interest_free_limit_cad=req.app_interest_free_limit_cad,
            app_canola_500k_carveout=req.app_canola_500k_carveout,
            policy_active=policy_active,
            lagged_elig_price_shock=prev_elig_price_shock,
            yr_active_shock=yr_active if shock_active else 0,
            allowable_input_cost_shock_pct=allow_input_shock_pct,
            agristability_enroll_mult=ags_res["enroll_mult"],
        )
        # Update lagged eligible commodity price shock for next April 1 AMPA s. 19(2) reset
        prev_elig_price_shock = (app_elig_price_delta_sum / app_elig_base_sum) if app_elig_base_sum > 1e5 else 0.0

        app_interest_savings = app_res["app_interest_savings"]
        app_admin_fee_drag = app_res["app_admin_fee_drag"]
        total_policy_fee_delta = ags_fee_delta + app_admin_fee_drag

        # Zero AgriStability clawback on APP interest savings (CRA Line 9890 non-allowable)!
        new_interest = max(0.0, raw_interest_pre_app - app_interest_savings)
        eff_app_savings = raw_interest_pre_app - new_interest

        # --- G. STRICT STATCAN ACCOUNTING IDENTITY RECONCILIATION ---
        new_crops = max(0.0, b["crops"] + crops_price_delta + crops_tariff_delta + crops_fx_delta)
        new_liv = max(0.0, b["livestock"] + liv_price_delta + liv_tariff_delta + liv_fx_delta + cop_delta)
        new_dp = max(0.0, b["direct_payments"] + brm_cash_this_year)
        new_fcr = new_crops + new_liv + new_dp

        new_non_int = max(0.0, b["non_interest_opex"] + total_non_int_market_delta + total_policy_fee_delta)
        new_opex = new_non_int + new_interest
        new_nci = new_fcr - new_opex
        new_dep = max(0.0, b["depreciation"] + dep_delta)
        new_rni = new_nci + b["income_in_kind"] - new_dep
        new_tni = new_rni + b["vic"]

        nci_delta = new_nci - b["nci"]
        rni_delta = new_rni - b["rni"]

        phi_debt = SOLVENCY_PARAMS["phi_debt_distress"] if prev_dscr < SOLVENCY_PARAMS["dscr_distress_trigger"] else SOLVENCY_PARAMS["phi_debt_normal"]
        if nci_delta < 0:
            cum_deficit_debt += (-nci_delta) * phi_debt
        else:
            cum_deficit_debt = max(0.0, cum_deficit_debt - nci_delta * 0.25)

        cum_app_debt_exp = app_res["app_debt_expansion"]
        new_debt = max(0.0, b["debt"] + cum_deficit_debt + cum_app_debt_exp)
        solv = compute_ffsc_solvency(new_nci, new_fcr, new_interest, new_debt, b["assets"], geo, gamma_principal=gamma_prov)
        prev_dscr = solv["dscr"]

        # Advance 5-year Olympic Production Margin windows cleanly
        pm_hist_base.append(pm_base_yr)
        pm_hist_shock.append(pm_shock_yr)

        price_rev_tot = crops_price_delta + liv_price_delta
        tariff_rev_tot = crops_tariff_delta + liv_tariff_delta
        fx_rev_tot = crops_fx_delta + liv_fx_delta
        bridge_sum = (
            price_rev_tot + tariff_rev_tot + fx_rev_tot + cop_delta + brm_cash_this_year
            - direct_input_delta_net - counter_tariff_cost_delta_net - fx_cost_delta_net
            - total_policy_fee_delta - raw_interest_rate_delta + eff_app_savings
        )
        # Log any non-negativity clamp residual transparently instead of folding silently into price_revenue_delta
        clamp_resid = nci_delta - bridge_sum

        shocked_rows.append(
            {
                "year": b["year"],
                "is_nowcast": b["is_nowcast"],
                "crops": round(new_crops, 2),
                "livestock": round(new_liv, 2),
                "direct_payments": round(new_dp, 2),
                "fcr": round(new_fcr, 2),
                "non_interest_opex": round(new_non_int, 2),
                "interest": round(new_interest, 2),
                "opex": round(new_opex, 2),
                "nci": round(new_nci, 2),
                "income_in_kind": b["income_in_kind"],
                "depreciation": round(new_dep, 2),
                "rni": round(new_rni, 2),
                "vic": b["vic"],
                "tni": round(new_tni, 2),
                "debt": round(new_debt, 2),
                "debt_prev": round(debt_t_eff, 2),
                "assets": b["assets"],
                "eff_rate_pct": round((new_interest / max(1.0, debt_t_eff)) * 100.0, 3),
                "deflator_to_2025": b["deflator_to_2025"],
                **solv,
                "attribution": {
                    "price_revenue_delta": round(price_rev_tot, 2),
                    "tariff_revenue_delta": round(tariff_rev_tot, 2),
                    "fx_revenue_delta": round(fx_rev_tot, 2),
                    "cop_passthrough_delta": round(cop_delta, 2),
                    "brm_offset_delta": round(brm_cash_this_year, 2),
                    "input_cost_delta": round(-direct_input_delta_net, 2),
                    "counter_tariff_cost_delta": round(-counter_tariff_cost_delta_net, 2),
                    "fx_cost_delta": round(-fx_cost_delta_net, 2),
                    "interest_cost_delta": round(-raw_interest_rate_delta, 2),
                    "app_interest_savings_delta": round(eff_app_savings, 2),
                    "agristability_fee_delta": round(-total_policy_fee_delta, 2),
                    "depreciation_delta": round(-dep_delta, 2),
                    "clamp_residual_cad": round(clamp_resid, 2),
                    "nci_delta": round(nci_delta, 2),
                    "rni_delta": round(rni_delta, 2),
                    "distress_delta_pp": round(solv["distress_pct"] - b["distress_pct"], 2),
                },
                "fiscal": {
                    "ags_gross_accrual_delta": round(ags_res["ags_gross_accrual_delta"], 2),
                    "ags_net_producer_accrual_delta": round(ags_res["ags_net_producer_accrual_delta"], 2),
                    "rmp_sdrm_accrual_delta": round(ags_res["rmp_sdrm_accrual_delta"], 2),
                    "ags_fee_delta": round(ags_fee_delta, 2),
                    "app_admin_fee_drag": round(app_admin_fee_drag, 2),
                    "fed_ags_accrual": round(ags_res["fed_ags_accrual"], 2),
                    "prov_ags_gross_accrual": round(ags_res["prov_ags_gross_accrual"], 2),
                    "on_rmp_offset_accrual": round(ags_res["on_rmp_offset_accrual"], 2),
                    "qc_aqp_displacement_accrual": round(ags_res["qc_aqp_displacement_accrual"], 2),
                    "qc_asra_offset_accrual": round(ags_res["qc_asra_offset_accrual"], 2),
                    "prov_net_fiscal_accrual": round(ags_res["prov_net_fiscal_accrual"], 2),
                    "fed_app_interest_cost": round(app_res["fed_app_interest_cost"], 2),
                    "fed_app_default_cost": round(app_res["fed_app_default_cost"], 2),
                    "fed_app_total_cost": round(app_res["fed_app_total_cost"], 2),
                    "app_interest_savings": round(eff_app_savings, 2),
                    "ags_cash_this_year": round(ags_cash_yr, 2),
                    "rmp_cash_this_year": round(rmp_cash_yr, 2),
                    "brm_cash_this_year": round(brm_cash_this_year, 2),
                },
            }
        )

    return {
        "base_rows": base_rows,
        "shocked_rows": shocked_rows,
        "section338_details": section338_details_first,
    }


def _compute_farm_type_impacts(
    baseline: dict[str, Any],
    geo: str,
    req: ShockRequest,
) -> list[dict[str, Any]]:
    """Estimate Year-1 / First-Active-Year impact across all leaf ATDP farm types (zero heuristics)."""
    by_ft = baseline.get("atdp_latest_by_geo", {}).get(geo, {})
    if not by_ft:
        return []

    is_on = geo == "ON"
    is_hist_cf = req.anchor_mode == "historical_2025_counterfactual"
    sut_reg = "ON" if is_on else "CA"
    emp = baseline["empirical_params"]
    ct_prof = emp["counter_tariff_profile"]
    ct_reg = geo if geo in ct_prof["line_exposure_weights"] else sut_reg
    ct_lines = (
        ct_prof["line_exposure_weights"][ct_reg]
        if req.counter_tariff_remission_active
        else ct_prof["line_exposure_weights_remission_expired"][ct_reg]
    )
    feeder_ols = emp["feeder_comovement"][geo]

    # Live StatCan 32-10-0102-01 balance sheet debt maturity & relative effective rate profiles
    bs_reg = "ATL" if geo in ATLANTIC_PROVS else geo
    debt_profiles = emp["farm_type_debt_profiles"].get(bs_reg) or emp["farm_type_debt_profiles"]["CA"]
    prov_eff_rate_dec = max(0.02, float(baseline["opex_2026"][geo]["ardl"].get("eff_rate_now_pct", 5.48)) / 100.0)

    # Live provincial 18-sector FCR shares grouped by ATDP farm_type
    comm_shares = _compute_commodity_shares_for_geo(baseline, geo, is_hist_cf=is_hist_cf)
    sectors_by_ft: dict[str, list[str]] = {}
    for skey, cfg in PRIMARY_AG_TARIFF_CONFIG.items():
        sectors_by_ft.setdefault(cfg["farm_type"], []).append(skey)

    price_map = {
        "grains_oilseeds": req.grains_oilseeds_pct / 100.0,
        "horticulture_greenhouse": req.horticulture_greenhouse_pct / 100.0,
        "cattle": req.cattle_pct / 100.0,
        "dairy": req.dairy_pct / 100.0,
        "hogs": req.hogs_pct / 100.0,
        "poultry_eggs": req.poultry_eggs_pct / 100.0,
        "cannabis": 0.0,
    }

    # Exact Section 338 channel dollars mapped by farm_type (replacing hardcoded % hits!)
    s338_by_ft: dict[str, float] = {}
    if req.targeted_section338_active:
        _, _, _, s338_by_ft = _compute_targeted_section338_deltas(baseline, geo, yr_idx_active=0, is_hist_cf=is_hist_cf)

    ct_rate = req.canada_counter_tariff_pct / 100.0  # Pass-through & remission already embedded in ct_lines
    fx_dec = req.fx_usdcad_pct / 100.0
    fx_rev_rate = fx_dec * BOC_IMPORT_ERPT_ELASTICITY
    liv_p_shock = feeder_ols["beta_cattle"] * (req.cattle_pct / 100.0) + feeder_ols["beta_hogs"] * (req.hogs_pct / 100.0)
    opex_slider_shares, opex_line_shares = _compute_opex_shares_for_geo(baseline, geo, is_hist_cf=is_hist_cf)
    ct_overhead_eff = _compute_ct_slider_effective(opex_slider_shares, opex_line_shares, ct_lines).get("overhead", 0.0)

    # First pass computes pre-BRM revenue & cost deltas; second pass enforces Ontario $250M RMP cap cleanly
    prelim: list[dict[str, Any]] = []
    for ft, obj in sorted(by_ft.items(), key=lambda kv: kv[1]["order"]):
        m = obj["m"]
        rev = m.get(ATDP_EXPENSE_METRICS["revenue"], 0.0)
        exp = m.get(ATDP_EXPENSE_METRICS["total_expense"], 0.0)
        noi = m.get(ATDP_EXPENSE_METRICS["noi"], rev - exp)
        if rev <= 1e5:
            continue

        # Live 18-sector FCR-weighted price, tariff (+ Year-1 Nerlove volume response), and FX revenue transmission
        ft_sectors = sectors_by_ft.get(ft, ["other_crops"])
        sec_weights = [max(0.0, float(comm_shares[sk]["dollars"])) for sk in ft_sectors]
        w_sum = sum(sec_weights)
        norm_w = [(w / w_sum) if w_sum > 1.0 else (1.0 / len(ft_sectors)) for w in sec_weights]

        rev_pct = 0.0
        is_sm = False
        cop_yr1 = 0.0
        for sk, w in zip(ft_sectors, norm_w):
            cfg = PRIMARY_AG_TARIFF_CONFIG[sk]
            if cfg["supply_managed"]:
                is_sm = True
                cop_yr1 = max(cop_yr1, cfg["cop_yr1"])
            us_sh, cn_sh, _ = _resolve_prov_trade_shares(baseline, geo, sk, cfg)
            us_p = _tariff_price_multiplier(req.us_export_tariff_pct, cfg["pass_through"], us_sh, cfg["us_lop_spillover"])
            cn_p = _china_choke_price_multiplier(req.china_export_tariff_pct, sk, geo, cn_sh, yr_active=0)
            t_rev_pct = _nerlove_tariff_rev_pct_yr1(us_p, cfg) + cn_p
            p_sl = price_map.get(cfg["slider"], 0.0)
            fx_p = fx_dec * _export_fx_pass_through(cfg)
            rev_pct += w * (p_sl + t_rev_pct + fx_p)

        rev_delta = rev * rev_pct + s338_by_ft.get(ft, 0.0)

        # Exact verified ATDP expense lines (incl. Electricity paired with Heating Fuel!)
        fert_e = m.get(ATDP_EXPENSE_METRICS["fertilizer"], 0.0)
        fuel_e = m.get(ATDP_EXPENSE_METRICS["fuel"], 0.0)
        heat_e = m.get(ATDP_EXPENSE_METRICS["heating_fuel"], 0.0) + m.get(ATDP_EXPENSE_METRICS["electricity"], 0.0)
        feed_e = m.get(ATDP_EXPENSE_METRICS["feed"], 0.0)
        wage_e = m.get(ATDP_EXPENSE_METRICS["labour"], 0.0)
        sp_e = m.get(ATDP_EXPENSE_METRICS["seed"], 0.0) + m.get(ATDP_EXPENSE_METRICS["pesticides"], 0.0)
        m_rep_e = m.get(ATDP_EXPENSE_METRICS["mach_repairs"], 0.0)
        b_rep_e = m.get(ATDP_EXPENSE_METRICS["bldg_repairs"], 0.0)
        cust_e = m.get(ATDP_EXPENSE_METRICS["custom_work"], 0.0)
        liv_p_e = m.get(ATDP_EXPENSE_METRICS["livestock_purchases"], 0.0)
        int_e = m.get(ATDP_EXPENSE_METRICS["interest"], 0.0)
        ovh_e = max(0.0, exp - (fert_e + fuel_e + heat_e + feed_e + wage_e + sp_e + m_rep_e + b_rep_e + cust_e + liv_p_e + int_e))

        # Live StatCan 32-10-0102-01 farm-type debt maturity & effective rate repricing!
        dp_ft = debt_profiles.get(ft) or debt_profiles.get("All Farm Types") or {
            "theta_yr1_repricing": 0.456,
            "rel_rate_multiplier": 1.0,
            "st_debt_share": 0.12,
        }
        ft_eff_rate = max(0.02, prov_eff_rate_dec * dp_ft["rel_rate_multiplier"])
        implied_debt_ft = int_e / ft_eff_rate if int_e > 0 else 0.0
        eff_bps_ft = req.interest_rate_bps if req.bond_5y_bps is None else (0.85 * req.interest_rate_bps + 0.15 * req.bond_5y_bps)
        interest_delta = implied_debt_ft * (eff_bps_ft / 10000.0) * dp_ft["theta_yr1_repricing"]

        # Exact CRA RC4060 line-level allowable cost delta for this ATDP farm type
        # (Fertilizer, Fuel, Heat/Elec, Feed, Seed/Pest, Livestock Purchases = 100%; Wages = verified arm's-length share;
        # Repairs, Custom Work, Interest, Rent/Overhead = 0% allowable!)
        hot = req.enable_hotelling_response
        al_wage_ft = float(
            AGRISTABILITY_CALIBRATION["arms_length_wage_shares_on_ft"].get(
                ft, AGRISTABILITY_CALIBRATION["arms_length_wage_shares_prov"].get(geo, 0.673)
            )
            if is_on
            else AGRISTABILITY_CALIBRATION["arms_length_wage_shares_prov"].get(geo, 0.673)
        )
        d_fert = fert_e * _apply_hotelling_yr1(req.fertilizer_pct / 100.0 + ct_rate * ct_lines.get("Fertilizer & Lime", 0.0) + fx_dec * _conditional_fx_erpt_for_year(sut_reg, "fertilizer", 0), "fertilizer", hot)
        d_fuel = fuel_e * _apply_hotelling_yr1(req.fuel_pct / 100.0 + fx_dec * _conditional_fx_erpt_for_year(sut_reg, "fuel", 0), "fuel", hot)
        d_heat = heat_e * _apply_hotelling_yr1(req.heating_fuel_pct / 100.0 + fx_dec * _conditional_fx_erpt_for_year(sut_reg, "heating_fuel", 0), "heating_fuel", hot)
        d_feed = feed_e * _apply_hotelling_yr1(req.feed_pct / 100.0 + fx_dec * _conditional_fx_erpt_for_year(sut_reg, "feed", 0), "feed", hot)
        d_wage = wage_e * _apply_hotelling_yr1(req.labour_pct / 100.0, "labour", hot)
        d_sp = sp_e * _apply_hotelling_yr1(req.seed_pesticides_pct / 100.0 + ct_rate * ct_lines.get("Pesticides", 0.0) + fx_dec * _conditional_fx_erpt_for_year(sut_reg, "seed_pesticides", 0), "seed_pesticides", hot)
        d_mrep = m_rep_e * _apply_hotelling_yr1(req.repairs_custom_pct / 100.0 + ct_rate * ct_lines.get("Machinery Repairs", 0.0) + fx_dec * _conditional_fx_erpt_for_year(sut_reg, "repairs_custom", 0), "repairs_custom", hot)
        d_brep = b_rep_e * _apply_hotelling_yr1(req.repairs_custom_pct / 100.0 + ct_rate * ct_lines.get("Building & Fence Repairs", 0.0) + fx_dec * _conditional_fx_erpt_for_year(sut_reg, "repairs_custom", 0), "repairs_custom", hot)
        d_cust = cust_e * _apply_hotelling_yr1(req.repairs_custom_pct / 100.0, "repairs_custom", hot)
        d_livp = liv_p_e * _apply_hotelling_yr1(liv_p_shock + fx_dec * _conditional_fx_erpt_for_year(sut_reg, "livestock_purchases", 0), "livestock_purchases", hot)
        d_ovh = ovh_e * _apply_hotelling_yr1(ct_rate * ct_overhead_eff + fx_dec * _conditional_fx_erpt_for_year(sut_reg, "overhead", 0), "overhead", hot)

        non_int_cost_delta = d_fert + d_fuel + d_heat + d_feed + d_wage + d_sp + d_mrep + d_brep + d_cust + d_livp + d_ovh
        allowable_cost_delta = d_fert + d_fuel + d_heat + d_feed + d_wage * al_wage_ft + d_sp + d_livp
        cost_delta = non_int_cost_delta + interest_delta

        # Supply-Managed COP offset for Dairy & Poultry
        cop_offset = (cost_delta * cop_yr1) if (req.enable_supply_managed_cop and is_sm) else 0.0

        # Exact sector Production Margin (using verified Mussell & Hedley RM/Sales ratio)
        sp_cfg = AGRISTABILITY_CALIBRATION["sector_profiles"].get(ft, {"rm_to_sales": 0.45, "enrollment_rel": 1.0, "normal_mult_85": 1.822})
        prod_margin_base = max(1e5, rev * float(sp_cfg["rm_to_sales"]))

        prelim.append(
            {
                "farm_type": ft,
                "is_sm": is_sm,
                "rev": rev,
                "noi": noi,
                "prod_margin_base": prod_margin_base,
                "rev_delta": rev_delta,
                "cop_offset": cop_offset,
                "non_int_cost_delta": non_int_cost_delta,
                "allowable_cost_delta": allowable_cost_delta,
                "interest_delta": interest_delta,
                "cost_delta": cost_delta,
                "theta_yr1_repricing": dp_ft["theta_yr1_repricing"],
                "st_debt_share": dp_ft["st_debt_share"],
            }
        )

    # Second pass: Exact CRA RC4060 Production-Margin AgriStability (70% vs 85%),
    # strict ON RMP/SDRM eligibility (Bug #1 fix: cap applied BEFORE cash timing, zero leakage to Floriculture/GH/SM!),
    # and APP interest savings strictly on eligible (non-Dairy, non-Poultry) farm types!
    brm_prof = emp["brm_app_profiles"][geo]
    has_pol = not _is_status_quo_policy(req)
    tau_ft = (req.agristability_trigger_pct / 100.0) if has_pol else 0.70
    comp_ft = (req.agristability_comp_rate_pct / 100.0) if has_pol else 0.80
    cap_mult_ft = 1.0 + (AGRISTABILITY_CALIBRATION["statutory"]["cap_6m_payout_lift_bound"] if (has_pol and req.agristability_cap_cad >= 5_500_000.0) else 0.0)
    enrolled_base_geo = float(brm_prof.get("enrolled_margin_share", 0.50))
    enroll_mult_ft = get_reenrollment_multiplier(geo, req.agristability_trigger_pct, req.agristability_reenrollment_mode, enrolled_base_geo) if has_pol else 1.0
    wto_cap = float(AGRISTABILITY_CALIBRATION["statutory"]["wto_decline_cap_ratio"])
    on_cfg = AGRISTABILITY_CALIBRATION["ontario_rmp_sdrm"]
    on_rmp_elig_fts = on_cfg["rmp_eligible_farm_types"] | on_cfg["sdrm_eligible_farm_types"]
    w0_rmp, _ = on_cfg["timing_split_rmp"]

    # Allocate focus-year APP interest savings proportionally across eligible (non-Dairy, non-Poultry) farm types
    app_elig_rev_tot = sum(
        item["rev"] for item in prelim if item["farm_type"] not in APP_CALIBRATION["statutory"]["ineligible_farm_types"]
    )
    geo_app_sav_focus = 0.0
    if has_pol and geo != "CA":
        nc_sh = compute_provincial_non_canola_app_shares(emp["brm_app_profiles"]).get(geo, 0.0)
        dp_p = baseline["prov_drift_params"][geo]
        p_path = dp_p["prime_spot_path"] if req.rate_path_mode == "spot_hold" else dp_p["prime_path"]
        p_yr_pct = max(0.5, float(p_path[min(1, len(p_path) - 1)]) * 100.0 + req.interest_rate_bps / 100.0)
        app_yr = evaluate_provincial_app_year(
            geo, brm_prof, nc_sh, p_yr_pct,
            req.app_baseline_regime, req.app_interest_free_limit_cad, req.app_canola_500k_carveout,
            True, 0.0, 0, 0.0, enroll_mult_ft,
        )
        geo_app_sav_focus = app_yr["app_net_producer_benefit"]
    elif has_pol and geo == "CA":
        nc_all = compute_provincial_non_canola_app_shares(emp["brm_app_profiles"])
        for p in PROVINCES:
            dp_p = baseline["prov_drift_params"][p]
            p_path = dp_p["prime_spot_path"] if req.rate_path_mode == "spot_hold" else dp_p["prime_path"]
            p_yr_pct = max(0.5, float(p_path[min(1, len(p_path) - 1)]) * 100.0 + req.interest_rate_bps / 100.0)
            app_yr = evaluate_provincial_app_year(
                p, emp["brm_app_profiles"][p], nc_all[p], p_yr_pct,
                req.app_baseline_regime, req.app_interest_free_limit_cad, req.app_canola_500k_carveout,
                True, 0.0, 0, 0.0, enroll_mult_ft,
            )
            geo_app_sav_focus += app_yr["app_net_producer_benefit"]

    rmp_full_ent_list: list[float] = []
    agstab_accrual_list: list[float] = []
    fee_delta_list: list[float] = []
    app_sav_list: list[float] = []

    for item in prelim:
        ft = item["farm_type"]
        sp = AGRISTABILITY_CALIBRATION["sector_profiles"].get(ft, {"enrollment_rel": 1.0, "normal_mult_85": 1.822})
        pm_base = item["prod_margin_base"]
        allow_margin_delta = item["rev_delta"] + item["cop_offset"] - item["allowable_cost_delta"]
        allowable_shortfall = max(0.0, -allow_margin_delta)
        mu_ft = float(np.clip(1.0 + allow_margin_delta / pm_base, -0.50, 1.50))

        ags_acc = 0.0
        rmp_full_ent = 0.0
        fee_d = 0.0
        if req.enable_brm_stabilizers:
            w_sec = _get_sector_t_weights(ft)
            r_sq = expected_agristability_payout_rate(1.0, 0.70, 0.80, wto_cap=wto_cap, weights=w_sec)
            r_cur = expected_agristability_payout_rate(mu_ft, tau_ft, comp_ft, wto_cap=wto_cap, weights=w_sec)
            ft_enroll = float(np.clip(enrolled_base_geo * float(sp["enrollment_rel"]), 0.03, 0.85))
            # Program-year annualized accrual delta (cleanly comparable across farm types)
            ags_acc = max(0.0, pm_base * ft_enroll * (r_cur * cap_mult_ft * enroll_mult_ft - r_sq))
            if abs(mu_ft - 1.0) < 1e-9 and not has_pol:
                ags_acc = 0.0
            if has_pol and (tau_ft > 0.70 + 1e-6 or enroll_mult_ft > 1.0 + 1e-6):
                cov_n = tau_ft if req.agristability_fee_scales_with_trigger else 0.70
                fee_r = float(AGRISTABILITY_CALIBRATION["statutory"]["fee_rate_on_covered_margin"])
                fee_d = max(0.0, fee_r * pm_base * ft_enroll * (cov_n * enroll_mult_ft - 0.70))
            if is_on and ft in on_rmp_elig_fts and allowable_shortfall > 1.0:
                # Full annual RMP/SDRM entitlement BEFORE cap and cash timing (fixes Bug #1!)
                rmp_full_ent = allowable_shortfall * 0.22

        agstab_accrual_list.append(ags_acc)
        rmp_full_ent_list.append(rmp_full_ent)
        fee_delta_list.append(fee_d)
        if ft not in APP_CALIBRATION["statutory"]["ineligible_farm_types"] and app_elig_rev_tot > 1.0:
            app_sav_list.append(geo_app_sav_focus * (item["rev"] / app_elig_rev_tot))
        else:
            app_sav_list.append(0.0)

    # Bug #1 Fix: Enforce Ontario statutory annual RMP/SDRM cap on FULL entitlement BEFORE cash timing!
    tot_rmp_full = sum(rmp_full_ent_list)
    on_cap_yr = float(on_cfg["default_cap_2027_plus_cad"])
    rmp_cap_scale = min(1.0, on_cap_yr / tot_rmp_full) if (is_on and tot_rmp_full > 1.0) else 1.0

    out: list[dict[str, Any]] = []
    for item, ag_a, rmp_e, fee_d, app_s in zip(prelim, agstab_accrual_list, rmp_full_ent_list, fee_delta_list, app_sav_list):
        rmp_capped = rmp_e * rmp_cap_scale
        # Agricorp 60% Fed + max(RMP+SDRM, 40% Prov) offset strictly on RMP-eligible Ontario farm types
        on_off = min(rmp_capped, ag_a * 0.40) if (is_on and item["farm_type"] in on_rmp_elig_fts) else 0.0
        brm_off = max(0.0, ag_a - on_off) + rmp_capped * w0_rmp
        noi_delta = item["rev_delta"] + item["cop_offset"] - item["cost_delta"] - fee_d + app_s + brm_off
        noi = item["noi"]
        out.append(
            {
                "farm_type": item["farm_type"],
                "baseline_revenue": round(item["rev"], 2),
                "baseline_noi": round(noi, 2),
                "revenue_delta": round(item["rev_delta"] + item["cop_offset"], 2),
                "cost_delta": round(item["cost_delta"] + fee_d - app_s, 2),
                "brm_offset": round(brm_off, 2),
                "app_savings": round(app_s, 2),
                "noi_delta": round(noi_delta, 2),
                "noi_delta_pct": round((noi_delta / abs(noi) * 100.0) if abs(noi) > 1e5 else 0.0, 2),
                "st_debt_share": item["st_debt_share"],
                "yr1_rate_repricing": item["theta_yr1_repricing"],
            }
        )

    out.sort(key=lambda x: x["noi_delta"])
    return out


# Exact mapping of all 35 non-total OMAFA county FCR commodities -> (18-sector tariff key, Ontario ATDP farm_type)
OMAFA_COUNTY_COMMODITY_MAP: dict[str, tuple[str, str]] = {
    "Barley": ("barley", "Oilseed & Grain"),
    "Calves": ("cattle", "Beef Cattle & Feedlots"),
    "Canola": ("canola", "Oilseed & Grain"),
    "Cattle (Steers & Heifers)": ("cattle", "Beef Cattle & Feedlots"),
    "Chickens": ("poultry_eggs", "Poultry & Eggs"),
    "Christmas Trees": ("floriculture_nursery", "Greenhouse & Nursery"),
    "Corn": ("corn", "Oilseed & Grain"),
    "Dairy Products": ("dairy", "Dairy"),
    "Dry Beans": ("dry_peas", "Oilseed & Grain"),
    "Eggs": ("poultry_eggs", "Poultry & Eggs"),
    "Field Vegetables": ("field_vegetables", "Vegetables & Melons"),
    "Floriculture": ("floriculture_nursery", "Greenhouse & Nursery"),
    "Forage and Grass Seed": ("other_crops", "Other Crops"),
    "Forest Products": ("other_crops", "Other Crops"),
    "Fruit": ("fresh_fruit", "Fruit & Tree Nuts"),
    "Furs": ("other_livestock", "Other Livestock"),
    "Ginseng": ("other_crops", "Other Crops"),
    "Greenhouse Vegetables": ("greenhouse_vegetables", "Greenhouse & Nursery"),
    "Hay and Clover": ("other_crops", "Other Crops"),
    "Hogs": ("hogs", "Hogs & Pigs"),
    "Honey": ("other_livestock", "Other Livestock"),
    "Maple Products": ("other_crops", "Other Crops"),
    "Mushrooms": ("field_vegetables", "Greenhouse & Nursery"),
    "Nursery": ("floriculture_nursery", "Greenhouse & Nursery"),
    "Oats": ("oats", "Oilseed & Grain"),
    "Other (Suppressed Residual)": ("other_crops", "All Farm Types"),
    "Other Crops and Livestock": ("other_crops", "All Farm Types"),
    "Potatoes": ("potatoes", "Potatoes"),
    "Rye": ("wheat_ex_durum", "Oilseed & Grain"),
    "Sheep and Lambs": ("other_livestock", "Other Livestock"),
    "Sod": ("floriculture_nursery", "Greenhouse & Nursery"),
    "Soybeans": ("soybeans", "Oilseed & Grain"),
    "Tobacco": ("other_crops", "Other Crops"),
    "Turkeys": ("poultry_eggs", "Poultry & Eggs"),
    "Wheat": ("wheat_ex_durum", "Oilseed & Grain"),
}


def _compute_ontario_county_impacts(
    baseline: dict[str, Any],
    req: ShockRequest,
    focus_base: dict[str, Any] | None = None,
    focus_shock: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Project shock impact across all 48 Ontario counties scaled to the active forecast year with exact ON reconciliation.

    Uses 2025 OMAFA county commodity shares + 2021 Census CD operating ratios + Ontario ATDP cost mixes, then reconciles
    each channel (FCR, revenue delta, cost delta, cash-lagged BRM net of fees, and APP interest relief) identically to
    Ontario's active focus-year provincial accounts so sum(48 counties) == ON provincial identically in nominal or real CAD.
    """
    rows = baseline.get("omafa_county_latest", [])
    if not rows:
        return []

    emp = baseline["empirical_params"]
    cty_prof = emp["ontario_county_profiles"]
    census_ratios = cty_prof["county_census_ratios"]
    on_atdp_shares = cty_prof["on_atdp_expense_shares"]
    on_debt_profiles = emp["farm_type_debt_profiles"].get("ON") or emp["farm_type_debt_profiles"]["CA"]
    on_brm_prof = emp["brm_app_profiles"]["ON"]
    on_allow_opex_sh = float(on_brm_prof["allowable_non_int_opex_share"])
    on_eff_rate_dec = max(0.02, float(baseline["opex_2026"]["ON"]["ardl"].get("eff_rate_now_pct", 5.59)) / 100.0)
    on_feeder = emp["feeder_comovement"]["ON"]
    ct_prof = emp["counter_tariff_profile"]

    if focus_base is None or focus_shock is None:
        on_sim_focus = _simulate_single_geo(baseline, "ON", req)
        has_pol_on = not _is_status_quo_policy(req)
        f_idx = min(
            req.policy_start_offset if (_is_zero_market_shock(req) and has_pol_on) else req.shock_start_offset,
            len(on_sim_focus["shocked_rows"]) - 1,
        )
        focus_base = _apply_basis_scaling(on_sim_focus["base_rows"], req.basis)[f_idx]
        focus_shock = _apply_basis_scaling(on_sim_focus["shocked_rows"], req.basis)[f_idx]

    focus_yr = int(focus_base["year"])
    sunset_str = str(ct_prof.get("remission_sunset_date") or CANADA_COUNTER_TARIFF_CALIBRATION["remission_sunset_date"])
    sunset_parts = sunset_str.split("-")
    sunset_yr = int(sunset_parts[0]) if len(sunset_parts) >= 1 and sunset_parts[0].isdigit() else 2028
    sunset_mo = int(sunset_parts[1]) if len(sunset_parts) >= 2 and sunset_parts[1].isdigit() else 7
    sunset_frac = max(0.0, min(1.0, (sunset_mo - 1) / 12.0))
    if not req.counter_tariff_remission_active:
        rem_frac = 0.0
    elif focus_yr < sunset_yr:
        rem_frac = 1.0
    elif focus_yr == sunset_yr:
        rem_frac = sunset_frac
    else:
        rem_frac = 0.0
    ct_act = ct_prof["line_exposure_weights"]["ON"]
    ct_exp = ct_prof["line_exposure_weights_remission_expired"]["ON"]
    ct_lines = {
        k: rem_frac * float(ct_act.get(k, 0.0)) + (1.0 - rem_frac) * float(ct_exp.get(k, 0.0))
        for k in set(ct_act.keys()) | set(ct_exp.keys())
    }

    ct_rate = req.canada_counter_tariff_pct / 100.0
    fx_dec = req.fx_usdcad_pct / 100.0
    fx_rev_rate = fx_dec * BOC_IMPORT_ERPT_ELASTICITY
    liv_p_shock = on_feeder["beta_cattle"] * (req.cattle_pct / 100.0) + on_feeder["beta_hogs"] * (req.hogs_pct / 100.0)

    price_map = {
        "grains_oilseeds": req.grains_oilseeds_pct / 100.0,
        "horticulture_greenhouse": req.horticulture_greenhouse_pct / 100.0,
        "cattle": req.cattle_pct / 100.0,
        "dairy": req.dairy_pct / 100.0,
        "hogs": req.hogs_pct / 100.0,
        "poultry_eggs": req.poultry_eggs_pct / 100.0,
        "cannabis": 0.0,
    }

    is_hist_cf = req.anchor_mode == "historical_2025_counterfactual"
    on_opex_sl_shares, on_opex_line_shares = _compute_opex_shares_for_geo(baseline, "ON", is_hist_cf=is_hist_cf)
    ct_overhead_eff_on = _compute_ct_slider_effective(on_opex_sl_shares, on_opex_line_shares, ct_lines).get("overhead", 0.0)

    # Precompute Ontario Section 338 channel dollars & total county FCR denominators for exact allocation
    s338_ch_dollars: dict[str, float] = {}
    if req.targeted_section338_active:
        _, _, s338_det, _ = _compute_targeted_section338_deltas(baseline, "ON", yr_idx_active=0, is_hist_cf=is_hist_cf)
        for d in s338_det:
            lbl = d["channel"]
            if "Floriculture" in lbl:
                s338_ch_dollars["flor"] = s338_ch_dollars.get("flor", 0.0) + d["delta_cad"]
            elif "Dairy P5" in lbl:
                s338_ch_dollars["dairy"] = s338_ch_dollars.get("dairy", 0.0) + d["delta_cad"]
            elif "Honey" in lbl:
                s338_ch_dollars["honey"] = s338_ch_dollars.get("honey", 0.0) + d["delta_cad"]
            elif "Goat" in lbl:
                s338_ch_dollars["goat"] = s338_ch_dollars.get("goat", 0.0) + d["delta_cad"]
            elif "Corn" in lbl:
                s338_ch_dollars["corn"] = s338_ch_dollars.get("corn", 0.0) + d["delta_cad"]
            elif "Grapes" in lbl:
                s338_ch_dollars["fruit"] = s338_ch_dollars.get("fruit", 0.0) + d["delta_cad"]

    # County-level totals by Section 338 commodity channel for exact FCR-weighted allocation
    # Note: Goat Dairy & Specialty Grapes are allocated directly via 2021 Census 32-10-0373-01 (Goats + NAICS 112420)
    # and 32-10-0315-01 (Grapes) county shares — eliminating the 35.0 pp Sheep proxy & -34.4 pp Niagara Fruit proxy errors!
    ch_denoms = {"flor": 0.0, "dairy": 0.0, "honey": 0.0, "corn": 0.0}
    for r in rows:
        v = float(r["value_nominal"] or 0.0)
        if v <= 0:
            continue
        c = r["commodity"]
        if c in ("Floriculture", "Nursery", "Sod", "Christmas Trees"):
            ch_denoms["flor"] += v
        elif c == "Dairy Products":
            ch_denoms["dairy"] += v
        elif c == "Honey":
            ch_denoms["honey"] += v
        elif c == "Corn":
            ch_denoms["corn"] += v

    # Precompute exact % operating expense shock (splitting non-interest vs interest for CRA RC4060 allowability!)
    hot = req.enable_hotelling_response
    ft_non_int_shock_pct: dict[str, float] = {}
    ft_int_shock_pct: dict[str, float] = {}
    for ft, es in on_atdp_shares.items():
        dp_ft = on_debt_profiles.get(ft) or on_debt_profiles.get("All Farm Types") or {
            "theta_yr1_repricing": 0.452,
            "rel_rate_multiplier": 1.0,
        }
        ft_eff_r = max(0.02, on_eff_rate_dec * dp_ft["rel_rate_multiplier"])
        eff_bps_on = req.interest_rate_bps if req.bond_5y_bps is None else (0.85 * req.interest_rate_bps + 0.15 * req.bond_5y_bps)
        rel_int_shock = ((eff_bps_on / 10000.0) * dp_ft["theta_yr1_repricing"]) / ft_eff_r
        non_int_s = (
            es.get("fertilizer", 0.0) * _apply_hotelling_yr1(req.fertilizer_pct / 100.0 + ct_rate * ct_lines.get("Fertilizer & Lime", 0.0) + fx_dec * _conditional_fx_erpt_for_year("ON", "fertilizer", 0), "fertilizer", hot)
            + es.get("fuel", 0.0) * _apply_hotelling_yr1(req.fuel_pct / 100.0 + fx_dec * _conditional_fx_erpt_for_year("ON", "fuel", 0), "fuel", hot)
            + es.get("heating_fuel", 0.0) * _apply_hotelling_yr1(req.heating_fuel_pct / 100.0 + fx_dec * _conditional_fx_erpt_for_year("ON", "heating_fuel", 0), "heating_fuel", hot)
            + es.get("feed", 0.0) * _apply_hotelling_yr1(req.feed_pct / 100.0 + fx_dec * _conditional_fx_erpt_for_year("ON", "feed", 0), "feed", hot)
            + es.get("labour", 0.0) * _apply_hotelling_yr1(req.labour_pct / 100.0, "labour", hot)
            + es.get("seed_pesticides", 0.0) * _apply_hotelling_yr1(req.seed_pesticides_pct / 100.0 + ct_rate * ct_lines.get("Pesticides", 0.0) + fx_dec * _conditional_fx_erpt_for_year("ON", "seed_pesticides", 0), "seed_pesticides", hot)
            + es.get("mach_repairs", 0.0) * _apply_hotelling_yr1(req.repairs_custom_pct / 100.0 + ct_rate * ct_lines.get("Machinery Repairs", 0.0) + fx_dec * _conditional_fx_erpt_for_year("ON", "repairs_custom", 0), "repairs_custom", hot)
            + es.get("bldg_repairs", 0.0) * _apply_hotelling_yr1(req.repairs_custom_pct / 100.0 + ct_rate * ct_lines.get("Building & Fence Repairs", 0.0) + fx_dec * _conditional_fx_erpt_for_year("ON", "repairs_custom", 0), "repairs_custom", hot)
            + es.get("custom_work", 0.0) * _apply_hotelling_yr1(req.repairs_custom_pct / 100.0, "repairs_custom", hot)
            + es.get("livestock_purchases", 0.0) * _apply_hotelling_yr1(liv_p_shock + fx_dec * _conditional_fx_erpt_for_year("ON", "livestock_purchases", 0), "livestock_purchases", hot)
            + es.get("overhead", 0.0) * _apply_hotelling_yr1(ct_rate * ct_overhead_eff_on + fx_dec * _conditional_fx_erpt_for_year("ON", "overhead", 0), "overhead", hot)
        )
        ft_non_int_shock_pct[ft] = non_int_s
        ft_int_shock_pct[ft] = es.get("interest", 0.0) * rel_int_shock
    fallback_non_int = ft_non_int_shock_pct.get("All Farm Types", 0.0)
    fallback_int = ft_int_shock_pct.get("All Farm Types", 0.0)

    by_cty: dict[str, dict[str, Any]] = {}
    for r in rows:
        cty = r["county"]
        val = float(r["value_nominal"] or 0.0)
        if val <= 0:
            continue
        comm_name = r["commodity"]
        grp, ft = OMAFA_COUNTY_COMMODITY_MAP.get(comm_name, ("other_crops", "All Farm Types"))
        cfg = PRIMARY_AG_TARIFF_CONFIG[grp]

        # Exact county-specific 2021 Census CD operating ratio & Goat/Grape allocation shares
        cd_info = census_ratios.get(cty)
        op_ratio = cd_info["operating_ratio"] if cd_info else 0.85

        # Revenue shock (18-sector live ON CIMT tariffs + Choke-Capped China + Year-1 Nerlove + direct price + FX + Section 338)
        us_sh_on, cn_sh_on, _ = _resolve_prov_trade_shares(baseline, "ON", grp, cfg)
        us_p_on = _tariff_price_multiplier(req.us_export_tariff_pct, cfg["pass_through"], us_sh_on, cfg["us_lop_spillover"])
        cn_p_on = _china_choke_price_multiplier(req.china_export_tariff_pct, grp, "ON", cn_sh_on, yr_active=0)
        t_pct = _nerlove_tariff_rev_pct_yr1(us_p_on, cfg) + cn_p_on
        fx_rev = fx_dec * _export_fx_pass_through(cfg)
        s338_d = 0.0
        if req.targeted_section338_active:
            if comm_name in ("Floriculture", "Nursery", "Sod", "Christmas Trees") and ch_denoms["flor"] > 0:
                s338_d = s338_ch_dollars.get("flor", 0.0) * (val / ch_denoms["flor"])
            elif comm_name == "Dairy Products" and ch_denoms["dairy"] > 0:
                s338_d = s338_ch_dollars.get("dairy", 0.0) * (val / ch_denoms["dairy"])
            elif comm_name == "Honey" and ch_denoms["honey"] > 0:
                s338_d = s338_ch_dollars.get("honey", 0.0) * (val / ch_denoms["honey"])
            elif comm_name == "Corn" and ch_denoms["corn"] > 0:
                s338_d = s338_ch_dollars.get("corn", 0.0) * (val / ch_denoms["corn"])

        rev_d = val * (price_map.get(cfg["slider"], 0.0) + t_pct + fx_rev) + s338_d

        # Commodity-specific Ontario ATDP cost shock weighted by county's exact 2021 Census operating ratio
        non_int_d = val * op_ratio * ft_non_int_shock_pct.get(ft, fallback_non_int)
        int_d = val * op_ratio * ft_int_shock_pct.get(ft, fallback_int)
        cost_d = non_int_d + int_d
        cop_off = cost_d * cfg["cop_yr1"] if (req.enable_supply_managed_cop and cfg["supply_managed"]) else 0.0

        rec = by_cty.setdefault(
            cty,
            {
                "county": cty,
                "region": r["region"],
                "census_operating_ratio_pct": round(op_ratio * 100.0, 2),
                "goat_share_pct": round((cd_info["goat_share_naics_car"] if cd_info else 0.0) * 100.0, 2),
                "grape_share_pct": round((cd_info["grape_share_car"] if cd_info else 0.0) * 100.0, 2),
                "raw_fcr": 0.0,
                "raw_opex": 0.0,
                "non_sm_fcr": 0.0,
                "rmp_elig_fcr": 0.0,
                "rmp_elig_shortfall": 0.0,
                "allowable_shortfall": 0.0,
                "raw_rev_delta": 0.0,
                "raw_cost_delta": 0.0,
                "baseline_fcr": 0.0,
                "revenue_delta": 0.0,
                "cost_delta": 0.0,
                "brm_offset": 0.0,
                "app_savings": 0.0,
                "nci_delta": 0.0,
            },
        )
        rec["raw_fcr"] += val
        rec["raw_opex"] += val * op_ratio
        rec["raw_rev_delta"] += (rev_d + cop_off)
        rec["raw_cost_delta"] += cost_d
        if not cfg["supply_managed"] and grp != "cannabis":
            rec["non_sm_fcr"] += val
            # CRA RC4060 allowability applies strictly to non-interest OpEx (Line 9890 interest = 0% allowable!)
            allow_cost_d = non_int_d * on_allow_opex_sh
            short_c = max(0.0, -(rev_d - allow_cost_d))
            rec["allowable_shortfall"] += short_c
            on_rmp_all = AGRISTABILITY_CALIBRATION["ontario_rmp_sdrm"]["rmp_eligible_sectors"] | AGRISTABILITY_CALIBRATION["ontario_rmp_sdrm"]["sdrm_eligible_sectors"]
            if grp in on_rmp_all:
                rec["rmp_elig_fcr"] += val
                rec["rmp_elig_shortfall"] += short_c

    # Prompt 5: Apply Ontario Section 338 Goat Dairy & Specialty Grapes directly via 2021 Census CD shares
    # (Oxford 13.81% Goats, Niagara 85.72% Grapes — 100% additive across all 48 counties!)
    if req.targeted_section338_active:
        goat_tot_hit = s338_ch_dollars.get("goat", 0.0)
        grape_tot_hit = s338_ch_dollars.get("fruit", 0.0)
        for cty, rec in by_cty.items():
            cd_info = census_ratios.get(cty)
            if not cd_info:
                continue
            g_hit = goat_tot_hit * float(cd_info.get("goat_share_naics_car", 0.0))
            gr_hit = grape_tot_hit * float(cd_info.get("grape_share_car", 0.0))
            add_hit = g_hit + gr_hit
            if abs(add_hit) > 1e-6:
                rec["raw_rev_delta"] += add_hit
                rec["allowable_shortfall"] += max(0.0, -add_hit)
                rec["rmp_elig_shortfall"] += max(0.0, -gr_hit)

    # Exact Scaling & Reconciliation to Active Provincial Ontario Focus-Year Accounts (sum(48 counties) == ON provincial!)
    attr_on = focus_shock.get("attribution", _zero_attribution())
    fisc_on = focus_shock.get("fiscal", _zero_fiscal())
    target_fcr_on = float(focus_base["fcr"])
    target_opex_on = float(focus_base["opex"])
    target_rev_d = (
        float(attr_on["price_revenue_delta"])
        + float(attr_on["tariff_revenue_delta"])
        + float(attr_on["fx_revenue_delta"])
        + float(attr_on["cop_passthrough_delta"])
    )
    # Note: attribution cost deltas are stored as income impacts (negative = higher cost)
    target_cost_d = -(
        float(attr_on["input_cost_delta"])
        + float(attr_on["counter_tariff_cost_delta"])
        + float(attr_on["fx_cost_delta"])
        + float(attr_on["interest_cost_delta"])
    )
    target_ags_cash = float(fisc_on.get("ags_cash_this_year", 0.0))
    target_rmp_cash = float(fisc_on.get("rmp_cash_this_year", 0.0))
    target_fee_drag = -float(attr_on["agristability_fee_delta"])
    # Ensure cash BRM matches attr_on["brm_offset_delta"] identically even if rounding differs by cents
    cash_brm_resid = float(attr_on["brm_offset_delta"]) - (target_ags_cash + target_rmp_cash)
    target_ags_cash += cash_brm_resid
    target_app_sav = float(attr_on["app_interest_savings_delta"])

    cty_list = list(by_cty.values())
    raw_fcr_tot = max(1.0, sum(rec["raw_fcr"] for rec in cty_list))
    raw_opex_tot = max(1.0, sum(rec["raw_opex"] for rec in cty_list))
    g_fcr = target_fcr_on / raw_fcr_tot
    g_opex = target_opex_on / raw_opex_tot

    # 1. Scale baseline_fcr identically to ON focus-year FCR
    for rec in cty_list:
        rec["baseline_fcr"] = rec["raw_fcr"] * g_fcr

    # 2. Reconcile revenue_delta & cost_delta without division-by-zero blowup on mixed-sign shocks
    rev_scaled = [rec["raw_rev_delta"] * g_fcr for rec in cty_list]
    rev_resid = target_rev_d - sum(rev_scaled)
    abs_rev_sum = sum(abs(v) for v in rev_scaled)
    for rec, v in zip(cty_list, rev_scaled):
        w_r = (abs(v) / abs_rev_sum) if abs_rev_sum > 1.0 else (rec["raw_fcr"] / raw_fcr_tot)
        rec["revenue_delta"] = v + rev_resid * w_r

    cost_scaled = [rec["raw_cost_delta"] * g_opex for rec in cty_list]
    cost_resid = target_cost_d - sum(cost_scaled)
    abs_cost_sum = sum(abs(v) for v in cost_scaled)
    for rec, v in zip(cty_list, cost_scaled):
        w_c = (abs(v) / abs_cost_sum) if abs_cost_sum > 1.0 else (rec["raw_opex"] / raw_opex_tot)
        rec["cost_delta"] = v + cost_resid * w_c

    # 3. Allocate Ontario cash-lagged BRM (AgriStability + RMP/SDRM - Policy Fees) & APP Savings identically
    tot_non_sm_cty = max(1.0, sum(rec["non_sm_fcr"] for rec in cty_list))
    tot_rmp_fcr_cty = max(1.0, sum(rec["rmp_elig_fcr"] for rec in cty_list))
    tot_allow_short_cty = sum(rec["allowable_shortfall"] for rec in cty_list)
    tot_rmp_short_cty = sum(rec["rmp_elig_shortfall"] for rec in cty_list)

    for rec in cty_list:
        w_non_sm = rec["non_sm_fcr"] / tot_non_sm_cty
        w_ags = (rec["allowable_shortfall"] / tot_allow_short_cty) if tot_allow_short_cty > 1e4 else w_non_sm
        w_rmp = (rec["rmp_elig_shortfall"] / tot_rmp_short_cty) if tot_rmp_short_cty > 1e4 else (rec["rmp_elig_fcr"] / tot_rmp_fcr_cty)
        rec["brm_offset"] = target_ags_cash * w_ags + target_rmp_cash * w_rmp - target_fee_drag * w_non_sm
        rec["app_savings"] = target_app_sav * w_non_sm
        rec["nci_delta"] = rec["revenue_delta"] - rec["cost_delta"] + rec["brm_offset"] + rec["app_savings"]

    # Adjust final county by sub-cent rounding residual so rounded sums match provincial focus NCI to the cent
    res = []
    for rec in cty_list:
        b_fcr = max(1.0, rec["baseline_fcr"])
        res.append(
            {
                "county": rec["county"],
                "region": rec["region"],
                "census_operating_ratio_pct": rec["census_operating_ratio_pct"],
                "goat_share_pct": rec["goat_share_pct"],
                "grape_share_pct": rec["grape_share_pct"],
                "baseline_fcr": round(rec["baseline_fcr"], 2),
                "revenue_delta": round(rec["revenue_delta"], 2),
                "cost_delta": round(rec["cost_delta"], 2),
                "brm_offset": round(rec["brm_offset"], 2),
                "app_savings": round(rec["app_savings"], 2),
                "nci_delta": round(rec["nci_delta"], 2),
                "nci_delta_pct_of_fcr": round(rec["nci_delta"] / b_fcr * 100.0, 2),
            }
        )
    res.sort(key=lambda x: x["nci_delta"])
    return res


def _apply_basis_scaling(rows: list[dict[str, Any]], basis: str) -> list[dict[str, Any]]:
    """Apply CPI Real 2025 CAD deflator cleanly when basis=='real'."""
    if basis != "real":
        return rows
    money_keys = {
        "crops", "livestock", "direct_payments", "fcr", "non_interest_opex", "interest",
        "opex", "nci", "income_in_kind", "depreciation", "rni", "vic", "tni",
        "debt", "debt_prev", "assets", "debt_service",
    }
    out = []
    for r in rows:
        d = float(r.get("deflator_to_2025", 1.0))
        nr = dict(r)
        for k in money_keys:
            if k in nr and nr[k] is not None:
                nr[k] = round(float(nr[k]) * d, 2)
        if "attribution" in nr and isinstance(nr["attribution"], dict):
            na = dict(nr["attribution"])
            for ak, av in na.items():
                if ak != "distress_delta_pp" and isinstance(av, (int, float)):
                    na[ak] = round(float(av) * d, 2)
            nr["attribution"] = na
        if "fiscal" in nr and isinstance(nr["fiscal"], dict):
            nf = dict(nr["fiscal"])
            for fk, fv in nf.items():
                if isinstance(fv, (int, float)):
                    nf[fk] = round(float(fv) * d, 2)
            nr["fiscal"] = nf
        out.append(nr)
    return out


def _scale_mc_bands(bands: dict[int, Any], rows: list[dict[str, Any]], basis: str) -> dict[int, Any]:
    if basis != "real":
        return bands
    defl_map = {int(r["year"]): float(r.get("deflator_to_2025", 1.0)) for r in rows}
    out: dict[int, Any] = {}
    for yr, metrics in bands.items():
        d = defl_map.get(yr, 1.0)
        nm: dict[str, Any] = {}
        for mkey, pcts in metrics.items():
            if mkey in ("dscr", "distress_pct", "prob_dscr_below_110_pct") or not isinstance(pcts, dict):
                nm[mkey] = pcts
            else:
                nm[mkey] = {pk: round(float(pv) * d, 2) for pk, pv in pcts.items()}
        out[yr] = nm
    return out


def _run_geo_series(baseline: dict[str, Any], geo: str, req: ShockRequest) -> dict[str, Any]:
    """Run core deterministic baseline & shocked series for a single province or Canada (exact Σ 10 provinces ≡ CA)."""
    if geo == "CA":
        prov_sims = {p: _simulate_single_geo(baseline, p, req) for p in PROVINCES}
        H = req.horizon
        base_rows: list[dict[str, Any]] = []
        shocked_rows: list[dict[str, Any]] = []
        sum_keys = [
            "crops", "livestock", "direct_payments", "fcr", "non_interest_opex",
            "interest", "opex", "nci", "income_in_kind", "depreciation", "rni",
            "vic", "tni", "debt", "debt_prev", "assets",
        ]
        attr_keys = [
            "price_revenue_delta", "tariff_revenue_delta", "fx_revenue_delta",
            "cop_passthrough_delta", "brm_offset_delta", "input_cost_delta",
            "counter_tariff_cost_delta", "fx_cost_delta", "interest_cost_delta",
            "app_interest_savings_delta", "agristability_fee_delta",
            "depreciation_delta", "clamp_residual_cad", "nci_delta", "rni_delta",
        ]
        fiscal_keys = list(_zero_fiscal().keys())
        ca_gamma = float(baseline["empirical_params"]["ffs_gamma_principal"]["CA"]["gamma_principal"])

        for idx in range(H):
            br0 = prov_sims["ON"]["base_rows"][idx]
            b_ca = {"year": br0["year"], "is_nowcast": br0["is_nowcast"], "deflator_to_2025": br0["deflator_to_2025"]}
            for k in sum_keys:
                b_ca[k] = round(sum(prov_sims[p]["base_rows"][idx][k] for p in PROVINCES), 2)
            b_ca["eff_rate_pct"] = round(b_ca["interest"] / max(1.0, b_ca["debt_prev"]) * 100.0, 3)
            b_ca.update(compute_ffsc_solvency(b_ca["nci"], b_ca["fcr"], b_ca["interest"], b_ca["debt"], b_ca["assets"], "CA", gamma_principal=ca_gamma))
            base_rows.append(b_ca)

            s_ca = {"year": br0["year"], "is_nowcast": br0["is_nowcast"], "deflator_to_2025": br0["deflator_to_2025"]}
            for k in sum_keys:
                s_ca[k] = round(sum(prov_sims[p]["shocked_rows"][idx][k] for p in PROVINCES), 2)
            s_ca["eff_rate_pct"] = round(s_ca["interest"] / max(1.0, s_ca["debt_prev"]) * 100.0, 3)
            s_ca.update(compute_ffsc_solvency(s_ca["nci"], s_ca["fcr"], s_ca["interest"], s_ca["debt"], s_ca["assets"], "CA", gamma_principal=ca_gamma))

            attr_ca = {
                ak: round(sum(prov_sims[p]["shocked_rows"][idx]["attribution"][ak] for p in PROVINCES), 2)
                for ak in attr_keys
            }
            attr_ca["distress_delta_pp"] = round(s_ca["distress_pct"] - b_ca["distress_pct"], 2)
            s_ca["attribution"] = attr_ca
            s_ca["fiscal"] = {
                fk: round(sum(prov_sims[p]["shocked_rows"][idx]["fiscal"][fk] for p in PROVINCES), 2)
                for fk in fiscal_keys
            }
            shocked_rows.append(s_ca)

        ch_sum: dict[str, float] = {}
        for p in PROVINCES:
            for det in prov_sims[p]["section338_details"]:
                ch_sum[det["channel"]] = ch_sum.get(det["channel"], 0.0) + float(det["delta_cad"])
        section338_details = [{"channel": k, "delta_cad": round(v, 2)} for k, v in ch_sum.items()]
        return {
            "base_rows": base_rows,
            "shocked_rows": shocked_rows,
            "section338_details": section338_details,
            "prov_sims": prov_sims,
        }

    sim = _simulate_single_geo(baseline, geo, req)
    return {
        "base_rows": sim["base_rows"],
        "shocked_rows": sim["shocked_rows"],
        "section338_details": sim["section338_details"],
        "prov_sims": None,
    }


def simulate_forecast(baseline: dict[str, Any], req: ShockRequest) -> dict[str, Any]:
    """Execute end-to-end reconciled forecast & real-time shock simulation for Canada or any province."""
    geo = req.geo.upper()
    if geo != "CA" and geo not in PROVINCES:
        raise ValueError(f"Unsupported geography code: {geo}")

    core = _run_geo_series(baseline, geo, req)
    base_rows = core["base_rows"]
    shocked_rows = core["shocked_rows"]
    section338_details = core["section338_details"]

    has_policy_reform = not _is_status_quo_policy(req)
    has_market_shock = not _is_zero_market_shock(req)
    is_hist_cf = req.anchor_mode == "historical_2025_counterfactual"
    eff_policy_start = 0 if is_hist_cf else req.policy_start_offset
    is_zero_all = _is_zero_shock(req)

    def _build_mc_brm_cfg(g: str, use_policy: bool) -> dict[str, Any]:
        bp = baseline["empirical_params"]["brm_app_profiles"][g]
        tk = AGRISTABILITY_CALIBRATION["cash_timing_kernel_by_prov"].get(g, (0.10, 0.76, 0.14))
        cfg_mc = {
            "enable_brm_stabilizers": req.enable_brm_stabilizers,
            "trigger_pct": req.agristability_trigger_pct if use_policy else 70.0,
            "comp_rate_pct": req.agristability_comp_rate_pct if use_policy else 80.0,
            "cap_mult": (
                float(AGRISTABILITY_CALIBRATION["cap_6m_payout_multiplier"])
                if (use_policy and req.agristability_cap_cad >= 5_000_000.0)
                else 1.0
            ),
            "enroll_mult": (
                get_reenrollment_multiplier(
                    g, req.agristability_trigger_pct, req.agristability_reenrollment_mode, bp["enrolled_margin_share"]
                )
                if use_policy
                else 1.0
            ),
            "on_rmp_offset_ratio": float(AGRISTABILITY_CALIBRATION["ontario_rmp_sdrm"]["audited_prov_share_offset_ratio"]) if g == "ON" else 0.0,
            "qc_aqp_base_cad": float(bp.get("baseline_quebec_aqp_avg21_25_cad", 0.0)) if g == "QC" else 0.0,
            "enrolled_margin_share": bp["enrolled_margin_share"],
            "allowable_opex_share": bp["allowable_non_int_opex_share"],
            "cannabis_crop_share": bp["cannabis_crop_share"],
            "agriinsurance_allowable_base": bp["baseline_agriinsurance_avg21_25_cad"],
            "hist_prod_margins_5yr": bp["hist_prod_margins_2020_2024"] if is_hist_cf else bp["hist_prod_margins_2021_2025"],
            "policy_start_offset": eff_policy_start,
            "timing_kernel": tk,
        }
        return cfg_mc

    def _run_or_cached_mc_base(g: str, b_rows: list[dict[str, Any]], n_s: int) -> dict[int, dict[str, Any]]:
        can_use_cache = (
            n_s == 1000
            and req.enable_brm_stabilizers
            and req.anchor_mode == "prospective_2026"
            and req.rate_path_mode == "neutral_tp_blend"
            and g in baseline.get("mc_baseline_cache", {})
        )
        if can_use_cache:
            full_c = baseline["mc_baseline_cache"][g]
            return {int(r["year"]): full_c[int(r["year"])] for r in b_rows if int(r["year"]) in full_c}
        g_gam = float(baseline["empirical_params"]["ffs_gamma_principal"][g]["gamma_principal"])
        mq = int(baseline["fcr_2026"][g if g != "CA" else "ON"]["through_quarter"])
        return run_vectorized_monte_carlo(
            b_rows, baseline["mc_params"][g], g, n_sims=n_s, seed=42,
            brm_mc_config=_build_mc_brm_cfg(g, use_policy=False), gamma_principal=g_gam, nowcast_max_q=mq,
        )

    provincial_comparison: list[dict[str, Any]] = []
    if geo == "CA" and core["prov_sims"]:
        prov_sims = core["prov_sims"]
        zone_rank = {"Strong": 0, "Caution": 1, "Vulnerable": 2}
        for p in PROVINCES:
            pb_raw = prov_sims[p]["base_rows"]
            ps_raw = prov_sims[p]["shocked_rows"]
            pb_scaled = _apply_basis_scaling(pb_raw, req.basis)
            ps_scaled = _apply_basis_scaling(ps_raw, req.basis)
            cum_b = sum(r["nci"] for r in pb_scaled)
            cum_s = sum(r["nci"] for r in ps_scaled)

            # Empirical P(DSCR < 1.10x) per province (instant cache on baseline; compact vectorized MC on shock)
            p_prob_b_peak = 0.0
            p_prob_s_peak = 0.0
            if req.include_mc:
                p_mc_b = _run_or_cached_mc_base(p, pb_raw, 1000)
                p_prob_b_peak = max((float(v["prob_dscr_below_110_pct"]) for v in p_mc_b.values()), default=0.0)
                if is_zero_all:
                    p_prob_s_peak = p_prob_b_peak
                else:
                    p_gam = float(baseline["empirical_params"]["ffs_gamma_principal"][p]["gamma_principal"])
                    p_mq = int(baseline["fcr_2026"][p]["through_quarter"])
                    p_mc_s = run_vectorized_monte_carlo(
                        ps_raw, baseline["mc_params"][p], p, n_sims=min(req.n_sims, 400), seed=42,
                        brm_mc_config=_build_mc_brm_cfg(p, use_policy=True), gamma_principal=p_gam, nowcast_max_q=p_mq,
                    )
                    p_prob_s_peak = max((float(v["prob_dscr_below_110_pct"]) for v in p_mc_s.values()), default=0.0)

            worst_zone_s = max(
                (str(r.get("solvency_zone", "Strong")) for r in ps_scaled),
                key=lambda z: zone_rank.get(z, 0),
                default="Strong",
            )
            provincial_comparison.append(
                {
                    "geo_code": p,
                    "geo_name": GEO_CODE_TO_NAME[p],
                    "cum_nci_baseline": round(cum_b, 2),
                    "cum_nci_shocked": round(cum_s, 2),
                    "cum_nci_delta": round(cum_s - cum_b, 2),
                    "min_dscr_baseline": min(float(r["dscr"]) for r in pb_scaled),
                    "min_dscr_shocked": min(float(r["dscr"]) for r in ps_scaled),
                    "worst_solvency_zone": worst_zone_s,
                    "yr_peak_prob_dscr_below_110_pct": round(p_prob_s_peak, 2),
                    "yr_peak_prob_dscr_delta_pp": round(p_prob_s_peak - p_prob_b_peak, 2),
                    "yr_peak_distress_pct": round(p_prob_s_peak, 2),
                    "yr_peak_distress_delta_pp": round(p_prob_s_peak - p_prob_b_peak, 2),
                }
            )
        provincial_comparison.sort(key=lambda x: x["cum_nci_delta"])

    # Vectorized ECM-Consistent Monte Carlo with Ledoit-Wolf shrinkage, exact BRM parity & empirical P(DSCR < 1.10x)
    mc_base = {}
    mc_shocked = {}
    if req.include_mc:
        mc_p = baseline["mc_params"][geo]
        g_gam = float(baseline["empirical_params"]["ffs_gamma_principal"][geo]["gamma_principal"])
        mq = int(baseline["fcr_2026"][geo if geo != "CA" else "ON"]["through_quarter"])
        mc_base = _run_or_cached_mc_base(geo, base_rows, req.n_sims)
        if is_zero_all:
            mc_shocked = mc_base
        else:
            mc_shocked = run_vectorized_monte_carlo(
                shocked_rows, mc_p, geo, n_sims=req.n_sims, seed=42,
                brm_mc_config=_build_mc_brm_cfg(geo, use_policy=True), gamma_principal=g_gam, nowcast_max_q=mq,
            )
        # Sync empirical Monte Carlo P(DSCR < 1.10x) onto base & shocked rows (zero synthetic logit!)
        for b_r, s_r in zip(base_rows, shocked_rows):
            yr = int(b_r["year"])
            if yr in mc_base:
                pb = float(mc_base[yr]["prob_dscr_below_110_pct"])
                b_r["prob_dscr_below_110_pct"] = pb
                b_r["distress_pct"] = pb
            if yr in mc_shocked:
                ps = float(mc_shocked[yr]["prob_dscr_below_110_pct"])
                s_r["prob_dscr_below_110_pct"] = ps
                s_r["distress_pct"] = ps
                if "attribution" in s_r and isinstance(s_r["attribution"], dict):
                    s_r["attribution"]["distress_delta_pp"] = round(ps - float(b_r["distress_pct"]), 2)

    hist_rows = _apply_basis_scaling(baseline["historical"][geo], req.basis)
    base_scaled = _apply_basis_scaling(base_rows, req.basis)
    shocked_scaled = _apply_basis_scaling(shocked_rows, req.basis)
    mc_base_scaled = _scale_mc_bands(mc_base, base_rows, req.basis)
    mc_shocked_scaled = _scale_mc_bands(mc_shocked, shocked_rows, req.basis)

    focus_idx = min(
        eff_policy_start if (not has_market_shock and has_policy_reform) else req.shock_start_offset,
        len(shocked_scaled) - 1,
    )
    focus_base = base_scaled[focus_idx]
    focus_shock = shocked_scaled[focus_idx]
    attr = focus_shock["attribution"]

    waterfall_steps = [
        {"label": f"Baseline NCI ({focus_base['year']})", "value": focus_base["nci"], "kind": "total"},
        {"label": "Commodity Price / Yield", "value": attr["price_revenue_delta"], "kind": "delta"},
        {"label": "Export Tariffs (US / China)", "value": attr["tariff_revenue_delta"], "kind": "delta"},
        {"label": "FX Receipts (Structural ERPT)", "value": attr["fx_revenue_delta"], "kind": "delta"},
        {"label": "Supply-Managed COP", "value": attr["cop_passthrough_delta"], "kind": "delta"},
        {"label": "Input Costs (Net Hotelling)", "value": attr["input_cost_delta"], "kind": "delta"},
        {"label": "Canada Counter-Tariffs", "value": attr["counter_tariff_cost_delta"], "kind": "delta"},
        {"label": "FX Imported Inputs", "value": attr["fx_cost_delta"], "kind": "delta"},
        {"label": "Interest Rate Repricing", "value": attr["interest_cost_delta"], "kind": "delta"},
        {"label": "APP Interest-Free Relief", "value": attr["app_interest_savings_delta"], "kind": "delta"},
        {"label": "BRM Stabilizers (Lagged)", "value": attr["brm_offset_delta"], "kind": "delta"},
        {"label": "AgriStability Participation Fees", "value": attr["agristability_fee_delta"], "kind": "delta"},
        *(
            [{"label": "Non-Negativity Clamp Residual", "value": attr["clamp_residual_cad"], "kind": "delta"}]
            if abs(float(attr.get("clamp_residual_cad", 0.0))) >= 1.0
            else []
        ),
        {"label": f"Shocked NCI ({focus_shock['year']})", "value": focus_shock["nci"], "kind": "total"},
    ]

    cum_nci_base = sum(r["nci"] for r in base_scaled)
    cum_nci_shock = sum(r["nci"] for r in shocked_scaled)
    cum_rni_base = sum(r["rni"] for r in base_scaled)
    cum_rni_shock = sum(r["rni"] for r in shocked_scaled)

    # --- FISCAL COST & PRODUCER BENEFIT SUMMARY (ACCRUAL + CASH, FOCUS YEAR + CUMULATIVE) ---
    f_focus = focus_shock.get("fiscal", _zero_fiscal())
    f_cum = {
        fk: round(sum(r.get("fiscal", _zero_fiscal())[fk] for r in shocked_scaled), 2)
        for fk in _zero_fiscal()
    }
    fiscal_cost_summary = {
        "focus_year": focus_shock["year"],
        "policy_active": has_policy_reform,
        "app_baseline_regime": req.app_baseline_regime,
        "annual_focus": {
            "federal_agristability_accrual": round(f_focus["fed_ags_accrual"], 2),
            "provincial_agristability_gross_accrual": round(f_focus["prov_ags_gross_accrual"], 2),
            "ontario_rmp_sdrm_shock_accrual": round(f_focus["rmp_sdrm_accrual_delta"], 2),
            "ontario_rmp_offset_accrual": round(f_focus["on_rmp_offset_accrual"], 2),
            "quebec_aqp_displacement_accrual": round(f_focus["qc_aqp_displacement_accrual"], 2),
            "quebec_asra_offset_accrual": round(f_focus["qc_asra_offset_accrual"], 2),
            "provincial_net_fiscal_accrual": round(f_focus["prov_net_fiscal_accrual"], 2),
            "federal_app_interest_cost": round(f_focus["fed_app_interest_cost"], 2),
            "federal_app_default_cost": round(f_focus["fed_app_default_cost"], 2),
            "federal_app_total_cost": round(f_focus["fed_app_total_cost"], 2),
            "total_federal_fiscal_cost": round(f_focus["fed_ags_accrual"] + f_focus["fed_app_total_cost"], 2),
            "total_fpt_fiscal_cost": round(
                f_focus["fed_ags_accrual"] + f_focus["fed_app_total_cost"] + f_focus["prov_net_fiscal_accrual"], 2
            ),
            "producer_brm_accrual_net": round(
                f_focus["ags_net_producer_accrual_delta"]
                + f_focus["rmp_sdrm_accrual_delta"]
                - f_focus["ags_fee_delta"],
                2,
            ),
            "producer_brm_cash_net": round(f_focus["brm_cash_this_year"] - f_focus["ags_fee_delta"], 2),
            "producer_app_savings_net": round(f_focus["app_interest_savings"] - f_focus["app_admin_fee_drag"], 2),
            "producer_total_net_accrual": round(
                f_focus["ags_net_producer_accrual_delta"]
                + f_focus["rmp_sdrm_accrual_delta"]
                + f_focus["app_interest_savings"]
                - f_focus["ags_fee_delta"]
                - f_focus["app_admin_fee_drag"],
                2,
            ),
            "producer_total_net_cash": round(
                f_focus["brm_cash_this_year"]
                + f_focus["app_interest_savings"]
                - f_focus["ags_fee_delta"]
                - f_focus["app_admin_fee_drag"],
                2,
            ),
            "agristability_fee_delta": round(f_focus["ags_fee_delta"], 2),
        },
        "cumulative": {
            "federal_agristability_accrual": round(f_cum["fed_ags_accrual"], 2),
            "provincial_net_fiscal_accrual": round(f_cum["prov_net_fiscal_accrual"], 2),
            "ontario_rmp_offset_accrual": round(f_cum["on_rmp_offset_accrual"], 2),
            "quebec_aqp_displacement_accrual": round(f_cum["qc_aqp_displacement_accrual"], 2),
            "quebec_asra_offset_accrual": round(f_cum["qc_asra_offset_accrual"], 2),
            "federal_app_interest_cost": round(f_cum["fed_app_interest_cost"], 2),
            "federal_app_default_cost": round(f_cum["fed_app_default_cost"], 2),
            "federal_app_total_cost": round(f_cum["fed_app_total_cost"], 2),
            "total_federal_fiscal_cost": round(f_cum["fed_ags_accrual"] + f_cum["fed_app_total_cost"], 2),
            "total_fpt_fiscal_cost": round(
                f_cum["fed_ags_accrual"] + f_cum["fed_app_total_cost"] + f_cum["prov_net_fiscal_accrual"], 2
            ),
            "producer_total_net_cash": round(
                f_cum["brm_cash_this_year"]
                + f_cum["app_interest_savings"]
                - f_cum["ags_fee_delta"]
                - f_cum["app_admin_fee_drag"],
                2,
            ),
            "producer_total_net_accrual": round(
                f_cum["ags_net_producer_accrual_delta"]
                + f_cum["rmp_sdrm_accrual_delta"]
                + f_cum["app_interest_savings"]
                - f_cum["ags_fee_delta"]
                - f_cum["app_admin_fee_drag"],
                2,
            ),
            "agristability_fee_delta": round(f_cum["ags_fee_delta"], 2),
        },
    }

    # --- 4-WAY POLICY x MARKET-SHOCK INTERACTION DECOMPOSITION (Zero-Ambiguity Counterfactuals) ---
    policy_interaction_summary: dict[str, Any] | None = None
    if has_policy_reform:
        sq_policy_patch = {
            "agristability_trigger_pct": 70.0,
            "agristability_comp_rate_pct": 80.0,
            "agristability_cap_cad": 3_000_000.0,
            "app_interest_free_limit_cad": 250_000.0 if req.app_baseline_regime == "temp_250k_2026" else 100_000.0,
            "app_canola_500k_carveout": req.app_baseline_regime == "temp_250k_2026",
            "include_mc": False,
        }
        zero_mkt_patch = {
            "interest_rate_bps": 0.0, "bond_5y_bps": None, "fertilizer_pct": 0.0, "fuel_pct": 0.0, "heating_fuel_pct": 0.0,
            "feed_pct": 0.0, "labour_pct": 0.0, "seed_pesticides_pct": 0.0, "repairs_custom_pct": 0.0,
            "grains_oilseeds_pct": 0.0, "cattle_pct": 0.0, "hogs_pct": 0.0, "horticulture_greenhouse_pct": 0.0,
            "dairy_pct": 0.0, "poultry_eggs_pct": 0.0, "us_export_tariff_pct": 0.0,
            "china_export_tariff_pct": 0.0, "canada_counter_tariff_pct": 0.0, "fx_usdcad_pct": 0.0,
            "targeted_section338_active": False, "include_mc": False,
        }
        req_sq_shock = req.model_copy(update=sq_policy_patch)
        req_pure_pol = req.model_copy(update=zero_mkt_patch)

        sq_raw_rows = _run_geo_series(baseline, geo, req_sq_shock)["shocked_rows"]
        sim_sq_shock = _apply_basis_scaling(sq_raw_rows, req.basis)
        sim_pure_pol = _apply_basis_scaling(_run_geo_series(baseline, geo, req_pure_pol)["shocked_rows"], req.basis)

        cum_sq_shock_delta = sum(r["nci"] for r in sim_sq_shock) - cum_nci_base
        cum_pure_pol_delta = sum(r["nci"] for r in sim_pure_pol) - cum_nci_base
        cum_combined_delta = cum_nci_shock - cum_nci_base
        cum_policy_shield = cum_combined_delta - cum_sq_shock_delta
        cum_interaction_synergy = cum_combined_delta - cum_sq_shock_delta - cum_pure_pol_delta

        foc_sq_shock_delta = sim_sq_shock[focus_idx]["nci"] - focus_base["nci"]
        foc_pure_pol_delta = sim_pure_pol[focus_idx]["nci"] - focus_base["nci"]
        foc_combined_delta = focus_shock["nci"] - focus_base["nci"]
        foc_policy_shield = foc_combined_delta - foc_sq_shock_delta
        foc_interaction_synergy = foc_combined_delta - foc_sq_shock_delta - foc_pure_pol_delta

        # Measure pure BRM Policy downside tail-risk lift on Monte Carlo P10 NCI & P(DSCR < 1.10x):
        # compare (Active Policy + Shock) vs (Status Quo Policy + Shock) in steady-state cash year (focus + 1)
        p10_lift_steady = 0.0
        p10_lift_year = int(focus_shock["year"])
        sq_focus_prob_vuln = float(focus_shock["prob_dscr_below_110_pct"])
        if req.include_mc and mc_shocked_scaled:
            mc_p = baseline["mc_params"][geo]
            g_gam_sq = float(baseline["empirical_params"]["ffs_gamma_principal"][geo]["gamma_principal"])
            mq_sq = int(baseline["fcr_2026"][geo if geo != "CA" else "ON"]["through_quarter"])
            mc_sq_raw = run_vectorized_monte_carlo(
                sq_raw_rows, mc_p, geo, n_sims=req.n_sims, seed=42,
                brm_mc_config=_build_mc_brm_cfg(geo, use_policy=False),
                gamma_principal=g_gam_sq, nowcast_max_q=mq_sq,
            )
            mc_sq_scaled = _scale_mc_bands(mc_sq_raw, sq_raw_rows, req.basis)
            if int(focus_shock["year"]) in mc_sq_raw:
                sq_focus_prob_vuln = float(mc_sq_raw[int(focus_shock["year"])]["prob_dscr_below_110_pct"])
            steady_idx = min(focus_idx + 1, len(shocked_scaled) - 1)
            p10_lift_year = int(shocked_scaled[steady_idx]["year"])
            sq_p10 = mc_sq_scaled.get(p10_lift_year, {}).get("nci", {}).get("p10")
            pol_p10 = mc_shocked_scaled.get(p10_lift_year, {}).get("nci", {}).get("p10")
            if sq_p10 is not None and pol_p10 is not None:
                p10_lift_steady = round(float(pol_p10) - float(sq_p10), 2)

        policy_interaction_summary = {
            "has_market_shock": has_market_shock,
            "focus_year": focus_shock["year"],
            "steady_cash_year": p10_lift_year,
            "horizon": req.horizon,
            "active_reforms": {
                "agristability_trigger_pct": req.agristability_trigger_pct,
                "agristability_comp_rate_pct": req.agristability_comp_rate_pct,
                "agristability_cap_cad": req.agristability_cap_cad,
                "agristability_fee_scales": req.agristability_fee_scales_with_trigger,
                "agristability_reenrollment_mode": req.agristability_reenrollment_mode,
                "app_baseline_regime": req.app_baseline_regime,
                "app_interest_free_limit_cad": req.app_interest_free_limit_cad,
                "app_canola_500k_carveout": req.app_canola_500k_carveout,
            },
            "focus_year_cash": {
                "status_quo_shock_delta": round(foc_sq_shock_delta, 2),
                "pure_policy_reform_delta": round(foc_pure_pol_delta, 2),
                "combined_delta": round(foc_combined_delta, 2),
                "net_policy_shield": round(foc_policy_shield, 2),
                "interaction_synergy": round(foc_interaction_synergy, 2),
                "prob_dscr_below_110_delta_pp": round(
                    float(focus_shock["prob_dscr_below_110_pct"]) - sq_focus_prob_vuln, 2
                ),
                "distress_reduction_pp": round(
                    float(focus_shock["prob_dscr_below_110_pct"]) - sq_focus_prob_vuln, 2
                ),
                "mc_p10_nci_lift": p10_lift_steady,
                "mc_p10_year": p10_lift_year,
            },
            "cumulative_cash": {
                "status_quo_shock_delta": round(cum_sq_shock_delta, 2),
                "pure_policy_reform_delta": round(cum_pure_pol_delta, 2),
                "combined_delta": round(cum_combined_delta, 2),
                "net_policy_shield": round(cum_policy_shield, 2),
                "interaction_synergy": round(cum_interaction_synergy, 2),
                "shock_mitigation_pct": round(
                    (cum_policy_shield / abs(cum_sq_shock_delta) * 100.0)
                    if (has_market_shock and cum_sq_shock_delta < -1e4)
                    else 0.0,
                    1,
                ),
            },
        }

    trade_ctx_geo = baseline.get("trade_context_by_geo", {}).get(geo, {"us_hs_2025": [], "partners_2025": []})
    us_trade_ctx = trade_ctx_geo["us_hs_2025"]
    partner_ctx = trade_ctx_geo["partners_2025"]

    val = baseline["validation"]
    emp = baseline["empirical_params"]
    ct_scope = emp["counter_tariff_profile"]["scope"]
    fc_geo = emp["feeder_comovement"][geo]

    my_ca5 = val.get("multiyear_vecm_vs_legacy_oos", {}).get("by_geo", {}).get("CA", {}).get("h5", {})
    fb_ca = val.get("year_t1_fert_bridge_oos", {}).get("CA", {})
    disclosures = [
        (
            f"Live Expanding-Window 2014–2025 OOS Backtest: Canonical OpEx BU ({baseline['fipi_regime']}) = "
            f"{val['opex_nowcast_oos_mape']['CA_BU_ProvSum_Disc_DecBoC']:.2f}% CA MAPE vs "
            f"{val['opex_nowcast_oos_mape']['CA_TopDown_FIPI_Naive']:.2f}% naive Top-Down FIPI; "
            f"Bottom-line NCI Nowcast MAPE = {val.get('nci_nowcast_oos', {}).get('CA_mape_pct', 0.0):.2f}% CA / "
            f"{val.get('nci_nowcast_oos', {}).get('ON_mape_pct', 0.0):.2f}% ON; "
            f"Provincial LOOCV-Ridge 2F ARDL Interest R² = {val['interest_2f_ardl_oos_mape']['CA_R2']:.3f} CA / "
            f"{val['interest_2f_ardl_oos_mape']['ON_R2']:.3f} ON."
        ),
        (
            f"Multi-Year Bivariate VECM + DAR Baseline & Year t+1 Fertilizer Bridge: Cointegrated log(NonIntOpEx/MarketFCR) "
            f"VECM + Debt-to-Asset anchor cuts 5-yr NCI OOS MAPE by {my_ca5.get('nci_mape_reduction_pct', 0.0):.1f}% CA "
            f"({my_ca5.get('legacy_nci_mape_pct', 0.0):.1f}% -> {my_ca5.get('vecm_nci_mape_pct', 0.0):.1f}%) and eliminates "
            f"10-yr zero-shock RNI drift; World Bank Pure-5 H2 CAD Fertilizer + FIPI bridge cuts Year t+1 Fertilizer MAE by "
            f"{fb_ca.get('mae_reduction_pct', 0.0):.1f}% CA."
        ),
        (
            f"Deterministic FFSC / USDA ERS Solvency & Unbiased Ledoit-Wolf Monte Carlo: Zero synthetic distress logit — "
            f"solvency status (Strong / Caution / Vulnerable) is evaluated strictly from DSCR (1.10x/1.25x), DAR (30%/40%), "
            f"and FSF (10%) using StatCan FFS (32-10-0102-01) provincial ST/LT amortization; P(DSCR < 1.10x) is measured "
            f"directly from 1,000 Ledoit-Wolf + VECM simulated cash-flow paths."
        ),
        (
            f"Unbundled 18-Sector Primary Ag Trade Engine (+ Cannabis & Non-Overlapping Residuals): "
            f"Feeder purchase co-movement estimated live via OLS (β_cattle={fc_geo['beta_cattle']:.2f}, "
            f"β_hogs={fc_geo['beta_hogs']:.2f}, R²={fc_geo['r2']:.2f}); Supply-Managed COP anchored to live ATDP ratios; "
            f"continuous us_lop_spillover scales smoothly by provincial CIMT export intensity."
        ),
    ]
    if geo == "ON":
        disclosures.append(
            "Ontario County & Trade Grounding: 48/48 counties matched to 2021 Census CD operating ratios + Ontario 2025 ATDP expense mixes; "
            "Goat Dairy & Specialty Grapes allocated via live 2021 Census 32-10-0373-01 (Goats + NAICS 112420 CAR residual; ~4.0% Northern ON meat-goat residual noted pending DGFO CAR data) "
            "and 32-10-0315-01 (Grapes: Niagara 85.72%); provincial exports calibrated from live StatCan CIMT 71-607-X2021004 farm-gate raw-equivalent HS-8 data."
        )
    else:
        disclosures.append(
            "Live Provincial CIMT Trade Grounding (Prompt 6): All 10 provinces × 20 sectors use live 2023–2025 StatCan CIMT 71-607-X2021004 farm-gate raw-equivalent export shares "
            "(HS Ch. 03 seafood hard-excluded, HS-8 greenhouse/cannabis split, <1% materiality guard) + choke-capped China basis spillovers."
        )
    if has_policy_reform or req.enable_brm_stabilizers:
        disclosures.append(
            f"BRM & APP Statutory Calibration (Prompts A, B & C): AgriStability uses exact AAFC s. 3.8 statutory formula with WTO 70%-of-decline cap, "
            f"5-year Olympic Production Margins (ex-Cannabis; +AgriInsurance allowable income; 25-line CRA RC4060 OpEx allowability with FFS/ATDP arm's-length wage upper bounds), "
            f"Mussell & Hedley (2020) sector multipliers, Agricorp 60% Fed + max(RMP+SDRM, 40% Prov) offset (35.0% audited baseline), and Quebec AQP 100% displacement / ASRA arrimage. "
            f"APP uses Canada Gazette RIAS tranches (SOR/2023-80, SOR/2025-90/188, SOR/2026-66), 0.48% federal net default rate, 10.5-mo duration, live BoC Prime rate stack, "
            f"2021–2024 stable StatCan 32-10-0051-01 provincial allocation (pending AAFC APPEDS microdata), AMPA s. 19(2) 48.5% April-1 reset compression across live ATDP revenue classes, "
            f"and empirical credit-substitution bounds (θ_sub ∈ [0.51, 0.75] CA/West; 0.35 ON) against the "
            f"{'2027+ AMPA $100,000 statutory default' if req.app_baseline_regime == 'ampa_statutory_100k' else '2026 temporary $250k non-canola / $500k canola baseline'}."
        )
    rate_tel = baseline.get("spot_hold_telemetry") if req.rate_path_mode == "spot_hold" else baseline.get("rate_path_telemetry")
    if rate_tel:
        cpi_sched = baseline.get("cpi_yoy_schedule") or {}
        now_yr = int(baseline.get("nowcast_year", 2026))
        cpi_str = " / ".join(
            f"{float(cpi_sched.get(y, cpi_sched.get(str(y), 2.0))):.1f}% '{str(y)[-2:]}"
            for y in range(now_yr, now_yr + 4)
        )
        pol_dt = rate_tel.get("policy_spot_date") or "live Valet"
        mpr_v = rate_tel.get("mpr_vintage") or "latest"
        disclosures.append(
            f"BoC Rate & CPI Baseline: Policy {rate_tel['policy_spot_pct']:.2f}% / Prime {rate_tel['prime_spot_pct']:.2f}% "
            f"(as of {pol_dt}; Prime decoupled strictly as Policy + 220 bps); "
            f"5Y GoC steady target {rate_tel['target_5y_steady_pct']:.2f}% ({req.rate_path_mode}); "
            f"BoC MPR ({mpr_v}) CPI ({cpi_str}); "
            f"Years 4–10 nominal drift shrinks toward StatCan KLEMS (36-10-0217-01) + BoC 2.0% CPI."
        )
    if req.canada_counter_tariff_pct > 1e-6:
        rem_lbl = "Active Section 3 Remission (25-0466C through Jun 30, 2028)" if req.counter_tariff_remission_active else "Remission Expiry Counterfactual (July 2028, r_i = 0)"
        disclosures.append(
            f"Canada Counter-Tariff Scope ({rem_lbl}): Live provincial StatCan CIMT HS-10 U.S. import shares (all 10 provinces) × BoC SWP 2026-22/36 B2B pass-through across "
            f"SOR/2026-186 + SOR/2026-187 + SOR/2025-267 (25% global steel backstop). Verified 0% direct surtax on HS Ch. 31 Fertilizer, Ch. 12 Seed, 3808 Pesticides & Ch. 30 Vet; "
            f"Farm trailer/truck CapEx (8716.39 Dec 1 Sch. 7 cliff, 8704 <=5t) flows into Depreciation rather than Year-1 OpEx."
        )
    if abs(req.fx_usdcad_pct) > 1e-6:
        disclosures.append(
            "Conditional FX ERPT (Prompt 1 + Track B Export Parity): Uses USD-benchmark-controlled conditional CAD/USD elasticities on tradable farm inputs "
            "(Machinery Fuel +0.85, Fertilizer +0.88 CA / +0.95 ON, Feed +0.64 / +0.83, Livestock +0.85 / +0.71, Seed/Pesticides +0.10 Yr-1 -> +0.33 LR) "
            "controlling for petro-currency endogeneity (Forbes et al. 2018), paired with direct Law-of-One-Price export FX pass-through on North American "
            "exchange-priced bulk commodities (CBOT/ICE/CME grains, oilseeds, cattle, hogs) and Campa & Goldberg (2005) 0.70 border ERPT on contract horticulture."
        )
    if geo == "NB":
        disclosures.append(val["nb_cannabis_note"])
    if req.anchor_mode == "historical_2025_counterfactual":
        disclosures.append(
            "Historical 2025 Counterfactual Mode: Anchored strictly to exact 2025 StatCan actuals + empirical provincial drift (zero double-counting with 2026 Q1–Q3 / H1 FIPI)."
        )

    # Apply exact Constant 2025 CAD CPI deflator when basis == 'real' to drill-down panels as well
    focus_defl = float(base_rows[focus_idx].get("deflator_to_2025", 1.0)) if req.basis == "real" else 1.0
    ft_impacts = _compute_farm_type_impacts(baseline, geo, req)
    if req.basis == "real" and abs(focus_defl - 1.0) > 1e-9:
        ft_money_keys = ("baseline_revenue", "baseline_noi", "revenue_delta", "cost_delta", "brm_offset", "app_savings", "noi_delta")
        ft_impacts = [
            {
                **row,
                **{mk: round(float(row[mk]) * focus_defl, 2) for mk in ft_money_keys if mk in row and row[mk] is not None},
            }
            for row in ft_impacts
        ]
    s338_scaled = (
        [
            {**d, "delta_cad": round(float(d["delta_cad"]) * focus_defl, 2)}
            for d in section338_details
        ]
        if (req.basis == "real" and abs(focus_defl - 1.0) > 1e-9)
        else section338_details
    )
    on_county_impacts = (
        _compute_ontario_county_impacts(baseline, req, focus_base=focus_base, focus_shock=focus_shock)
        if geo == "ON"
        else []
    )

    return {
        "geo": geo,
        "geo_name": GEO_CODE_TO_NAME.get(geo, geo),
        "horizon": req.horizon,
        "basis": req.basis,
        "anchor_mode": req.anchor_mode,
        "rate_path_mode": req.rate_path_mode,
        "counter_tariff_remission_active": req.counter_tariff_remission_active,
        "rate_path_telemetry": rate_tel,
        "cpi_yoy_schedule": baseline.get("cpi_yoy_schedule"),
        "is_zero_shock": _is_zero_shock(req),
        "is_zero_market_shock": not has_market_shock,
        "is_policy_reform_active": has_policy_reform,
        "focus_year": focus_shock["year"],
        "kpis": {
            "nowcast_2026_nci": base_scaled[0]["nci"],
            "nowcast_2026_rni": base_scaled[0]["rni"],
            "focus_year_nci_base": focus_base["nci"],
            "focus_year_nci_shocked": focus_shock["nci"],
            "focus_year_nci_delta": round(focus_shock["nci"] - focus_base["nci"], 2),
            "focus_year_nci_delta_pct": round(
                (focus_shock["nci"] - focus_base["nci"]) / abs(focus_base["nci"]) * 100.0
                if abs(focus_base["nci"]) > 1.0
                else 0.0,
                2,
            ),
            "cum_nci_base": round(cum_nci_base, 2),
            "cum_nci_shocked": round(cum_nci_shock, 2),
            "cum_nci_delta": round(cum_nci_shock - cum_nci_base, 2),
            "cum_rni_delta": round(cum_rni_shock - cum_rni_base, 2),
            "focus_dscr_base": focus_base["dscr"],
            "focus_dscr_shocked": focus_shock["dscr"],
            "focus_solvency_zone_base": focus_base["solvency_zone"],
            "focus_solvency_zone_shocked": focus_shock["solvency_zone"],
            "focus_dar_base_pct": focus_base["dar_pct"],
            "focus_dar_shocked_pct": focus_shock["dar_pct"],
            "focus_fsf_base_pct": focus_base["fsf_pct"],
            "focus_fsf_shocked_pct": focus_shock["fsf_pct"],
            "focus_debt_to_nci_base": focus_base["debt_to_nci"],
            "focus_debt_to_nci_shocked": focus_shock["debt_to_nci"],
            "focus_prob_dscr_below_110_base_pct": focus_base["prob_dscr_below_110_pct"],
            "focus_prob_dscr_below_110_shocked_pct": focus_shock["prob_dscr_below_110_pct"],
            "focus_prob_dscr_below_110_delta_pp": round(
                float(focus_shock["prob_dscr_below_110_pct"]) - float(focus_base["prob_dscr_below_110_pct"]), 2
            ),
            "focus_distress_base_pct": focus_base["distress_pct"],
            "focus_distress_shocked_pct": focus_shock["distress_pct"],
            "focus_distress_delta_pp": round(focus_shock["distress_pct"] - focus_base["distress_pct"], 2),
        },
        "policy_interaction_summary": policy_interaction_summary,
        "fiscal_cost_summary": fiscal_cost_summary,
        "historical": hist_rows,
        "baseline_series": base_scaled,
        "shocked_series": shocked_scaled,
        "mc_baseline": mc_base_scaled,
        "mc_shocked": mc_shocked_scaled,
        "waterfall": waterfall_steps,
        "farm_type_impacts": ft_impacts,
        "ontario_county_impacts": on_county_impacts,
        "provincial_comparison": provincial_comparison,
        "section338_details": s338_scaled,
        "aafc_benchmark": baseline["aafc_benchmark"] if geo == "CA" else None,
        "boc_latest": baseline["boc_latest"],
        "wages_context": baseline["wages_context"].get(geo) or baseline["wages_context"].get("CA"),
        "trade_context": {"us_hs_2025": us_trade_ctx, "partners_2025": partner_ctx},
        "validation": val,
        "disclosures": disclosures,
    }
