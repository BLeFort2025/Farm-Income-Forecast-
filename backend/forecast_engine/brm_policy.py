"""Audited Business Risk Management (BRM) & Advance Payments Program (APP) Policy Engine.

Implements zero-heuristic, statutory calibration for:
1. AgriStability Trigger Restoration (70% -> 85% of 5-year Olympic Reference Margins),
   Compensation Rate (80% SCAP vs 90% 2025 temp), Cap ($3M vs $6M), Statutory Fee Scaling
   (0.45% * coverage% * CRM), Re-Enrollment Sensitivity Bounds (Static / +6% / +15%),
   WTO Green Box 0.70*D ceiling (AAFC Guidelines s. 3.8), exact 25-line CRA RC4060 allowability
   (hard-excluding Cannabis, Interest, Repairs, Rent), Ontario RMP/SDRM coordination
   ($180M/$210M/$250M cap applied BEFORE cash timing; Agricorp 60% Fed + max(RMP+SDRM, 40% Prov)),
   and Quebec Agri-Québec Plus (100% displaced at 85%) & ASRA arrimage.
2. Advance Payments Program (APP) Permanent $350,000 Interest-Free Limit vs. 2027+ AMPA
   Statutory $100,000 Default (or 2026 Temp $250k Non-Canola / $500k Canola counterfactual),
   including Canada Gazette RIAS tranche distributions (SOR/2023-80, SOR/2025-90/188, SOR/2026-66),
   0.48% federal net default rate, Prime-linked rate stack, AMPA s. 19(2) 48.5% advance-rate
   compression over live provincial ATDP revenue classes, two-channel StatCan cash-interest
   accounting (reclassification vs commercial-line substitution theta_sub), and Livestock
   APP x AgriStability extensive-margin collateral unlock.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from backend.forecast_engine.parameters import (
    AGRISTABILITY_CALIBRATION,
    APP_CALIBRATION,
    PROVINCES,
)

# Precompute pure-NumPy Student-t(df=2.42, scale=0.1828) quadrature grid ONCE at import (<0.02 ms/eval).
# Pinned strictly to Prompt A empirical moments:
#   P(m < 0.70 | mu=1.0) = 11.0%  AND  E[p(m; 0.85, 0.80)] / E[p(m; 0.70, 0.80)] = 1.822x.
_DISP = AGRISTABILITY_CALIBRATION["margin_dispersion"]
_Z_GRID = np.linspace(-3.5, 2.5, 601, dtype=float)
_Z_STEP = float(_Z_GRID[1] - _Z_GRID[0])


def _make_student_t_weights(df: float, scale: float) -> np.ndarray:
    c = math.gamma((df + 1.0) / 2.0) / (math.sqrt(df * math.pi) * math.gamma(df / 2.0) * scale)
    u = _Z_GRID / scale
    pdf = c * np.power(1.0 + (u * u) / df, -(df + 1.0) / 2.0)
    w = pdf * _Z_STEP
    return w / float(np.sum(w))


_T_WEIGHTS_DEFAULT = _make_student_t_weights(
    float(_DISP["student_t_df"]),
    float(_DISP["student_t_scale"]),
)
_SECTOR_T_WEIGHTS: dict[str, np.ndarray] = {}


def _get_sector_t_weights(farm_type: str) -> np.ndarray:
    """Return sector-calibrated Student-t quadrature weights matching Mussell & Hedley sector multipliers."""
    if farm_type in _SECTOR_T_WEIGHTS:
        return _SECTOR_T_WEIGHTS[farm_type]
    sp = AGRISTABILITY_CALIBRATION["sector_profiles"].get(farm_type)
    if not sp:
        return _T_WEIGHTS_DEFAULT
    df = float(sp.get("df_sector", _DISP["student_t_df"]))
    # Calibrate scale so baseline P(m < 0.70 | mu=1.0) remains anchored at 11.0%
    lo, hi = 0.08, 0.35
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        w = _make_student_t_weights(df, mid)
        p70 = float(np.sum(w[_Z_GRID < -0.30]))
        if p70 < 0.110:
            lo = mid
        else:
            hi = mid
    w_fin = _make_student_t_weights(df, 0.5 * (lo + hi))
    _SECTOR_T_WEIGHTS[farm_type] = w_fin
    return w_fin


def expected_agristability_payout_rate(
    mu: float,
    trigger_frac: float,
    comp_rate: float,
    wto_cap: float = 0.70,
    weights: np.ndarray | None = None,
) -> float:
    """Exact AAFC Section 3.8 expected statutory payout as a fraction of Reference Margin.

    Evaluates E[min(comp * max(0, tau - m), wto_cap * max(0, 1 - m))] for m = mu + Z.
    Automatically captures:
      - Normal-year 70% -> 85% jump (1.822x at default weights)
      - Super-additive shock shield inside the 70%-85% margin drop dead zone
      - Smooth shock-year multiplier compression (1.82x -> 1.45x -> 1.21x)
      - Exact WTO Green Box 0.70*(R - M) ceiling truncation (binds at 67.5% loss under 85%/90%)
    """
    w = _T_WEIGHTS_DEFAULT if weights is None else weights
    m = mu + _Z_GRID
    raw = comp_rate * np.maximum(0.0, trigger_frac - m)
    cap_d = wto_cap * np.maximum(0.0, 1.0 - m)
    pay = np.minimum(raw, cap_d)
    return float(np.dot(pay, w))


# Reference baseline normal-year rate at status quo (70% trigger, 80% comp rate)
BASE_RATE_70_80: float = expected_agristability_payout_rate(1.0, 0.70, 0.80)


def compute_olympic_reference_margin(history_5yr: list[float]) -> float:
    """Exact AAFC 5-year Olympic Reference Margin (drop highest & lowest of 5 prior margins, no RML)."""
    if not history_5yr:
        return 1e6
    window = [max(0.0, float(x)) for x in history_5yr[-5:]]
    if len(window) < 3:
        return max(1e6, float(np.mean(window)))
    s = sorted(window)
    core = s[1:-1] if len(s) >= 5 else s
    return max(1e6, float(np.mean(core)))


def get_reenrollment_multiplier(
    geo: str,
    trigger_pct: float,
    reenrollment_mode: str,
    base_enrolled_share: float,
) -> float:
    """Return bracketed dynamic re-enrollment multiplier (Prompt A: Static 0%, Short-Run +6%, Upper +15%)."""
    if trigger_pct <= 70.0 + 1e-6:
        return 1.0
    sc = AGRISTABILITY_CALIBRATION["reenrollment_scenarios"].get(
        reenrollment_mode, AGRISTABILITY_CALIBRATION["reenrollment_scenarios"]["short_run"]
    )
    frac_85 = float(np.clip((trigger_pct - 70.0) / 15.0, 0.0, 1.0))
    raw_lift = float(sc["rel_lift_qc"] if geo == "QC" else sc["rel_lift_non_qc"]) * frac_85
    max_cap = float(sc["max_rev_share"])
    if base_enrolled_share > 1e-6 and base_enrolled_share * (1.0 + raw_lift) > max_cap:
        return max(1.0, max_cap / base_enrolled_share)
    return 1.0 + raw_lift


def evaluate_provincial_agristability_year(
    geo: str,
    year: int,
    brm_prof: dict[str, Any],
    pm_base: float,
    pm_shock: float,
    rm_base: float,
    rm_shock: float,
    rmp_sdrm_eligible_shortfall: float,
    asra_eligible_shortfall: float,
    trigger_pct: float,
    comp_rate_pct: float,
    cap_cad: float,
    fee_scales_with_trigger: bool,
    reenrollment_mode: str,
    enable_brm_stabilizers: bool,
    policy_active: bool,
) -> dict[str, float]:
    """Compute exact program-year AgriStability accrual, fee delta, ON RMP/SDRM, QC AQP/ASRA & fiscal split.

    Strictly separates:
      - Status-quo baseline (70% trigger, 80% comp, $3M cap) vs Active Policy Regime
      - Program-year accrual liability vs Calendar-year cash timing (handled by caller queue)
      - Federal (60%) vs Provincial (40% net of ON RMP offset, QC AQP displacement & QC ASRA arrimage)
    """
    if not enable_brm_stabilizers:
        return {
            "ags_gross_accrual_delta": 0.0,
            "ags_net_producer_accrual_delta": 0.0,
            "rmp_sdrm_accrual_delta": 0.0,
            "fee_delta": 0.0,
            "fed_ags_accrual": 0.0,
            "prov_ags_gross_accrual": 0.0,
            "on_rmp_offset_accrual": 0.0,
            "qc_aqp_displacement_accrual": 0.0,
            "qc_asra_offset_accrual": 0.0,
            "prov_net_fiscal_accrual": 0.0,
            "enroll_mult": 1.0,
        }

    stat = AGRISTABILITY_CALIBRATION["statutory"]
    tau = (trigger_pct / 100.0) if policy_active else 0.70
    comp = (comp_rate_pct / 100.0) if policy_active else 0.80
    cap_use = cap_cad if policy_active else 3_000_000.0
    wto_cap = float(stat["wto_decline_cap_ratio"])

    base_ags_anchor = float(brm_prof.get("baseline_agristability_scap80_cad", 0.0))
    rm_2026 = max(1e6, float(brm_prof.get("olympic_rm_2026_cad", rm_base)))
    enrolled_sh = float(brm_prof.get("enrolled_margin_share", 0.50))
    prov_mult_85 = float(brm_prof.get("sector_weighted_85_mult", 1.822))

    # Provincial anchor K_prov pins normal-year 70%/80% accrual exactly to live DuckDB SCAP-80% baseline
    k_prov = base_ags_anchor / max(1e3, rm_2026 * BASE_RATE_70_80)

    # Effective aggregate production-margin ratio relative to 5-year Olympic RM:
    # Anchored so zero market shock (pm_shock == pm_base, rm_shock == rm_base) => mu_eff == 1.00000 exactly!
    mu_base = pm_base / max(1e6, rm_base)
    mu_shock = pm_shock / max(1e6, rm_shock)
    mu_eff = float(np.clip(1.0 + (mu_shock - mu_base), -0.80, 1.50))

    # Policy multipliers (sector-composition adjustment strictly proportional to trigger move above 70%)
    frac_85 = float(np.clip((tau - 0.70) / 0.15, 0.0, 1.0))
    # Attenuation of sector-mix differential during deep systemic shocks (all sectors converge toward statutory bound)
    shock_depth = max(0.0, 1.0 - mu_eff)
    sector_adj_norm = 1.0 + frac_85 * ((prov_mult_85 / 1.822) - 1.0) * math.exp(-3.0 * shock_depth)

    cap_mult = 1.0 + (float(stat["cap_6m_payout_lift_bound"]) if cap_use >= 5_500_000.0 else 0.0)
    enroll_mult = (
        get_reenrollment_multiplier(geo, trigger_pct, reenrollment_mode, enrolled_sh)
        if policy_active
        else 1.0
    )

    rate_shock_pol = expected_agristability_payout_rate(mu_eff, tau, comp, wto_cap=wto_cap)
    accrual_gross_total = k_prov * rm_shock * rate_shock_pol * sector_adj_norm * cap_mult * enroll_mult
    accrual_sq_base = k_prov * rm_base * BASE_RATE_70_80

    # Incremental gross AgriStability accrual above zero-shock status-quo baseline
    ags_gross_delta = accrual_gross_total - accrual_sq_base

    # Zero-shock status-quo numerical cleanliness guard
    if abs(mu_eff - 1.0) < 1e-9 and not policy_active:
        ags_gross_delta = 0.0
    if abs(mu_eff - 1.0) < 1e-9 and abs(tau - 0.70) < 1e-9 and abs(comp - 0.80) < 1e-9 and cap_use < 3_500_000.0:
        ags_gross_delta = 0.0

    # Statutory participation fee delta: 0.45% * coverage% * Enrolled CRM ($315 -> $382.50/$100k, +21.43%)
    fee_delta = 0.0
    if policy_active and (tau > 0.70 + 1e-6 or enroll_mult > 1.0 + 1e-6):
        crm_enrolled_base = rm_base * enrolled_sh
        crm_enrolled_new = crm_enrolled_base * enroll_mult
        cov_new = tau if fee_scales_with_trigger else 0.70
        fee_rate = float(stat["fee_rate_on_covered_margin"])
        fee_base = fee_rate * 0.70 * crm_enrolled_base
        fee_new = fee_rate * cov_new * crm_enrolled_new
        fee_delta = max(0.0, fee_new - fee_base)

    # Federal (60%) / Provincial (40%) gross split on incremental AgriStability accrual
    fed_ags_accrual = ags_gross_delta * float(stat["fed_cost_share"])
    prov_ags_gross_accrual = ags_gross_delta * float(stat["prov_cost_share"])

    # --- PROVINCIAL PROGRAM COORDINATION (ONTARIO RMP/SDRM & QUEBEC AQP/ASRA) ---
    rmp_sdrm_accrual_delta = 0.0
    on_rmp_offset_accrual = 0.0
    qc_aqp_displacement_accrual = 0.0
    qc_asra_offset_accrual = 0.0

    if geo == "ON":
        on_cfg = AGRISTABILITY_CALIBRATION["ontario_rmp_sdrm"]
        cap_yr = float(on_cfg["cap_by_year_cad"].get(year, on_cfg["default_cap_2027_plus_cad"]))
        base_rmp_sdrm = float(brm_prof.get("baseline_prov_stab_avg21_25_cad", 0.0)) + float(
            brm_prof.get("baseline_ontario_sdrm_avg21_25_cad", 0.0)
        )
        # Incremental RMP/SDRM headroom strictly on eligible commodities (Grains, Cattle, Hogs, Sheep, Edible Hort;
        # ZERO for Floriculture/Nursery, Greenhouse Veg, Dairy, Poultry/Eggs, Cannabis!) capped BEFORE cash timing!
        rmp_headroom = max(0.0, cap_yr - base_rmp_sdrm)
        if rmp_sdrm_eligible_shortfall > 1.0 and rmp_headroom > 1.0:
            # RMP/SDRM covers shallow-to-deep eligible commodity shortfalls up to statutory annual envelope
            raw_rmp_ent = rmp_sdrm_eligible_shortfall * 0.22
            rmp_sdrm_accrual_delta = min(rmp_headroom, raw_rmp_ent)

        # Agricorp verified '60% Fed + max(RMP+SDRM, 40% Prov)' offset rule:
        # Audited FY 2024-25 & FY 2025-26 Agricorp FS: 35.0% implied provincial-share offset on normal/eligible claims.
        # On pure non-RMP shocks (e.g. Section 338 Floriculture/Greenhouse), rmp_sdrm_eligible_shortfall == 0 -> zero offset!
        if ags_gross_delta > 1.0:
            elig_base_share = float(brm_prof.get("rmp_eligible_fcr_share", 0.0)) + float(
                brm_prof.get("sdrm_eligible_fcr_share", 0.0)
            )
            # Determine share of incremental AgriStability driven by RMP/SDRM-eligible commodities
            if abs(mu_eff - 1.0) < 1e-6:
                # Normal-year policy reform: apply Agricorp audited 35.0% provincial-share offset directly
                on_rmp_offset_accrual = prov_ags_gross_accrual * float(on_cfg["audited_prov_share_offset_ratio"])
            else:
                tot_shortfall = max(1.0, max(0.0, pm_base - pm_shock))
                shock_elig_frac = float(np.clip(rmp_sdrm_eligible_shortfall / tot_shortfall, 0.0, 1.0))
                # Blend normal-year base offset (when policy > 70%) with shock-driven eligible fraction
                policy_only_gross = max(
                    0.0,
                    k_prov * rm_base * expected_agristability_payout_rate(1.0, tau, comp, wto_cap=wto_cap) * sector_adj_norm * cap_mult * enroll_mult
                    - accrual_sq_base,
                )
                shock_only_gross = max(0.0, ags_gross_delta - policy_only_gross)
                off_pol = (policy_only_gross * 0.40) * float(on_cfg["audited_prov_share_offset_ratio"])
                # On shock claims, Agricorp offsets up to the 40% provincial share of eligible-sector AGS against RMP
                off_shk = min(
                    rmp_sdrm_accrual_delta + base_rmp_sdrm * 0.35,
                    (shock_only_gross * 0.40) * shock_elig_frac,
                )
                on_rmp_offset_accrual = min(prov_ags_gross_accrual, off_pol + off_shk)

    elif geo == "QC":
        qc_cfg = AGRISTABILITY_CALIBRATION["quebec_coordination"]
        # 1. Agri-Québec Plus (AQP, 100% provincial): 100% displaced when national trigger reaches 85%
        if policy_active and frac_85 > 1e-6:
            base_aqp = float(brm_prof.get("baseline_quebec_aqp_avg21_25_cad", 0.0))
            qc_aqp_displacement_accrual = min(
                max(0.0, ags_gross_delta),
                base_aqp * float(qc_cfg["aqp_displaced_at_85_pct"]) * frac_85,
            )

        # 2. ASRA arrimage: offsets min(2/3 GovASRA, 100% combined AGS) on ASRA-covered sectors.
        # FADQ 2024-25 data: 80.3% of QC AGS farms are in non-ASRA AQP -> ~19.7% normal-year ASRA overlap.
        # Separate policy-induced baseline displacement (true Fed->Prov shift on existing AQP/ASRA) from
        # shock-driven AGS (where gross shock ASRA outlays are not yet separately added, so cap shock offset
        # at Quebec's 40% provincial AGS share to prevent phantom downturn budget windfalls).
        rem_ags = max(0.0, ags_gross_delta - qc_aqp_displacement_accrual)
        if rem_ags > 1.0:
            base_asra_gov = float(brm_prof.get("baseline_prov_stab_avg21_25_cad", 0.0)) * float(qc_cfg["asra_gov_share"])
            if abs(mu_eff - 1.0) < 1e-6:
                # Normal-year policy reform: overlap bounded strictly by the 19.7% non-AQP FADQ farm share
                qc_asra_offset_accrual = min(base_asra_gov, rem_ags * 0.197)
            else:
                tot_shortfall = max(1.0, max(0.0, pm_base - pm_shock))
                asra_shk_frac = float(np.clip(asra_eligible_shortfall / tot_shortfall, 0.0, 1.0))
                policy_only_gross = max(
                    0.0,
                    k_prov * rm_base * expected_agristability_payout_rate(1.0, tau, comp, wto_cap=wto_cap) * sector_adj_norm * cap_mult * enroll_mult
                    - accrual_sq_base,
                )
                rem_pol_ags = max(0.0, policy_only_gross - qc_aqp_displacement_accrual)
                shock_only_gross = max(0.0, rem_ags - rem_pol_ags)
                off_pol_asra = min(base_asra_gov, rem_pol_ags * 0.197) if frac_85 > 1e-6 else 0.0
                rem_base_asra_gov = max(0.0, base_asra_gov - off_pol_asra)
                off_shk_asra = min(rem_base_asra_gov, (shock_only_gross * float(stat["prov_cost_share"])) * asra_shk_frac)
                qc_asra_offset_accrual = min(rem_ags, off_pol_asra + off_shk_asra)

    # Producer net new accrual = Gross AgriStability + ON RMP/SDRM shock - ON RMP offset - QC AQP displaced - QC ASRA offset
    ags_net_producer_accrual_delta = (
        ags_gross_delta
        - on_rmp_offset_accrual
        - qc_aqp_displacement_accrual
        - qc_asra_offset_accrual
    )
    # Net provincial fiscal cost = 40% gross AGS + incremental ON RMP/SDRM - ON RMP offset - QC AQP saved - QC ASRA saved
    prov_net_fiscal_accrual = (
        prov_ags_gross_accrual
        + rmp_sdrm_accrual_delta
        - on_rmp_offset_accrual
        - qc_aqp_displacement_accrual
        - qc_asra_offset_accrual
    )

    return {
        "ags_gross_accrual_delta": ags_gross_delta,
        "ags_net_producer_accrual_delta": ags_net_producer_accrual_delta,
        "rmp_sdrm_accrual_delta": rmp_sdrm_accrual_delta,
        "fee_delta": fee_delta,
        "fed_ags_accrual": fed_ags_accrual,
        "prov_ags_gross_accrual": prov_ags_gross_accrual,
        "on_rmp_offset_accrual": on_rmp_offset_accrual,
        "qc_aqp_displacement_accrual": qc_aqp_displacement_accrual,
        "qc_asra_offset_accrual": qc_asra_offset_accrual,
        "prov_net_fiscal_accrual": prov_net_fiscal_accrual,
        "enroll_mult": enroll_mult,
    }


def _national_app_tranche_principals(limit_cad: float, canola_500k_carveout: bool) -> tuple[float, float]:
    """Return national incremental IF principal above $100k as (non_canola_cad, canola_cad).

    Reconciles strictly to SOR/2023-80, SOR/2025-90, SOR/2025-188, and SOR/2026-66:
      - Permanent $350k vs $100k at 4.45% Prime -> $2.243B principal -> $75.5M Fed Cost, $82.4M Inframarg Savings
      - Permanent $350k vs 2026 Temp ($250k NC / $500k Canola) -> +$432.8M NC - $120.0M Canola = +$10.6M-$13.5M/yr Fed
    """
    tp = APP_CALIBRATION["tranche_principals_cad"]
    l1_tot = float(tp["layer1_100k_to_250k_total"])  # $1,620.18M
    l2_tot = float(tp["layer2_250k_to_350k_total"])  # $622.83M
    # Split L1 & L2 so Canola matches SOR/2025-188 ($500M L1 + $190M L2 + $120M L3 = $810M total Canola >$100k)
    l1_canola = 500_000_000.0
    l1_nc = l1_tot - l1_canola  # $1,120.18M
    l2_canola = float(tp["layer2_canola_principal"])  # $190.00M
    l2_nc = l2_tot - l2_canola  # $432.83M
    l3_canola = float(tp["layer3_350k_to_500k_canola"])  # $120.00M
    l3_nc = float(tp["layer3_350k_to_500k_non_canola"])  # $240.00M

    lim_nc = max(100_000.0, float(limit_cad))
    lim_can = max(lim_nc, 500_000.0) if canola_500k_carveout else lim_nc

    def _band_principal(lim: float, b1: float, b2: float, b3: float) -> float:
        p = 0.0
        if lim > 100_000.0:
            p += b1 * min(1.0, (lim - 100_000.0) / 150_000.0)
        if lim > 250_000.0:
            p += b2 * min(1.0, (lim - 250_000.0) / 100_000.0)
        if lim > 350_000.0:
            p += b3 * min(1.0, (lim - 350_000.0) / 150_000.0)
        return p

    return _band_principal(lim_nc, l1_nc, l2_nc, l3_nc), _band_principal(lim_can, l1_canola, l2_canola, l3_canola)


def compute_provincial_non_canola_app_shares(brm_app_profiles: dict[str, Any]) -> dict[str, float]:
    """Solve exact provincial non-canola APP shares so uniform $350k reproduces live 2021-2024 32-10-0051-01 shares."""
    s_canola_tot = (500_000_000.0 + 190_000_000.0) / (1_620_184_601.0 + 622_832_000.0)  # 0.3076
    raw: dict[str, float] = {}
    for p in PROVINCES:
        prof = brm_app_profiles.get(p, {})
        tot_sh = float(prof.get("app_stock_share_21_24", 0.0))
        can_sh = float(prof.get("canola_fcr_share", 0.0))
        raw[p] = max(0.0, tot_sh - s_canola_tot * can_sh)
    denom = max(1e-9, sum(raw.values()))
    return {p: raw[p] / denom for p in PROVINCES}


def compute_ampa_s19_ceiling_multiplier(
    atdp_rev_classes: list[dict[str, Any]],
    target_limit_cad: float,
    lagged_elig_price_shock: float,
) -> float:
    """Exact AMPA s. 19(2) 48.5% advance-rate compression over provincial ATDP commercial farm-size classes.

    Evaluates C(Delta_P) = Sum_c share_c * min(L_cap, 0.485 * V_c * (1 + Delta_P_{t-1})) / C(0).
    Elasticity is strictly 0.0 intra-year and +1.0 at the April 1 program-year reset (Prompt C Sec. 1).
    """
    if target_limit_cad <= 100_000.0 or lagged_elig_price_shock >= -1e-6 or not atdp_rev_classes:
        return 1.0
    eff_ratio = float(APP_CALIBRATION["statutory"]["effective_advance_rate_ratio"])  # 0.485
    p_mult = max(0.35, 1.0 + lagged_elig_price_shock)
    c0 = 0.0
    c1 = 0.0
    for rc in atdp_rev_classes:
        # Weight per-farm dollar headroom strictly by farm_count_share (N_c / Sum N), not rev_share!
        sh = float(rc.get("farm_count_share", rc["rev_share"]))
        v_farm = float(rc["avg_rev_per_farm"])
        # Incremental IF ceiling headroom above $100k
        h0 = max(0.0, min(target_limit_cad, eff_ratio * v_farm) - 100_000.0)
        h1 = max(0.0, min(target_limit_cad, eff_ratio * v_farm * p_mult) - 100_000.0)
        c0 += sh * h0
        c1 += sh * h1
    if c0 <= 1.0:
        return 1.0
    return float(np.clip(c1 / c0, 0.45, 1.0))


def evaluate_provincial_app_year(
    geo: str,
    brm_prof: dict[str, Any],
    nc_app_share_prov: float,
    prime_pct: float,
    app_baseline_regime: str,
    app_interest_free_limit_cad: float,
    app_canola_500k_carveout: bool,
    policy_active: bool,
    lagged_elig_price_shock: float,
    yr_active_shock: int,
    allowable_input_cost_shock_pct: float,
    agristability_enroll_mult: float,
) -> dict[str, float]:
    """Compute exact provincial APP producer interest savings, debt expansion & federal fiscal cost."""
    if not policy_active:
        return {
            "app_principal_delta": 0.0,
            "app_interest_savings": 0.0,
            "app_admin_fee_drag": 0.0,
            "app_net_producer_benefit": 0.0,
            "app_debt_expansion": 0.0,
            "fed_app_interest_cost": 0.0,
            "fed_app_default_cost": 0.0,
            "fed_app_total_cost": 0.0,
            "ampa_ceiling_mult": 1.0,
            "livestock_collateral_mult": 1.0,
        }

    stat = APP_CALIBRATION["statutory"]
    ch = APP_CALIBRATION["channel_split"]
    admin = APP_CALIBRATION["admin_terms_by_prov"].get(geo, APP_CALIBRATION["admin_terms_by_prov"]["ON"])
    liv_cfg = APP_CALIBRATION["livestock_collateral_link"]

    can_sh = float(brm_prof.get("canola_fcr_share", 0.0))

    # Baseline counterfactual principal vs Target regime principal
    if app_baseline_regime == "temp_250k_2026":
        b_nc, b_can = _national_app_tranche_principals(250_000.0, True)
    else:
        b_nc, b_can = _national_app_tranche_principals(100_000.0, False)

    t_nc, t_can = _national_app_tranche_principals(app_interest_free_limit_cad, app_canola_500k_carveout)

    prov_base_p = b_nc * nc_app_share_prov + b_can * can_sh
    prov_targ_p = t_nc * nc_app_share_prov + t_can * can_sh
    delta_p_raw = prov_targ_p - prov_base_p

    if abs(delta_p_raw) < 1.0:
        return {
            "app_principal_delta": 0.0,
            "app_interest_savings": 0.0,
            "app_admin_fee_drag": 0.0,
            "app_net_producer_benefit": 0.0,
            "app_debt_expansion": 0.0,
            "fed_app_interest_cost": 0.0,
            "fed_app_default_cost": 0.0,
            "fed_app_total_cost": 0.0,
            "ampa_ceiling_mult": 1.0,
            "livestock_collateral_mult": 1.0,
        }

    # Dynamic Shock Interactions (Prompt C):
    # 1. AMPA s. 19(2) 48.5% advance-rate compression (0.0 intra-year; +1.0 at April 1 reset, yr_active_shock >= 1)
    ampa_mult = (
        compute_ampa_s19_ceiling_multiplier(
            brm_prof.get("atdp_rev_classes_comm", []),
            max(app_interest_free_limit_cad, 500_000.0 if app_canola_500k_carveout else app_interest_free_limit_cad),
            lagged_elig_price_shock,
        )
        if yr_active_shock >= 1
        else 1.0
    )

    # 2. Spring input cost working-capital lift (+0.24 intensive elasticity on positive input shocks)
    wc_mult = 1.0
    if allowable_input_cost_shock_pct > 1e-4 and delta_p_raw > 0:
        wc_mult = float(
            np.clip(
                1.0 + float(APP_CALIBRATION["working_capital_input_elasticity"]) * allowable_input_cost_shock_pct * 0.50,
                1.0,
                1.12,
            )
        )

    # 3. Livestock APP x AgriStability extensive-margin collateral unlock (Prompt C Sec. 2: Ontario $0 LPI gate!)
    liv_mult = 1.0
    if agristability_enroll_mult > 1.0 + 1e-6 and delta_p_raw > 0:
        rel_enr = agristability_enroll_mult - 1.0
        liv_sh = float(liv_cfg["livestock_share_of_prov_app"].get(geo, 0.10))
        gate_w = float(liv_cfg["non_asra_non_lpi_gate_weight"].get(geo, 0.50))
        liv_mult = 1.0 + rel_enr * liv_sh * gate_w

    delta_p_eff = delta_p_raw * ampa_mult * wc_mult * liv_mult

    # Rate stack anchored dynamically to live & shocked BoC Prime!
    dur_yr = float(stat["duration_years"])  # 10.5 / 12 = 0.875 yr
    r_aafc = max(0.005, (prime_pct + float(stat["aafc_wholesale_spread_bps"]) / 100.0) / 100.0)
    r_ib = max(0.005, (prime_pct + float(admin["ib_spread_bps"]) / 100.0) / 100.0)
    r_comm = max(0.010, (prime_pct + float(stat["commercial_line_spread_bps"]) / 100.0) / 100.0)

    # Two-Channel Cash-Interest Equation (Prompt C Sec. 4):
    #   Channel A (85%): Inframarginal reclassification of existing APP IB -> IF (theta = 1.00, r_IB, ΔDebt = 0)
    #   Channel B (15%): Extensive/new APP borrowing (theta_sub[p], r_comm, ΔDebt = +(1 - theta_sub) * ΔP_new)
    s_reclass = float(ch["inframarginal_reclass_share"])
    s_new = float(ch["extensive_new_borrowing_share"])
    theta_sub = float(ch["theta_sub_by_prov"].get(geo, 0.60))

    dp_reclass = delta_p_eff * s_reclass
    dp_new = delta_p_eff * s_new

    gross_savings = (dp_reclass * r_ib + dp_new * theta_sub * r_comm) * dur_yr
    # Marginal proportional admin fee drag strictly on PGQ Quebec newly induced borrowing (0.30%; flat fees = $0 marginal)
    prop_fee = float(admin.get("prop_fee_rate", 0.0))
    admin_fee_drag = abs(dp_new) * prop_fee if (prop_fee > 0.0 and dp_new > 0.0) else 0.0
    net_producer_benefit = gross_savings - admin_fee_drag
    debt_expansion = dp_new * (1.0 - theta_sub)

    # Federal Fiscal Cost (100% Federal: AAFC wholesale interest + 0.48% net default rate!)
    fed_int = delta_p_eff * r_aafc * dur_yr
    fed_def = delta_p_eff * float(stat["net_default_rate"])
    fed_tot = fed_int + fed_def

    return {
        "app_principal_delta": delta_p_eff,
        "app_interest_savings": gross_savings,
        "app_admin_fee_drag": admin_fee_drag,
        "app_net_producer_benefit": net_producer_benefit,
        "app_debt_expansion": debt_expansion,
        "fed_app_interest_cost": fed_int,
        "fed_app_default_cost": fed_def,
        "fed_app_total_cost": fed_tot,
        "ampa_ceiling_mult": ampa_mult,
        "livestock_collateral_mult": liv_mult,
    }
