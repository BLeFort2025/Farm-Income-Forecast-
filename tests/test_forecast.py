"""Comprehensive reconciliation, econometric, performance & API tests for Phase 2 Forecast Engine."""

from __future__ import annotations

import time
from fastapi.testclient import TestClient

from backend.forecast_engine.parameters import PROVINCES
from backend.main import app

client = TestClient(app)


def test_zero_shock_exact_identity_and_speed():
    """Zero shocks must yield exact $0.00 delta across 5 & 10 years (no legacy phantom NCI drift)."""
    # Warm cache
    r_base = client.get("/api/forecast/baseline", params={"geo": "ON", "horizon": 5})
    assert r_base.status_code == 200
    d = r_base.json()
    assert d["is_zero_shock"] is True
    assert len(d["baseline_series"]) == 5
    assert d["baseline_series"][0]["year"] == 2026
    assert d["baseline_series"][-1]["year"] == 2030

    for b, s in zip(d["baseline_series"], d["shocked_series"]):
        assert abs(s["nci"] - b["nci"]) < 0.01
        assert abs(s["rni"] - b["rni"]) < 0.01
        assert abs(s["fcr"] - b["fcr"]) < 0.01
        assert abs(s["opex"] - b["opex"]) < 0.01
        assert s["attribution"]["nci_delta"] == 0.0

    # Latency benchmark for cached 1,000-path vectorized Monte Carlo
    t0 = time.perf_counter()
    r_sim = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "horizon": 10, "interest_rate_bps": 150, "fertilizer_pct": 25, "n_sims": 1000},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert r_sim.status_code == 200
    assert len(r_sim.json()["shocked_series"]) == 10
    assert elapsed_ms < 500.0, f"Simulate endpoint too slow: {elapsed_ms:.1f} ms"


def test_accounting_identities_and_waterfall_reconciliation_under_extreme_shocks():
    """Every shocked year must satisfy StatCan accounting identities and 100% waterfall reconciliation."""
    payload = {
        "geo": "ON",
        "horizon": 5,
        "shock_start_offset": 1,
        "interest_rate_bps": 250,
        "fertilizer_pct": 35,
        "fuel_pct": 40,
        "grains_oilseeds_pct": -20,
        "us_export_tariff_pct": 25,
        "canada_counter_tariff_pct": 20,
        "fx_usdcad_pct": 8,
        "targeted_section338_active": True,
        "enable_brm_stabilizers": True,
        "enable_supply_managed_cop": True,
    }
    resp = client.post("/api/forecast/simulate", json=payload)
    assert resp.status_code == 200
    d = resp.json()

    # Year 0 (2026) untouched when shock_start_offset=1
    assert d["shocked_series"][0]["attribution"]["nci_delta"] == 0.0
    # Year 1 (2027) shocked negatively
    assert d["shocked_series"][1]["attribution"]["nci_delta"] < 0.0

    for row in d["shocked_series"]:
        assert abs((row["crops"] + row["livestock"] + row["direct_payments"]) - row["fcr"]) < 1.0
        assert abs((row["non_interest_opex"] + row["interest"]) - row["opex"]) < 1.0
        assert abs((row["fcr"] - row["opex"]) - row["nci"]) < 1.0
        assert abs((row["nci"] + row["income_in_kind"] - row["depreciation"]) - row["rni"]) < 1.0
        assert abs((row["rni"] + row["vic"]) - row["tni"]) < 1.0

    # Waterfall bridge reconciles Baseline NCI + all deltas == Shocked NCI
    wf = d["waterfall"]
    start_nci = wf[0]["value"]
    end_nci = wf[-1]["value"]
    delta_sum = sum(step["value"] for step in wf[1:-1])
    assert abs((start_nci + delta_sum) - end_nci) < 1.0

    # Verify Ontario 48 counties & ATDP farm types returned
    assert len(d["ontario_county_impacts"]) >= 45
    assert len(d["farm_type_impacts"]) >= 8


def test_provincial_additivity_under_baseline_and_shocks():
    """Canada ('CA') must equal the exact sum of all 10 provinces at baseline AND under shocks."""
    shock = {"horizon": 5, "interest_rate_bps": 150, "fuel_pct": 25, "us_export_tariff_pct": 15, "include_mc": False}
    ca = client.post("/api/forecast/simulate", json={"geo": "CA", **shock}).json()
    prov_res = [client.post("/api/forecast/simulate", json={"geo": p, **shock}).json() for p in PROVINCES]

    for idx in range(5):
        sum_base_nci = sum(pr["baseline_series"][idx]["nci"] for pr in prov_res)
        sum_shock_nci = sum(pr["shocked_series"][idx]["nci"] for pr in prov_res)
        assert abs(ca["baseline_series"][idx]["nci"] - sum_base_nci) < 5.0
        assert abs(ca["shocked_series"][idx]["nci"] - sum_shock_nci) < 5.0

    # AAFC national pre-shock benchmark included for CA only
    assert ca["aafc_benchmark"] is not None
    assert ca["aafc_benchmark"]["nci_2026_cad"] == 20_200_000_000.0
    assert len(ca["provincial_comparison"]) == 10


def test_ffsc_distress_dispersion_and_brm_cop_mechanics():
    """Baseline distress must reflect real provincial solvency (BC > ON > SK), never flattened to 8.32%."""
    bc = client.get("/api/forecast/baseline", params={"geo": "BC"}).json()["baseline_series"][0]
    on = client.get("/api/forecast/baseline", params={"geo": "ON"}).json()["baseline_series"][0]
    sk = client.get("/api/forecast/baseline", params={"geo": "SK"}).json()["baseline_series"][0]

    assert bc["distress_pct"] > on["distress_pct"] > sk["distress_pct"]
    assert bc["distress_pct"] > 15.0
    assert sk["distress_pct"] < 3.0

    # Verify Supply-Managed COP pass-through reduces NCI hit under input shock
    s_on = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "feed_pct": 25, "fuel_pct": 25, "enable_supply_managed_cop": True, "include_mc": False},
    ).json()
    s_off = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "feed_pct": 25, "fuel_pct": 25, "enable_supply_managed_cop": False, "include_mc": False},
    ).json()
    assert s_on["shocked_series"][0]["attribution"]["cop_passthrough_delta"] > 0.0
    assert s_off["shocked_series"][0]["attribution"]["cop_passthrough_delta"] == 0.0
    assert s_on["shocked_series"][0]["nci"] > s_off["shocked_series"][0]["nci"]


def test_presets_and_market_futures_unit_fix():
    """Temporal-safe presets separated cleanly; CBOT/CME USX futures properly divided by 100."""
    pr = client.get("/api/forecast/presets").json()
    assert len(pr["prospective"]) >= 5
    assert len(pr["historical_counterfactuals"]) >= 2

    mk = client.get("/api/forecast/markets").json()
    assert "V80691311" in mk["boc_rates"]
    fut_map = {f["symbol"]: f for f in mk["futures"]}
    if "ZC=F" in fut_map:
        assert 1.0 < fut_map["ZC=F"]["price_usd"] < 20.0, "CBOT Corn must be USD/bu, not 100x cents!"
        assert fut_map["ZC=F"]["unit_divisor_applied"] == 100.0
    if "LE=F" in fut_map:
        assert 0.5 < fut_map["LE=F"]["price_usd"] < 10.0, "CME Cattle must be USD/lb, not 100x cents!"


def test_ontario_enterprise_budgets_reconciliation_and_bug_fixes():
    """Verify live OMAFA corn/beef/sheep ingestion, 100% line_items reconciliation, and fixed heuristics."""
    cat = client.get("/api/forecast/enterprise-budgets").json()
    keys = {b["enterprise_key"] for b in cat["budgets"]}
    assert "omafa_grain_corn_conv_2026" in keys
    assert "omafa_beef_calf_finish_2025" in keys
    assert "omafa_sheep_ewe_flock_2024" in keys

    # Check 100% line_items reconciliation on EVERY budget in catalog
    for b in cat["budgets"]:
        res = client.post(
            "/api/forecast/enterprise-budgets/stress",
            json={"enterprise_key": b["enterprise_key"], "shock_fuel_pct": 25.0, "shock_interest_bps": 100.0},
        )
        assert res.status_code == 200
        d = res.json()
        sum_base = sum(li["baseline_per_unit"] for li in d["line_items"])
        sum_shock = sum(li["shocked_per_unit"] for li in d["line_items"])
        assert abs(sum_base - d["summary"]["baseline_total_cost_per_unit"]) < 0.05
        assert abs(sum_shock - d["summary"]["shocked_total_cost_per_unit"]) < 0.05
        assert abs((d["summary"]["baseline_revenue_per_unit"] - sum_base) - d["summary"]["baseline_net_margin_per_unit"]) < 0.05

    # Verify Greenhouse Tomatoes packing is NOT shocked by diesel fuel (+50% fuel -> DSM delta == 0)
    gh = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "gh_tomatoes_acre_2025", "shock_fuel_pct": 50.0},
    ).json()
    dsm_line = next(li for li in gh["line_items"] if "Drying, Storage" in li["item"])
    assert dsm_line["delta_per_unit"] == 0.0

    # Verify Apple Year-1 $33,585/ac capex is NOT shocked by annual seed slider
    ap = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "apple_hd_establish_yr1_2025", "shock_seed_pct": 50.0},
    ).json()
    cap_line = next(li for li in ap["line_items"] if "Establishment CapEx" in li["item"])
    assert cap_line["delta_per_unit"] == 0.0

    # Verify invalid key returns 400 (no silent soybean fallback)
    bad = client.post("/api/forecast/enterprise-budgets/stress", json={"enterprise_key": "does_not_exist"})
    assert bad.status_code == 400


def test_forecast_csv_export():
    resp = client.post("/api/forecast/export/csv", json={"geo": "ON", "horizon": 5, "interest_rate_bps": 100})
    assert resp.status_code == 200
    assert "text/csv" in resp.headers.get("content-type", "")
    assert "Baseline_NCI_CAD" in resp.text


def test_all_six_empirical_calibration_packs():
    """Verify quantitative invariants for all 6 empirical calibration packs (Prompts 1–6)."""
    from backend.forecast_engine.parameters import (
        CONDITIONAL_FX_INPUT_ERPT,
        SUT_2022_DIRECT_IMPORT_SHARES,
        SUT_2023_DIRECT_IMPORT_SHARES,
    )

    # Prompt 1: 3x repairs_custom SUT bug fixed + 2023 SUT + USD-controlled conditional FX ERPT
    assert abs(SUT_2022_DIRECT_IMPORT_SHARES["CA"]["repairs_custom"] - 0.2590) < 0.002
    assert abs(SUT_2022_DIRECT_IMPORT_SHARES["ON"]["repairs_custom"] - 0.2517) < 0.002
    assert SUT_2023_DIRECT_IMPORT_SHARES["CA"]["fertilizer"] > 0.25
    assert CONDITIONAL_FX_INPUT_ERPT["CA"]["fuel"][0] >= 0.80
    r_fx = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "horizon": 5, "shock_start_offset": 0, "fx_usdcad_pct": 10.0, "include_mc": False},
    ).json()
    opex_fx_1 = r_fx["shocked_series"][0]["opex"] - r_fx["baseline_series"][0]["opex"]
    opex_fx_2 = r_fx["shocked_series"][1]["opex"] - r_fx["baseline_series"][1]["opex"]
    assert 300_000_000.0 < opex_fx_1 < 700_000_000.0
    assert opex_fx_2 > opex_fx_1  # Yr-1 -> Long-Run ERPT ramp

    # Prompt 2: Active Sec. 3 remission vs July 2028 expiry + segregated CapEx -> Depreciation channel
    r_act = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "canada_counter_tariff_pct": 25.0, "counter_tariff_remission_active": True, "shock_start_offset": 0, "include_mc": False},
    ).json()
    r_exp = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "canada_counter_tariff_pct": 25.0, "counter_tariff_remission_active": False, "shock_start_offset": 0, "include_mc": False},
    ).json()
    act_opex_d = r_act["shocked_series"][0]["opex"] - r_act["baseline_series"][0]["opex"]
    exp_opex_d = r_exp["shocked_series"][0]["opex"] - r_exp["baseline_series"][0]["opex"]
    act_depr_d = r_act["shocked_series"][0]["depreciation"] - r_act["baseline_series"][0]["depreciation"]
    assert exp_opex_d > act_opex_d * 1.8
    assert act_depr_d > 1_000_000.0

    # Prompt 3: Dec 9 BoC 2.75%/4.95%, Oct 2026 MPR CPI (2.9/3.1/2.2/2.0), spot_hold toggle
    r_tp = client.get("/api/forecast/baseline", params={"geo": "CA", "horizon": 10, "rate_path_mode": "neutral_tp_blend"}).json()
    r_sh = client.get("/api/forecast/baseline", params={"geo": "CA", "horizon": 10, "rate_path_mode": "spot_hold"}).json()
    assert abs(r_tp["rate_path_telemetry"]["policy_spot_pct"] - 2.75) < 0.01
    assert abs(r_tp["rate_path_telemetry"]["prime_spot_pct"] - 4.95) < 0.01
    assert r_tp["cpi_yoy_schedule"]["2026"] == 2.9
    assert r_tp["cpi_yoy_schedule"]["2027"] == 3.1
    assert r_tp["cpi_yoy_schedule"]["2028"] == 2.2
    assert r_tp["cpi_yoy_schedule"]["2029"] == 2.0
    assert r_sh["rate_path_mode"] == "spot_hold"

    # Prompt 4: Corn drying NG vs Propane, Swine Oct 2026 & ODFAP 2025 Dairy exact reconciliation, Pub 60 substitution
    sw = client.post("/api/forecast/enterprise-budgets/stress", json={"enterprise_key": "omafa_swine_farrow_to_finish_oct2026"}).json()
    assert abs(sw["summary"]["baseline_total_cost_per_unit"] - 250.85) < 0.02
    assert abs(sw["summary"]["baseline_net_margin_per_unit"] - (-20.06)) < 0.02

    dy = client.post("/api/forecast/enterprise-budgets/stress", json={"enterprise_key": "odfap_ontario_dairy_2025"}).json()
    assert abs(dy["summary"]["baseline_total_cost_per_unit"] - 80.33) < 0.02
    assert abs(dy["summary"]["baseline_net_margin_per_unit"] - 34.24) < 0.02

    c_ng = client.post("/api/forecast/enterprise-budgets/stress", json={"enterprise_key": "omafa_grain_corn_conv_2026", "shock_fuel_pct": 50.0, "corn_drying_mode": "commercial_ng_elevator"}).json()
    c_pr = client.post("/api/forecast/enterprise-budgets/stress", json={"enterprise_key": "omafa_grain_corn_conv_2026", "shock_fuel_pct": 50.0, "corn_drying_mode": "on_farm_propane_dryer"}).json()
    dsm_ng = next(x["delta_per_unit"] for x in c_ng["line_items"] if "Drying" in x["item"])
    dsm_pr = next(x["delta_per_unit"] for x in c_pr["line_items"] if "Drying" in x["item"])
    assert dsm_pr > dsm_ng * 3.0

    nt_sub = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "grain_corn_notill_2026", "enable_user_term_debt_substitution": True, "user_term_debt_per_unit": 30.0},
    ).json()
    assert abs(nt_sub["non_cash_investment_interest_zeroed"] - 9.90) < 0.02

    # Prompt 5: 2021 Census unpooled Oxford Goats (13.81%) & Niagara Grapes (85.72%)
    r_s338 = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "targeted_section338_active": True, "shock_start_offset": 0, "include_mc": False},
    ).json()
    ctys = {c["county"]: c for c in r_s338["ontario_county_impacts"]}
    assert abs(ctys["Oxford County"]["goat_share_pct"] - 13.81) < 0.2
    assert abs(ctys["Niagara Regional Municipality"]["grape_share_pct"] - 85.72) < 0.2

    # Prompt 6: Choke-capped China spillover (100% does NOT blow up linearly vs 50%)
    sk50 = client.post("/api/forecast/simulate", json={"geo": "SK", "china_export_tariff_pct": 50.0, "shock_start_offset": 0, "include_mc": False}).json()
    sk100 = client.post("/api/forecast/simulate", json={"geo": "SK", "china_export_tariff_pct": 100.0, "shock_start_offset": 0, "include_mc": False}).json()
    d50 = abs(sk50["shocked_series"][0]["fcr"] - sk50["baseline_series"][0]["fcr"])
    d100 = abs(sk100["shocked_series"][0]["fcr"] - sk100["baseline_series"][0]["fcr"])
    assert d50 > 500_000_000.0
    assert d100 < d50 * 1.35


def test_brm_policy_reforms_85pct_and_app_350k_statutory_invariants():
    """Verify zero-heuristic AgriStability 85%, APP $350k, shock interactions, MC P10 lift & 10-prov additivity."""
    # 1. Pure Policy Reform: CA 85% AgriStability + $350k APP vs 2027+ AMPA $100k statutory default
    r_ca = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "CA",
            "horizon": 5,
            "agristability_trigger_pct": 85.0,
            "agristability_fee_scales_with_trigger": True,
            "agristability_reenrollment_mode": "short_run",
            "app_baseline_regime": "ampa_statutory_100k",
            "app_interest_free_limit_cad": 350_000.0,
            "include_mc": True,
            "n_sims": 600,
        },
    ).json()
    assert r_ca["is_zero_shock"] is False
    assert r_ca["is_zero_market_shock"] is True
    assert r_ca["is_policy_reform_active"] is True
    af_ca = r_ca["fiscal_cost_summary"]["annual_focus"]
    # Statutory APP fiscal bounds at 4.95% Dec 2026 Prime (~$75M int + $10.8M 0.48% default = ~$85.6M)
    assert 75_000_000.0 < af_ca["federal_app_total_cost"] < 98_000_000.0
    assert 9_500_000.0 < af_ca["federal_app_default_cost"] < 12_500_000.0
    # Statutory fee scaling (+21.43%): CA fee delta > $14M
    assert af_ca["agristability_fee_delta"] > 14_000_000.0
    # Ontario RMP 35% offset & Quebec AQP 100% displacement active
    assert af_ca["ontario_rmp_offset_accrual"] > 8_000_000.0
    assert af_ca["quebec_aqp_displacement_accrual"] > 14_000_000.0
    # Bug #2 Fix: 85% AgriStability visibly lifts steady-state P10 Monte Carlo downside NCI!
    assert r_ca["policy_interaction_summary"]["focus_year_cash"]["mc_p10_nci_lift"] > 50_000_000.0
    # Exact 100% waterfall reconciliation with APP Relief + AgStab Fees channels
    wf = r_ca["waterfall"]
    assert abs((wf[0]["value"] + sum(x["value"] for x in wf[1:-1])) - wf[-1]["value"]) < 1.0

    # Fee freeze toggle reduces fee delta cleanly below statutory scaling
    r_freeze = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "ON",
            "agristability_trigger_pct": 85.0,
            "agristability_fee_scales_with_trigger": False,
            "agristability_reenrollment_mode": "static",
            "include_mc": False,
        },
    ).json()
    assert r_freeze["fiscal_cost_summary"]["annual_focus"]["agristability_fee_delta"] == 0.0

    # 2. APP $350k Counterfactual Comparison: 2026 Temp ($250k NC / $500k Canola) vs Permanent $350k
    # Ontario gains (+$100k non-canola headroom); Saskatchewan canola loses $350k-$500k carve-out unless kept
    r_on_250 = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "ON",
            "app_baseline_regime": "temp_250k_2026",
            "app_interest_free_limit_cad": 350_000.0,
            "include_mc": False,
        },
    ).json()
    assert r_on_250["fiscal_cost_summary"]["annual_focus"]["producer_app_savings_net"] > 1_500_000.0
    r_ca_250 = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "CA",
            "app_baseline_regime": "temp_250k_2026",
            "app_interest_free_limit_cad": 350_000.0,
            "include_mc": False,
        },
    ).json()
    # Prompt B exact benchmark: replacing 2026 temp with permanent $350k is modestly expansionary (+$10M-$16M/yr Fed)
    assert 9_000_000.0 < r_ca_250["fiscal_cost_summary"]["annual_focus"]["federal_app_total_cost"] < 16_000_000.0

    # 3. Super-Additive Policy x Shock Synergy: Spring Margin Squeeze (ON) & +200 bps Interest Hike (CA)
    r_sqz = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "ON",
            "horizon": 5,
            "shock_start_offset": 1,
            "fertilizer_pct": 25.0,
            "fuel_pct": 30.0,
            "grains_oilseeds_pct": -15.0,
            "agristability_trigger_pct": 85.0,
            "app_interest_free_limit_cad": 350_000.0,
            "include_mc": False,
        },
    ).json()
    pi_sqz = r_sqz["policy_interaction_summary"]["cumulative_cash"]
    assert pi_sqz["net_policy_shield"] > pi_sqz["pure_policy_reform_delta"]
    assert pi_sqz["interaction_synergy"] > 50_000_000.0  # Super-additive 70%->85% shield!
    # Bug #3 Fix: Ontario 48 counties receive positive BRM + APP propagation
    cty_brm_sum = sum(c["brm_offset"] for c in r_sqz["ontario_county_impacts"])
    cty_app_sum = sum(c["app_savings"] for c in r_sqz["ontario_county_impacts"])
    assert cty_brm_sum > 20_000_000.0
    assert cty_app_sum > 5_000_000.0
    # Dairy & Poultry receive strictly $0 APP savings (AMPA statutory exclusion)
    ft_map = {f["farm_type"]: f for f in r_sqz["farm_type_impacts"]}
    assert ft_map["Dairy"]["app_savings"] == 0.0
    assert ft_map["Poultry & Eggs"]["app_savings"] == 0.0
    assert ft_map["Oilseed & Grain"]["app_savings"] > 1_000_000.0

    # +200 bps Interest Rate Hike x APP $350k multiplicative hedge synergy
    r_rate = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "CA",
            "horizon": 5,
            "shock_start_offset": 1,
            "interest_rate_bps": 200.0,
            "agristability_trigger_pct": 70.0,
            "app_interest_free_limit_cad": 350_000.0,
            "include_mc": False,
        },
    ).json()
    assert r_rate["policy_interaction_summary"]["cumulative_cash"]["interaction_synergy"] > 100_000_000.0

    # 4. Exact Σ 10 Provinces ≡ Canada Additivity Under Combined BRM Reform + Market Shock
    combo = {
        "horizon": 5,
        "shock_start_offset": 1,
        "fertilizer_pct": 20.0,
        "us_export_tariff_pct": 15.0,
        "interest_rate_bps": 100.0,
        "agristability_trigger_pct": 85.0,
        "app_interest_free_limit_cad": 350_000.0,
        "include_mc": False,
    }
    ca_c = client.post("/api/forecast/simulate", json={"geo": "CA", **combo}).json()
    pr_c = [client.post("/api/forecast/simulate", json={"geo": p, **combo}).json() for p in PROVINCES]
    for idx in range(5):
        assert abs(ca_c["shocked_series"][idx]["nci"] - sum(x["shocked_series"][idx]["nci"] for x in pr_c)) < 5.0
        assert abs(ca_c["shocked_series"][idx]["interest"] - sum(x["shocked_series"][idx]["interest"] for x in pr_c)) < 5.0
    assert abs(
        ca_c["fiscal_cost_summary"]["annual_focus"]["total_fpt_fiscal_cost"]
        - sum(x["fiscal_cost_summary"]["annual_focus"]["total_fpt_fiscal_cost"] for x in pr_c)
    ) < 5.0

    # 5. Ontario Enterprise Budget ACC APP Toggle (Eligible Corn saves interest; Supply-Managed Dairy blocked!)
    corn_no_app = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "omafa_grain_corn_conv_2026", "scale_units": 500, "enable_app_interest_free": False},
    ).json()
    corn_app = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={
            "enterprise_key": "omafa_grain_corn_conv_2026",
            "scale_units": 500,
            "enable_app_interest_free": True,
            "app_limit_cad": 350_000.0,
            "app_baseline_limit_cad": 100_000.0,
        },
    ).json()
    assert corn_app["app_active"] is True
    assert corn_app["app_whole_farm_savings"] > 5_000.0
    assert corn_app["summary"]["whole_farm_shocked_net"] > corn_no_app["summary"]["whole_farm_shocked_net"]
    # 100% line-item reconciliation holds with APP active
    assert abs(sum(li["shocked_per_unit"] for li in corn_app["line_items"]) - corn_app["summary"]["shocked_total_cost_per_unit"]) < 0.05

    dairy_app = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "odfap_ontario_dairy_2025", "enable_app_interest_free": True, "app_limit_cad": 350_000.0},
    ).json()
    assert dairy_app["app_eligible"] is False
    assert dairy_app["app_active"] is False
    assert dairy_app["app_whole_farm_savings"] == 0.0


def test_track_a_correctness_reconciliation_and_security_invariants(monkeypatch):
    """Regression suite locking in every Track A P0 accounting, county reconciliation, enterprise, and security fix."""
    from backend.forecast_engine.baseline import build_all_provincial_baselines
    from backend.forecast_engine.brm_policy import compute_ampa_s19_ceiling_multiplier

    # 1. AMPA s. 19(2) Double Bug Fix: n_farms > 0 from 'Farms reporting' + farm_count_share weighting
    b5 = build_all_provincial_baselines(5)
    for g, min_2m_avg in (("CA", 6_000_000.0), ("ON", 7_000_000.0)):
        rcs = b5["empirical_params"]["brm_app_profiles"][g]["atdp_rev_classes_comm"]
        top_cls = next(r for r in rcs if "2,000,000" in r["revenue_class"])
        assert top_cls["n_farms"] > 0
        assert top_cls["avg_rev_per_farm"] > min_2m_avg
        assert "farm_count_share" in top_cls
        mult_30 = compute_ampa_s19_ceiling_multiplier(rcs, 350_000.0, -0.30)
        assert 0.65 < mult_30 < 0.82, f"{g} farm_count-weighted AMPA mult={mult_30}"

    # 2. Zero Phantom Interest Tax on Interest-Free APP Debt Expansion (Years 1-5)
    r_app = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "CA",
            "horizon": 5,
            "policy_start_offset": 1,
            "app_interest_free_limit_cad": 350_000.0,
            "app_baseline_regime": "ampa_statutory_100k",
            "include_mc": False,
        },
    ).json()
    for row in r_app["shocked_series"]:
        assert abs(row["attribution"]["interest_cost_delta"]) < 1e-6, f"Phantom interest in {row['year']}: {row['attribution']}"

    # 3. Zero Phantom Input Gain on Pure FX Shock (Pro-Rata Hotelling Attribution)
    r_fx = client.post(
        "/api/forecast/simulate",
        json={"geo": "CA", "horizon": 5, "shock_start_offset": 0, "fx_usdcad_pct": 10.0, "include_mc": False},
    ).json()
    for row in r_fx["shocked_series"]:
        assert abs(row["attribution"]["input_cost_delta"]) < 1e-6, f"Phantom input gain in {row['year']}: {row['attribution']}"
    wf = r_fx["waterfall"]
    assert abs(wf[0]["value"] + sum(s["value"] for s in wf[1:-1]) - wf[-1]["value"]) < 5.0

    # 4. 48 Ontario Counties Exact Reconciliation (Nominal, Real, and Mixed-Sign Shocks) + basis="real" Drill-Down Scaling
    mix_payload = {
        "geo": "ON",
        "horizon": 5,
        "shock_start_offset": 1,
        "policy_start_offset": 1,
        "grains_oilseeds_pct": -20.0,
        "cattle_pct": 18.0,
        "fertilizer_pct": 25.0,
        "targeted_section338_active": True,
        "agristability_trigger_pct": 85.0,
        "app_interest_free_limit_cad": 350_000.0,
        "include_mc": False,
    }
    r_on_nom = client.post("/api/forecast/simulate", json={**mix_payload, "basis": "nominal"}).json()
    r_on_real = client.post("/api/forecast/simulate", json={**mix_payload, "basis": "real"}).json()
    for res in (r_on_nom, r_on_real):
        ctys = res["ontario_county_impacts"]
        assert len(ctys) == 48
        foc_yr = res["focus_year"]
        foc_base = next(x for x in res["baseline_series"] if x["year"] == foc_yr)
        assert abs(sum(c["baseline_fcr"] for c in ctys) - foc_base["fcr"]) < 5.0
        assert abs(sum(c["nci_delta"] for c in ctys) - res["kpis"]["focus_year_nci_delta"]) < 5.0
    # Strict Constant 2025 CAD deflation across farm_type_impacts, ontario_county_impacts & section338_details
    ft_nom = next(x for x in r_on_nom["farm_type_impacts"] if "Oilseed" in x["farm_type"])
    ft_real = next(x for x in r_on_real["farm_type_impacts"] if "Oilseed" in x["farm_type"])
    assert abs(ft_real["noi_delta"]) < abs(ft_nom["noi_delta"]) * 0.99
    s338_nom = sum(abs(x["delta_cad"]) for x in r_on_nom["section338_details"])
    s338_real = sum(abs(x["delta_cad"]) for x in r_on_real["section338_details"])
    assert s338_real < s338_nom * 0.99

    # 5. Counter-Tariff Remission Sunset Date (2028-07-01) Enforced Per Year (2027 < 2028 < 2029)
    r_ct = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "ON",
            "horizon": 5,
            "shock_start_offset": 1,
            "canada_counter_tariff_pct": 25.0,
            "counter_tariff_remission_active": True,
            "enable_hotelling_response": False,
            "include_mc": False,
        },
    ).json()
    ct_ratios = {}
    for s, b in zip(r_ct["shocked_series"], r_ct["baseline_series"]):
        if s["year"] in (2027, 2028, 2029):
            ct_ratios[s["year"]] = abs(s["attribution"]["counter_tariff_cost_delta"]) / b["non_interest_opex"]
    assert ct_ratios[2027] < ct_ratios[2028] < ct_ratios[2029], f"Sunset ramp failed: {ct_ratios}"

    # 6. Quebec ASRA Shock-Year Fiscal Symmetry (No Phantom Downturn Profit Under Status-Quo 70%)
    r_qc = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "QC",
            "horizon": 5,
            "shock_start_offset": 1,
            "hogs_pct": -25.0,
            "grains_oilseeds_pct": -20.0,
            "agristability_trigger_pct": 70.0,
            "include_mc": False,
        },
    ).json()
    assert r_qc["fiscal_cost_summary"]["annual_focus"]["provincial_net_fiscal_accrual"] >= 0.0

    # 7. Enterprise Budget Fixes: Vet Isolation, ACC Prime APP Rate & Rent-Free Operating WC Ratio
    for liv_key in ("omafa_beef_calf_finish_2025", "omafa_sheep_ewe_flock_2024", "omafa_swine_farrow_to_finish_oct2026"):
        r_liv = client.post(
            "/api/forecast/enterprise-budgets/stress",
            json={"enterprise_key": liv_key, "shock_pesticides_pct": 40.0},
        ).json()
        assert abs(r_liv["summary"]["cost_delta_per_unit"]) < 0.01, f"Pesticides leaked into {liv_key}"
    # Corn operating interest under +25% fertilizer must not be diluted by toggling market land rent
    c_no_rent = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "omafa_grain_corn_conv_2026", "shock_fertilizer_pct": 25.0, "include_market_land_rent": False},
    ).json()
    c_with_rent = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "omafa_grain_corn_conv_2026", "shock_fertilizer_pct": 25.0, "include_market_land_rent": True},
    ).json()
    op_no = next(li["shocked_per_unit"] for li in c_no_rent["line_items"] if "Operating Interest" in li["item"])
    op_with = next(li["shocked_per_unit"] for li in c_with_rent["line_items"] if "Operating Interest" in li["item"])
    assert abs(op_no - op_with) < 0.01
    # Sheep APP savings must use ACC Prime rate (~4.95%), not workbook 8.20%
    ewe_app = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "omafa_sheep_ewe_flock_2024", "scale_units": 1000, "enable_app_interest_free": True, "app_limit_cad": 250_000.0, "app_baseline_limit_cad": 100_000.0},
    ).json()
    assert "ACC Prime rate" in " ".join(ewe_app["methodology_notes"])

    # 8. API Security, GZip Compression, County share_pct Denominator, Balance Sheet Scale & CSV Filter Parity
    gz_resp = client.get("/api/expenses?geo=ON&year=2025", headers={"Accept-Encoding": "gzip"})
    assert gz_resp.status_code == 200
    assert gz_resp.headers.get("content-encoding") == "gzip"

    monkeypatch.setenv("ALLOW_WEB_SYNC", "false")
    sync_resp = client.post("/api/updates/sync")
    assert sync_resp.status_code == 403

    csv_inj = client.get("/api/export/csv?dataset=balance_sheet&geo=ON;bad%20name&year=2025")
    assert csv_inj.status_code == 200
    cd_hdr = csv_inj.headers.get("content-disposition", "")
    assert ";" not in cd_hdr.split("filename=")[-1] and " " not in cd_hdr.split("filename=")[-1]

    csv_ffs = client.get("/api/export/csv?dataset=balance_sheet&geo=ON&year=2025&farm_type=Dairy")
    assert csv_ffs.status_code == 200
    assert "32-10-0102-01" in csv_ffs.text and "Dairy" in csv_ffs.text


def test_track_b_forecasting_rigor_and_zero_heuristic_gates():
    """Verify all 7 Track B econometric, solvency, Monte Carlo, OOS, and dead-parameter invariants."""
    import ast
    from pathlib import Path
    from backend.forecast_engine import parameters as params_mod
    from backend.forecast_engine.baseline import build_all_provincial_baselines
    from backend.forecast_engine.shocks import _tariff_price_multiplier

    base = build_all_provincial_baselines(horizon=10)
    val = base["validation"]
    emp = base["empirical_params"]

    # Gate 1 (WP-B1): 10-year zero-shock RNI & DSCR stability (no structural collapse) + live KLEMS MFP
    assert emp["klems_drift_anchors"]["ca_klems_mfp_cagr_30y"] > 0.004
    for g, min_dscr35 in (("CA", 1.20), ("ON", 1.15)):
        rows = base["forecasts"][g]
        r27, r35 = rows[1], rows[-1]
        assert r35["rni"] > 0.90 * r27["rni"], f"{g} 10-yr RNI collapsed: {r27['rni']} -> {r35['rni']}"
        assert r35["dscr"] > min_dscr35, f"{g} 2035 DSCR too low: {r35['dscr']}"

    # Gate 2 (WP-B7): Multi-year expanding-window VECM+DAR beats legacy independent drift on h=1,2,3,5 (>=25% at h=5)
    assert val["nci_nowcast_oos"]["CA_mape_pct"] < 4.5
    assert val["rni_nowcast_oos"]["CA_mape_pct"] < 12.0
    my = val["multiyear_vecm_vs_legacy_oos"]["by_geo"]
    for g in ("CA", "ON"):
        for hk in ("h1", "h2", "h3", "h5"):
            assert my[g][hk]["vecm_nci_mape_pct"] < my[g][hk]["legacy_nci_mape_pct"], f"{g} {hk} VECM failed to beat legacy"
            assert my[g][hk]["vecm_rni_mae_cad"] < my[g][hk]["legacy_rni_mae_cad"], f"{g} {hk} RNI MAE failed"
        assert my[g]["h5"]["nci_mape_reduction_pct"] >= 25.0, f"{g} h=5 reduction too small: {my[g]['h5']}"

    # Gate 3 (WP-B2): Year t+1 World Bank Fertilizer + FIPI bridge strictly beats 5Y median OOS
    fb = val["year_t1_fert_bridge_oos"]
    for g in ("CA", "ON"):
        assert fb[g]["bridge_mae_pp"] < fb[g]["median_mae_pp"]
        assert fb[g]["mae_reduction_pct"] >= 25.0

    # Gate 4 (WP-B3): All 10 provinces have positive LOOCV-Ridge ARDL b2 > 0 & b3 > 0 + exact 5Y yield-curve twist additivity
    for p in params_mod.PROVINCES:
        ardl = base["opex_2026"][p]["ardl"]
        assert ardl["b2"] > 0.0 and ardl["b3"] > 0.0, f"{p} ARDL clipped: {ardl}"
    r_twist = client.post(
        "/api/forecast/simulate",
        json={"geo": "CA", "horizon": 5, "interest_rate_bps": 0, "bond_5y_bps": 200, "include_mc": False},
    ).json()
    r_par = client.post(
        "/api/forecast/simulate",
        json={"geo": "CA", "horizon": 5, "interest_rate_bps": 200, "bond_5y_bps": None, "include_mc": False},
    ).json()
    d_twist = r_twist["kpis"]["cum_nci_delta"]
    d_par = r_par["kpis"]["cum_nci_delta"]
    sum_provs = sum(x["cum_nci_delta"] for x in r_twist["provincial_comparison"])
    assert d_twist < -1e7 and d_par < d_twist
    assert abs(d_twist - sum_provs) < 2.0

    # Gate 5 (WP-B4): Zero synthetic distress logit; deterministic FFSC zones & FFS provincial gamma_principal
    assert "logit" not in params_mod.SOLVENCY_PARAMS
    assert "gamma_principal_ca" not in params_mod.SOLVENCY_PARAMS
    assert "ffsc_thresholds" in params_mod.SOLVENCY_PARAMS
    for g in ["CA", *params_mod.PROVINCES]:
        gp = emp["ffs_gamma_principal"][g]["gamma_principal"]
        assert 0.04 < gp < 0.12
    sim_on = client.post("/api/forecast/simulate", json={"geo": "ON", "horizon": 5, "include_mc": True}).json()
    assert sim_on["kpis"]["focus_solvency_zone_shocked"] in ("Strong", "Caution", "Vulnerable")
    assert sim_on["kpis"]["focus_dar_shocked_pct"] > 0.0
    assert "prob_dscr_below_110_pct" in sim_on["shocked_series"][0]

    # Gate 6 (WP-B5): Unbiased Year-10 ECM Monte Carlo (|P50 - det| < 2.5%, bounded P10-P90 width < 140%) & PIT coverage
    r35_ca = base["forecasts"]["CA"][-1]
    mc35_ca = base["mc_baseline_cache"]["CA"][2035]["nci"]
    assert abs(mc35_ca["p50"] - r35_ca["nci"]) / abs(r35_ca["nci"]) < 0.025
    assert (mc35_ca["p90"] - mc35_ca["p10"]) / abs(r35_ca["nci"]) < 1.40
    pit_on = val["mc_pit_coverage_oos"]["by_geo"]["ON"]
    assert 60.0 <= pit_on["h1_p10_p90_pct"] <= 95.0
    assert 60.0 <= pit_on["h3_p10_p90_pct"] <= 95.0

    # Gate 7 (WP-B6): Smooth continuous us_lop_spillover, transparent clamp_residual_cad, 2025 CF spot_hold, 0 dead params
    m_zero = _tariff_price_multiplier(25.0, 0.70, 0.0, 0.90)
    m_tiny = _tariff_price_multiplier(25.0, 0.70, 0.001, 0.90)
    m_full = _tariff_price_multiplier(25.0, 0.70, 0.50, 0.90)
    assert m_zero == 0.0
    assert abs(m_tiny) < abs(m_full) * 0.05  # Smooth near zero — no discontinuous 0 -> 0.80 jump!
    assert "clamp_residual_cad" in sim_on["shocked_series"][0]["attribution"]

    p_path = Path("backend/forecast_engine/parameters.py")
    tree = ast.parse(p_path.read_text(encoding="utf-8"))
    top_syms = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and not t.id.startswith("_"):
                    top_syms.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and not node.target.id.startswith("_"):
            top_syms.add(node.target.id)
    meta_only = getattr(params_mod, "METADATA_ONLY_SYMBOLS", set())
    corpus = "\n".join(
        f.read_text(encoding="utf-8")
        for root in (Path("backend"), Path("tests"))
        for f in root.rglob("*.py")
        if f.resolve() != p_path.resolve()
    )
    unused = sorted(s for s in top_syms if s not in meta_only and s != "METADATA_ONLY_SYMBOLS" and s not in corpus)
    assert not unused, f"Dead/unused symbols in parameters.py: {unused}"


    honey = client.get("/api/geography/ontario-counties?year=2025&commodity=Honey").json()
    honey_share_sum = sum(c["share_pct"] or 0.0 for c in honey["counties"])
    assert honey_share_sum < 85.0, f"Suppressed counties inflated Honey share sum to {honey_share_sum}%"

    bs_on = client.get("/api/balance-sheet?geo=ON&year=2025").json()
    assert bs_on["history"][-1]["debt_to_asset"] > 5.0  # Percentage scale matching headline


def test_track_c_performance_packaging_and_ofa_brand_gates():
    """Track C gates: lossless DB compaction, shared connection pool, 10-prov CIMT tariffs, dynamic dates, OFA 6-colour & ECharts core."""
    import hashlib
    import re
    from pathlib import Path

    from backend.db import DB_PATH, get_db
    from backend.forecast_engine import parameters as params_mod
    from backend.routers import geography as geo_router
    from backend.routers.forecast import get_cached_baseline

    # Gate 1: Lossless DuckDB compaction (< 80 MiB), preserved StatCan NULL status rows, and SHA-256 checksum
    assert DB_PATH.exists()
    db_mib = DB_PATH.stat().st_size / (1024 * 1024)
    assert db_mib < 80.0, f"Compacted DuckDB expected < 80 MiB, got {db_mib:.2f} MiB"

    gz_path = DB_PATH.parent / f"{DB_PATH.name}.gz"
    sha_path = DB_PATH.parent / f"{DB_PATH.name}.gz.sha256"
    if gz_path.exists() and sha_path.exists():
        expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0].lower()
        actual_sha = hashlib.sha256(gz_path.read_bytes()).hexdigest().lower()
        assert actual_sha == expected_sha, "farm_income.duckdb.gz SHA-256 mismatch!"

    with get_db() as c1, get_db() as c2:
        null_status_rows = c1.execute(
            "SELECT COUNT(*) FROM farm_type_financials WHERE value_nominal IS NULL AND status IS NOT NULL"
        ).fetchone()[0]
        assert null_status_rows > 300_000, f"StatCan confidentiality rows lost: {null_status_rows}"

        extra_ft_slices = c1.execute(
            """
            SELECT COUNT(*) FROM farm_type_financials
            WHERE estimate_type NOT IN ('Average per farm', 'Total estimate')
              AND NOT (estimate_type = 'Farms reporting' AND metric = 'Number of farms')
            """
        ).fetchone()[0]
        assert extra_ft_slices == 0, f"Unused farm_type_financials slices remained: {extra_ft_slices}"

        cimt_provs = c2.execute(
            "SELECT COUNT(DISTINCT geo_code) FROM cimt_counter_tariff_imports_by_prov"
        ).fetchone()[0]
        assert cimt_provs == 11, f"Expected CA + 10 provinces in CIMT counter-tariff table, got {cimt_provs}"

    # Gate 2: GeoJSON in-memory mtime cache works across repeated calls
    r_geo_1 = client.get("/api/geo/ontario_cd")
    r_geo_2 = client.get("/api/geo/ontario_cd")
    assert r_geo_1.status_code == 200 and r_geo_2.status_code == 200
    assert len(r_geo_1.json()["features"]) == len(r_geo_2.json()["features"]) > 40
    assert "ontario_cd" in geo_router._GEOJSON_CACHE

    # Gate 3: 10-Province CIMT counter-tariff weights & exact provincial additivity
    base = get_cached_baseline()
    ct_weights = base["empirical_params"]["counter_tariff_profile"]["line_exposure_weights"]
    for g in ["CA", *params_mod.PROVINCES]:
        assert g in ct_weights, f"Missing counter-tariff weights for {g}"
        assert ct_weights[g]["Building & Fence Repairs"] > 0.0
        assert ct_weights[g]["Machinery Repairs"] > 0.0
        for zero_line in ("Fertilizer & Lime", "Commercial Seed", "Pesticides", "Vet & Breeding Fees"):
            assert ct_weights[g][zero_line] == 0.0, f"{g} {zero_line} must have 0% direct counter-tariff"
    # Verify province-specific differentiation (ON vs SK vs QC vs AB vs MB empirically distinct from CIMT)
    assert len({round(ct_weights[p]["Machinery Repairs"], 5) for p in ("ON", "QC", "SK", "AB", "MB")}) >= 4

    r_ct = client.post(
        "/api/forecast/simulate",
        json={"geo": "CA", "horizon": 5, "canada_counter_tariff_pct": 25.0, "include_mc": False},
    ).json()
    d_ca = r_ct["kpis"]["cum_nci_delta"]
    sum_provs = sum(x["cum_nci_delta"] for x in r_ct["provincial_comparison"])
    assert d_ca < -1e7
    assert abs(d_ca - sum_provs) < 2.0, f"10-prov counter-tariff sum gap: {d_ca} vs {sum_provs}"

    # Gate 4: Dynamic macro telemetry dates & MPR vintage exposed (no hardcoded Dec 2026 strings required)
    rt = base["rate_path_telemetry"]
    for k in ("policy_spot_date", "prime_spot_date", "bond5_spot_date", "mpr_vintage"):
        assert rt.get(k), f"Missing dynamic rate_path_telemetry.{k}"

    # Gate 5: Strict OFA 6-colour palette (zero off-brand green) & ECharts tree-shaking static gate
    src_root = Path("frontend/src")
    off_brand_hits = []
    full_echarts_hits = []
    for fpath in src_root.rglob("*.ts*"):
        text = fpath.read_text(encoding="utf-8")
        if re.search(r"2D6A4F|45,\s*106,\s*79", text, re.IGNORECASE):
            off_brand_hits.append(str(fpath))
        if re.search(r"^\s*import\s+.*from\s+['\"]echarts['\"]", text, re.MULTILINE):
            full_echarts_hits.append(str(fpath))
    assert not off_brand_hits, f"Off-brand green tokens found in: {off_brand_hits}"
    assert not full_echarts_hits, f"Full 'echarts' monolith import found in: {full_echarts_hits}"

    # Gate 6: Production requirements.txt excludes dev-only pytest
    req_lines = [ln.strip().lower() for ln in Path("requirements.txt").read_text(encoding="utf-8").splitlines()]
    assert not any(ln.startswith("pytest") for ln in req_lines), "pytest should live in requirements-dev.txt only"


