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
