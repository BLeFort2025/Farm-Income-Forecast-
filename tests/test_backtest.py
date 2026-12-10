"""Live Expanding-Window 2014–2025 OOS Backtest & Track 1 Zero-Heuristic Verification Tests."""

from __future__ import annotations

import time
import duckdb
import pytest
from fastapi.testclient import TestClient

from backend.forecast_engine.baseline import (
    SKIP_DUPLICATE_COMMODITY_LEAVES,
    build_all_provincial_baselines,
    run_oos_backtest,
)
from backend.forecast_engine.parameters import PRIMARY_AG_TARIFF_CONFIG, PROVINCES
from backend.main import app
from pipeline.config import DB_PATH

client = TestClient(app)


@pytest.fixture(scope="module")
def cached_baseline():
    return build_all_provincial_baselines(horizon=5)


# ==============================================================================
# WORKSTREAM 7: LIVE EXPANDING-WINDOW 2014–2025 OOS BACKTEST GATES
# ==============================================================================

def test_live_expanding_window_oos_backtest_accuracy_and_speed():
    """Live 2014–2025 expanding-window OOS backtest runs fast and meets strict accuracy gates."""
    t0 = time.perf_counter()
    bt = run_oos_backtest(start_year=2014, end_year=2025)
    elapsed_s = time.perf_counter() - t0

    assert bt["is_live_computed"] is True
    assert bt["start_year"] == 2014
    assert bt["end_year"] == 2025
    assert bt["n_years"] == 12
    assert elapsed_s < 8.0, f"OOS backtest too slow: {elapsed_s:.2f}s"

    # FCR Q1-Q3 Nowcast accuracy (CA + all 10 provinces present; Direct Payments bug fixed!)
    fcr_m = bt["fcr_nowcast_oos_mape"]
    for g in ["CA", *PROVINCES]:
        assert g in fcr_m and fcr_m[g] > 0.0
    assert fcr_m["CA"] < 2.0, f"CA FCR OOS MAPE too high: {fcr_m['CA']}%"
    assert fcr_m["ON"] < 2.0, f"ON FCR OOS MAPE too high: {fcr_m['ON']}%"

    # OpEx BU_ProvSum_Disc strictly beats naive Top-Down FIPI on CA and >= 7/10 provinces
    opx = bt["opex_nowcast_oos_mape"]
    assert opx["CA_BU_ProvSum_Disc_DecBoC"] < 1.75
    assert opx["CA_BU_ProvSum_Disc_DecBoC"] < opx["CA_TopDown_FIPI_Naive"]
    assert opx["bu_beats_top_down_count"] >= 7

    # 2-Factor ARDL Interest accuracy & R²
    intr = bt["interest_2f_ardl_oos_mape"]
    assert intr["CA_DecBoC"] < 3.5
    assert intr["CA_R2"] > 0.90
    assert intr["ON_R2"] > 0.90

    # Depreciation 5Y Drift accuracy
    dep = bt["depreciation_5y_drift_oos_mape"]
    assert dep["CA"] < 3.5
    assert dep["ON"] < 3.5

    # Sub-window check (strictly no-lookahead on 2014–2020)
    bt_sub = run_oos_backtest(start_year=2014, end_year=2020)
    assert bt_sub["n_years"] == 7
    assert bt_sub["fcr_nowcast_oos_mape"]["CA"] < 2.5

    # API baseline endpoint surfaces live-computed validation payload matching run_oos_backtest()
    api_val = client.get("/api/forecast/baseline", params={"geo": "CA"}).json()["validation"]
    assert api_val["is_live_computed"] is True
    assert api_val["fcr_nowcast_oos_mape"]["CA"] == fcr_m["CA"]
    assert api_val["opex_nowcast_oos_mape"]["CA_BU_ProvSum_Disc_DecBoC"] == opx["CA_BU_ProvSum_Disc_DecBoC"]


# ==============================================================================
# WORKSTREAMS 1, 3, 4, 5, 6: EMPIRICAL ZERO-HEURISTIC ENGINE VERIFICATION
# ==============================================================================

def test_18_commodity_unbundling_and_zero_duplicate_leaves(cached_baseline):
    """All 18 Primary Ag sectors + Cannabis/Other cover 100% of DuckDB leaves with zero double-counting."""
    baseline = cached_baseline

    # Verify >= 18 primary sectors + explicit cannabis/other_crops/other_livestock
    assert len(PRIMARY_AG_TARIFF_CONFIG) == 21
    for required_sector in (
        "floriculture_nursery", "greenhouse_vegetables", "field_vegetables", "potatoes", "fresh_fruit",
        "soybeans", "corn", "canola", "wheat_ex_durum", "durum_wheat", "oats", "barley", "dry_peas", "lentils",
        "cattle", "hogs", "dairy", "poultry_eggs", "cannabis", "other_crops", "other_livestock",
    ):
        assert required_sector in PRIMARY_AG_TARIFF_CONFIG

    # Distinct trade profiles preserved (unbundled!)
    assert PRIMARY_AG_TARIFF_CONFIG["oats"]["us_price_share"] > 0.60
    assert PRIMARY_AG_TARIFF_CONFIG["corn"]["us_price_share"] < 0.20
    assert PRIMARY_AG_TARIFF_CONFIG["canola"]["china_export_share"] > 0.25
    assert PRIMARY_AG_TARIFF_CONFIG["greenhouse_vegetables"]["us_price_share_on"] > 0.80
    assert PRIMARY_AG_TARIFF_CONFIG["cannabis"]["us_price_share"] == 0.0
    assert PRIMARY_AG_TARIFF_CONFIG["cannabis"]["pass_through"] == 0.0

    # Zero duplicate Floriculture/Eggs child leaves in fcr_2026 commodities
    for p in PROVINCES:
        comms = set(baseline["fcr_2026"][p]["commodities"].keys())
        assert not (comms & SKIP_DUPLICATE_COMMODITY_LEAVES), f"{p} leaked duplicate leaves!"


def test_empirical_feeder_ols_sm_ratios_and_counter_tariff_hs_scope(cached_baseline):
    """Feeder co-movement OLS, Supply-Managed ATDP ratios, and Canada Counter-Tariff HS scope are live-derived."""
    baseline = cached_baseline
    emp = baseline["empirical_params"]

    # Feeder-cattle OLS (replaces hardcoded 0.45)
    fc_ca = emp["feeder_comovement"]["CA"]
    fc_on = emp["feeder_comovement"]["ON"]
    fc_ab = emp["feeder_comovement"]["AB"]
    assert fc_ca["beta_cattle"] > 0.55 and fc_ca["r2"] > 0.55
    assert fc_on["beta_cattle"] > 0.65 and fc_on["r2"] > 0.65
    assert fc_ab["beta_cattle"] > 0.90 and fc_ab["r2"] > 0.65

    # Supply-managed ATDP eligible cost ratios (replaces hardcoded 0.72)
    sm_on = emp["sm_cost_ratios"]["ON"]
    sm_ca = emp["sm_cost_ratios"]["CA"]
    assert 0.70 < sm_on["dairy"]["eligible_cost_ratio"] < 0.82
    assert 0.76 < sm_on["poultry_eggs"]["eligible_cost_ratio"] < 0.88
    assert sm_on["dairy"]["eligible_cost_ratio"] != sm_on["poultry_eggs"]["eligible_cost_ratio"]
    assert sm_ca["dairy"]["eligible_cost_ratio"] != 0.72

    # Canada Counter-Tariff HS scope audit: 0 HS-31 fertilizer, 0 HS-38/12 pesticides/seed!
    ct = emp["counter_tariff_profile"]
    assert ct["scope"]["fertilizer_hs31_lines"] == 0
    assert ct["scope"]["pesticide_seed_hs38_hs12_lines"] == 0
    assert ct["scope"]["machinery_tools_lines"] > 50
    for reg in ("CA", "ON"):
        lw = ct["line_exposure_weights"][reg]
        assert lw["Fertilizer & Lime"] == 0.0
        assert lw["Commercial Seed"] == 0.0
        assert lw["Pesticides"] == 0.0
        # Prompt 2 empirical calibration: active Sec. 3 remission weights (~1.2%-4.5%), rising >2x upon July 2028 expiry
        lw_exp = ct["line_exposure_weights_remission_expired"][reg]
        assert 0.010 < lw["Machinery Repairs"] < 0.030
        assert 0.008 < lw["Twine, Wire & Containers"] < 0.025
        assert 0.030 < lw["Building & Fence Repairs"] < 0.065
        assert lw_exp["Machinery Repairs"] > lw["Machinery Repairs"] * 1.8
        assert lw_exp["Twine, Wire & Containers"] > lw["Twine, Wire & Containers"] * 3.0


def test_ontario_48_counties_empirical_census_ratios_and_commodity_cost_profiles():
    """All 48 Ontario counties use county-specific 2021 Census operating ratios & ATDP commodity cost mixes."""
    # 1. Feed shock (+30%): livestock-heavy Perth/Huron must have much larger cost % of FCR than row-crop Chatham-Kent
    res_feed = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "feed_pct": 30.0, "include_mc": False},
    ).json()
    ctys_feed = {c["county"]: c for c in res_feed["ontario_county_impacts"]}
    assert len(ctys_feed) == 48

    # Distinct 2021 Census CD operating ratios (NOT uniform 81%!)
    ratios = {c["census_operating_ratio_pct"] for c in ctys_feed.values()}
    assert len(ratios) >= 40
    assert 73.0 < ctys_feed["Chatham-Kent Division"]["census_operating_ratio_pct"] < 77.0
    assert 80.0 < ctys_feed["Essex County"]["census_operating_ratio_pct"] < 83.0
    assert 83.0 < ctys_feed["Huron County"]["census_operating_ratio_pct"] < 86.0

    # Feed cost shock intensity per FCR dollar: Perth (hogs/dairy/poultry) >> Chatham-Kent (corn/soy/veg)
    perth_feed_pct = ctys_feed["Perth County"]["cost_delta"] / ctys_feed["Perth County"]["baseline_fcr"]
    ck_feed_pct = ctys_feed["Chatham-Kent Division"]["cost_delta"] / ctys_feed["Chatham-Kent Division"]["baseline_fcr"]
    assert perth_feed_pct > ck_feed_pct * 2.5

    # 2. Heating fuel shock (+40%): greenhouse-heavy Essex must have higher heating cost % of FCR than Chatham-Kent
    res_heat = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "heating_fuel_pct": 40.0, "include_mc": False},
    ).json()
    ctys_heat = {c["county"]: c for c in res_heat["ontario_county_impacts"]}
    essex_heat_pct = ctys_heat["Essex County"]["cost_delta"] / ctys_heat["Essex County"]["baseline_fcr"]
    ck_heat_pct = ctys_heat["Chatham-Kent Division"]["cost_delta"] / ctys_heat["Chatham-Kent Division"]["baseline_fcr"]
    assert essex_heat_pct > ck_heat_pct * 1.5


def test_14_atdp_farm_types_real_expenses_balance_sheet_debt_and_section338():
    """ATDP farm-type impacts read real DuckDB expense lines (Bug A fixed), 32-10-0102 debt, and exact Section 338."""
    # Fertilizer +30% -> Oilseed & Grain must have large positive cost_delta (was $0 before Bug A fix!)
    res_fert = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "fertilizer_pct": 30.0, "include_mc": False},
    ).json()
    fts_fert = {f["farm_type"]: f for f in res_fert["farm_type_impacts"]}
    assert fts_fert["Oilseed & Grain"]["cost_delta"] > 100_000_000.0
    assert fts_fert["Oilseed & Grain"]["cost_delta"] > fts_fert["Dairy"]["cost_delta"] * 2.0

    # Feed +30% -> Hogs, Dairy, Poultry have large cost_delta
    res_feed = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "feed_pct": 30.0, "include_mc": False},
    ).json()
    fts_feed = {f["farm_type"]: f for f in res_feed["farm_type_impacts"]}
    assert fts_feed["Dairy"]["cost_delta"] > 100_000_000.0
    assert fts_feed["Poultry & Eggs"]["cost_delta"] > 100_000_000.0
    assert fts_feed["Hogs & Pigs"]["cost_delta"] > 100_000_000.0

    # Interest +200 bps -> live 32-10-0102-01 farm-type debt repricing varies by ST debt share
    res_int = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "interest_rate_bps": 200.0, "include_mc": False},
    ).json()
    fts_int = {f["farm_type"]: f for f in res_int["farm_type_impacts"]}
    assert fts_int["Potatoes"]["yr1_rate_repricing"] > fts_int["Dairy"]["yr1_rate_repricing"]
    assert fts_int["Dairy"]["cost_delta"] > 20_000_000.0

    # Targeted Section 338 -> hits Greenhouse & Nursery, Dairy, Other Livestock, Oilseed & Grain, Fruit & Tree Nuts (Grapes!)
    res_s338 = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "targeted_section338_active": True, "include_mc": False},
    ).json()
    fts_s338 = {f["farm_type"]: f for f in res_s338["farm_type_impacts"]}
    assert fts_s338["Greenhouse & Nursery"]["revenue_delta"] < -20_000_000.0
    assert fts_s338["Dairy"]["revenue_delta"] < -20_000_000.0
    assert fts_s338["Fruit & Tree Nuts"]["revenue_delta"] < -1_000_000.0  # Proves Fresh grapes fix works!
    assert abs(fts_s338["Poultry & Eggs"]["revenue_delta"]) < 1.0


def test_2025_historical_counterfactual_anchors_to_exact_duckdb_actuals():
    """2025 counterfactual base matches exact 2025 StatCan actuals and uses empirical provincial drift."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    nfi_on_25 = dict(
        con.execute("SELECT component, value_nominal FROM net_farm_income WHERE geo_code='ON' AND year=2025").fetchall()
    )
    con.close()

    res = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "ON",
            "horizon": 5,
            "anchor_mode": "historical_2025_counterfactual",
            "shock_start_offset": 0,
            "fuel_pct": 28.0,
            "fertilizer_pct": 21.0,
            "include_mc": False,
        },
    ).json()
    b0 = res["baseline_series"][0]
    assert b0["year"] == 2025
    assert abs(b0["fcr"] - nfi_on_25["Cash receipts, total"]) < 5.0
    assert abs(b0["opex"] - nfi_on_25["Operating expenses after rebates"]) < 5.0
    assert abs(b0["nci"] - nfi_on_25["Net cash income"]) < 5.0
    assert abs(b0["rni"] - nfi_on_25["Realized net income"]) < 5.0

    # Verify counterfactual drift in Year 1 (2026) is empirical (not hardcoded 2.5%!)
    b1 = res["baseline_series"][1]
    crops_g = (b1["crops"] - b0["crops"]) / b0["crops"]
    assert abs(crops_g - 0.025) > 0.001

    # Verify waterfall reconciles to $0 under 2025 counterfactual shock
    wf = res["waterfall"]
    assert abs((wf[0]["value"] + sum(s["value"] for s in wf[1:-1])) - wf[-1]["value"]) < 1.0


def test_enterprise_budgets_zero_invented_term_interest_and_empirical_drying():
    """Curated enterprise budgets have zero invented term_loan_interest and zero guessed drying/custom weights."""
    cat = {b["enterprise_key"]: b for b in client.get("/api/forecast/enterprise-budgets").json()["budgets"]}

    # Live OMAFA published term loan interest preserved; curated budgets have term_loan_interest_published=False
    assert cat["omafa_grain_corn_conv_2026"]["term_loan_interest_published"] is True
    assert cat["omafa_sheep_ewe_flock_2024"]["term_loan_interest_published"] is True
    assert cat["soybeans_rr_notill_2026"]["term_loan_interest_published"] is False
    assert cat["gh_tomatoes_acre_2025"]["term_loan_interest_published"] is False

    # Live corn2.xlsx drying share (~0.5105) × Commercial NG Elevator fuel share (22.9%) => ~0.1169; zero on non-corn budgets
    assert 0.48 < cat["omafa_grain_corn_conv_2026"]["corn_drying_share_of_dsm"] < 0.54
    assert 0.10 < cat["omafa_grain_corn_conv_2026"]["drying_energy_fuel_weight"] < 0.14
    assert cat["soybeans_rr_notill_2026"]["drying_energy_fuel_weight"] == 0.0
    assert cat["winter_wheat_srw_2026"]["drying_energy_fuel_weight"] == 0.0
    assert cat["omafa_beef_calf_finish_2025"]["drying_energy_fuel_weight"] == 0.0
    assert cat["omafa_sheep_ewe_flock_2024"]["drying_energy_fuel_weight"] == 0.0

    # Curated soybeans has NO invented Term Loan Interest line item
    soy = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "soybeans_rr_notill_2026", "shock_fuel_pct": 40.0, "shock_interest_bps": 150.0},
    ).json()
    assert not any("Term Loan" in li["item"] for li in soy["line_items"])
    # Default pass_through_custom_work=False -> zero proxy pass-through on Custom Fieldwork
    cw_line = next(li for li in soy["line_items"] if "Custom Fieldwork" in li["item"])
    assert cw_line["delta_per_unit"] == 0.0
    # Zero guessed drying fuel weight -> zero DSM delta on soybeans
    dsm_line = next(li for li in soy["line_items"] if "Drying, Storage" in li["item"])
    assert dsm_line["delta_per_unit"] == 0.0

    # Opt-in pass_through_custom_work=True uses 4-op OMAFA/ASABE shares at OFIMP $2.16/L (14.4% fuel => $3.05/ac on $53)
    soy_optin = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "soybeans_rr_notill_2026", "shock_fuel_pct": 40.0, "pass_through_custom_work": True},
    ).json()
    cw_optin = next(li for li in soy_optin["line_items"] if "Custom Fieldwork" in li["item"])
    assert 2.5 < cw_optin["delta_per_unit"] < 3.6

    # Direct shock_custom_work_pct works cleanly without proxy
    soy_direct = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "soybeans_rr_notill_2026", "shock_custom_work_pct": 20.0},
    ).json()
    cw_direct = next(li for li in soy_direct["line_items"] if "Custom Fieldwork" in li["item"])
    assert abs(cw_direct["delta_per_unit"] - 10.60) < 0.02


def test_china_tariff_spillover_respects_bilateral_exposure():
    """China tariff shocks scale spillover by actual China share (low-exposure Cattle cannot dominate Canola)."""
    res = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "CA",
            "horizon": 5,
            "anchor_mode": "historical_2025_counterfactual",
            "shock_start_offset": 0,
            "china_export_tariff_pct": -55.0,
            "include_mc": False,
        },
    ).json()
    fts = {f["farm_type"]: f for f in res["farm_type_impacts"]}
    # Oilseed & Grain (Canola 33.3% + Peas 25.6% + Soy 14%) must far exceed Beef Cattle (1.8% China share)
    assert fts["Oilseed & Grain"]["revenue_delta"] > fts["Beef Cattle & Feedlots"]["revenue_delta"] * 3.0
    # Beef Cattle (1.8% China export share) must see < 2% revenue shift under -55% China tariff (not > 10%!)
    beef_pct = abs(fts["Beef Cattle & Feedlots"]["revenue_delta"]) / max(1.0, fts["Beef Cattle & Feedlots"]["baseline_revenue"])
    assert beef_pct < 0.02
    # Total CA Year-1 NCI lift sits in realistic ~$0.8B–$2.2B range (not inflated to >$5B)
    yr0_delta = res["kpis"]["focus_year_nci_delta"]
    assert 0.8e9 < yr0_delta < 2.2e9


# ==============================================================================
# HARDENING REGRESSION TESTS (REAL BASIS, TWINE CT, ELECTRICITY, FRUIT, RATES)
# ==============================================================================

def test_provincial_comparison_matches_real_2025_basis_additivity():
    """Provincial comparison sums must equal CA cumulative NCI in BOTH nominal AND real 2025 CAD."""
    for basis in ("nominal", "real"):
        for mode in ("prospective_2026", "historical_2025_counterfactual"):
            res = client.post(
                "/api/forecast/simulate",
                json={
                    "geo": "CA",
                    "horizon": 10 if mode == "prospective_2026" else 5,
                    "basis": basis,
                    "anchor_mode": mode,
                    "shock_start_offset": 0,
                    "interest_rate_bps": 200.0,
                    "fertilizer_pct": 30.0,
                    "us_export_tariff_pct": 15.0,
                    "include_mc": False,
                },
            ).json()
            pc = res["provincial_comparison"]
            assert len(pc) == 10
            assert abs(sum(p["cum_nci_baseline"] for p in pc) - res["kpis"]["cum_nci_base"]) < 5.0
            assert abs(sum(p["cum_nci_shocked"] for p in pc) - res["kpis"]["cum_nci_shocked"]) < 5.0
            assert abs(sum(p["cum_nci_delta"] for p in pc) - res["kpis"]["cum_nci_delta"]) < 5.0


def test_counter_tariff_twine_electricity_and_hotelling_consistency_across_drills():
    """ATDP farm types and ON counties capture Twine/Containers counter-tariffs, Electricity, and Hotelling."""
    # 1. Counter-tariff +25%: Prompt 2 live CIMT + Sec. 3 remission yields ~$9–$13M active, rising >2x upon expiry
    r_ct = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "canada_counter_tariff_pct": 25.0, "counter_tariff_remission_active": True, "shock_start_offset": 0, "include_mc": False},
    ).json()
    r_ct_exp = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "canada_counter_tariff_pct": 25.0, "counter_tariff_remission_active": False, "shock_start_offset": 0, "include_mc": False},
    ).json()
    ft_act = sum(f["cost_delta"] for f in r_ct["farm_type_impacts"])
    cty_act = sum(c["cost_delta"] for c in r_ct["ontario_county_impacts"])
    ft_exp = sum(f["cost_delta"] for f in r_ct_exp["farm_type_impacts"])
    assert 7_000_000.0 < ft_act < 15_000_000.0
    assert 6_000_000.0 < cty_act < 15_000_000.0
    assert ft_exp > ft_act * 1.8

    # 2. Heating Fuel & Utilities +40%: ATDP includes Expense - Electricity (farm share), nearly doubling cost delta
    r_ht = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "heating_fuel_pct": 40.0, "shock_start_offset": 0, "include_mc": False},
    ).json()
    assert sum(f["cost_delta"] for f in r_ht["farm_type_impacts"]) > 280_000_000.0

    # 3. Hotelling toggle modulates ATDP farm types and ON counties consistently
    r_hot_on = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "fertilizer_pct": 50.0, "enable_hotelling_response": True, "shock_start_offset": 0, "include_mc": False},
    ).json()
    r_hot_off = client.post(
        "/api/forecast/simulate",
        json={"geo": "ON", "fertilizer_pct": 50.0, "enable_hotelling_response": False, "shock_start_offset": 0, "include_mc": False},
    ).json()
    assert sum(f["cost_delta"] for f in r_hot_on["farm_type_impacts"]) < sum(f["cost_delta"] for f in r_hot_off["farm_type_impacts"]) * 0.90
    assert sum(c["cost_delta"] for c in r_hot_on["ontario_county_impacts"]) < sum(c["cost_delta"] for c in r_hot_off["ontario_county_impacts"]) * 0.90


def test_fresh_fruit_full_statcan_coverage_without_double_counting(cached_baseline):
    """Fresh fruit covers 100% of Total fresh fruit (incl. tender fruit residual) with zero parent leakage."""
    for geo, min_other_fruit_2025 in (("ON", 80e6), ("BC", 120e6), ("CA", 240e6)):
        c25 = cached_baseline["actuals_2025"][geo]["commodities"]
        assert "Total fresh fruit" not in c25
        assert c25.get("Other fresh fruit (tender fruit & berries)", 0.0) > min_other_fruit_2025
        assert c25.get("Fresh grapes", 0.0) > 0.0


def test_enterprise_budgets_use_published_omafa_interest_rates():
    """Live OMAFA beef (5.95%) and sheep (8.20% op / 6.00% term) anchor to workbook published rates."""
    beef = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "omafa_beef_calf_finish_2025", "shock_interest_bps": 100.0},
    ).json()
    assert abs(beef["operating_rate_baseline_pct"] - 5.95) < 0.01
    assert abs(beef["operating_rate_shocked_pct"] - 6.95) < 0.01
    assert "calf_finish.xlsx" in beef["operating_rate_source"]

    sheep = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "omafa_sheep_ewe_flock_2024", "shock_interest_bps": 100.0},
    ).json()
    assert abs(sheep["operating_rate_baseline_pct"] - 8.20) < 0.01
    assert abs(sheep["term_rate_baseline_pct"] - 6.00) < 0.01
    assert "acceleweflock.xlsx" in sheep["operating_rate_source"]

    corn = client.post(
        "/api/forecast/enterprise-budgets/stress",
        json={"enterprise_key": "omafa_grain_corn_conv_2026", "shock_interest_bps": 100.0},
    ).json()
    # Dec 9, 2026 BoC +25 bps hike => Prime 4.95% + 0.75% corn2.xlsx spread = 5.70%
    assert abs(corn["operating_rate_baseline_pct"] - 5.70) < 0.05
    assert corn["term_rate_baseline_pct"] is not None and corn["term_rate_baseline_pct"] > 5.0


def test_oos_backtest_future_year_clamp_boc_forward_curve_and_small_provs_extreme():
    """OOS backtest clamps future years cleanly, BoC 10Y forward branch works, and small provinces survive extreme shocks."""
    from backend.forecast_engine.baseline import _build_boc_forward_rate_path

    # 1. Requesting end_year beyond available annual actuals clamps cleanly to 2025 (n_years=12)
    bt_clamped = run_oos_backtest(start_year=2014, end_year=2027)
    assert bt_clamped["end_year"] == 2025
    assert bt_clamped["n_years"] == 12
    assert bt_clamped["window"] == "2014–2025"

    # 2. Prompt 3 decoupled Prime (Policy + 220 bps) + 50/50 Neutral & TP-Adjusted 5Y GoC path + Spot Hold
    mock_boc = {
        "latest": {
            "V39079": {"date": "2026-12-10", "value": 2.75},
            "V80691311": {"date": "2026-12-10", "value": 4.95},
            "BD.CDN.5YR.DQ.YLD": {"date": "2026-12-10", "value": 3.36},
            "BD.CDN.10YR.DQ.YLD": {"date": "2026-12-10", "value": 3.62},
        },
        "term_premia_latest": {},
    }
    pr, b5, mode, telemetry = _build_boc_forward_rate_path(mock_boc, horizon=10, mode="neutral_tp_blend")
    _, b5_spot, mode_spot, _ = _build_boc_forward_rate_path(mock_boc, horizon=10, mode="spot_hold")
    assert "50_50" in mode
    assert "spot" in mode_spot and "hold" in mode_spot
    assert abs(b5[0] - 0.0336) < 1e-6
    assert abs(b5_spot[-1] - 0.0336) < 1e-6
    assert abs(pr[0] - 0.0495) < 1e-6 and abs(pr[-1] - 0.0495) < 1e-6  # Decoupled Prime stays at Neutral 2.75% + 2.20%
    assert telemetry["neutral_prime_pct"] == 4.95

    # 3. Small provinces (NL, PE, NB) under simultaneous extreme shocks + real basis
    for g in ("NL", "PE", "NB"):
        res = client.post(
            "/api/forecast/simulate",
            json={
                "geo": g,
                "horizon": 10,
                "basis": "real",
                "shock_start_offset": 0,
                "interest_rate_bps": 600.0,
                "fertilizer_pct": 120.0,
                "fuel_pct": 120.0,
                "heating_fuel_pct": 120.0,
                "grains_oilseeds_pct": -50.0,
                "cattle_pct": -50.0,
                "us_export_tariff_pct": 50.0,
                "targeted_section338_active": True,
                "include_mc": False,
            },
        )
        assert res.status_code == 200
        d = res.json()
        wf = d["waterfall"]
        assert abs((wf[0]["value"] + sum(s["value"] for s in wf[1:-1])) - wf[-1]["value"]) < 1.0

    # 4. 2025 Historical Counterfactual Section 338 matches ON county sum to ON aggregate delta
    r_hist = client.post(
        "/api/forecast/simulate",
        json={
            "geo": "ON",
            "anchor_mode": "historical_2025_counterfactual",
            "shock_start_offset": 0,
            "targeted_section338_active": True,
            "include_mc": False,
        },
    ).json()
    cty_rev = sum(c["revenue_delta"] for c in r_hist["ontario_county_impacts"])
    agg_rev = r_hist["shocked_series"][0]["attribution"]["tariff_revenue_delta"]
    assert abs(cty_rev - agg_rev) < 100.0


