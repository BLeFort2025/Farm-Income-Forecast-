"""End-to-end API contract & mathematical reconciliation tests for FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_and_meta():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    m = client.get("/api/meta")
    assert m.status_code == 200
    data = m.json()
    assert data["latest_year"] >= 2025
    assert len(data["geos"]) == 11
    assert len(data["manifest"]) >= 17


def test_overview_canada_and_ontario():
    for geo in ("CA", "ON"):
        for basis in ("nominal", "real"):
            r = client.get(f"/api/overview?geo={geo}&year=2025&basis={basis}&compare_geo=CA")
            assert r.status_code == 200, r.text
            d = r.json()
            assert d["kpis"]["nci"]["current"] is not None
            assert d["kpis"]["fcr"]["current"] > 0
            assert len(d["accounting_waterfall"]) == 11
            assert len(d["history"]) >= 50
            assert d["ytd_pulse"] is not None


def test_driver_waterfall_exact_reconciliation():
    for geo in ("CA", "ON", "SK", "AB", "PE"):
        for measure in ("nci", "rni", "tni"):
            r = client.get(f"/api/drivers?geo={geo}&year=2025&compare_to=prior&measure={measure}&basis=nominal")
            assert r.status_code == 200, r.text
            d = r.json()
            # Must reconcile to $0.00!
            assert abs(d["reconciliation_check"]) < 1.0, f"{geo}/{measure} gap: {d['reconciliation_check']}"
            assert len(d["waterfall_steps"]) >= 4
            assert len(d["full_line_items"]) >= 30


def test_commodities_and_detail():
    r = client.get("/api/commodities?geo=ON&year=2025&basis=nominal")
    assert r.status_code == 200
    d = r.json()
    assert len(d["ranked_leaves"]) >= 25
    assert len(d["direct_payments_detail"]) > 0
    assert len(d["provincial_mix"]) == 10

    det = client.get("/api/commodities/detail?raw_commodity=Corn%20for%20grain&geo=ON")
    assert det.status_code == 200
    dd = det.json()
    assert len(dd["history"]) >= 20
    assert len(dd["quarterly"]) >= 15
    assert len(dd["fppi"]) >= 20


def test_expenses():
    r = client.get("/api/expenses?geo=ON&year=2025&basis=nominal")
    assert r.status_code == 200
    d = r.json()
    assert len(d["pillars"]) == 6
    assert len(d["items"]) == 25
    assert len(d["fipi"]) > 0
    # Canonical items must reconcile 100% to Total operating expenses after rebates
    item_sum = sum(x["current"] or 0 for x in d["items"])
    tot = d["summary"]["Total operating expenses after rebates"]["current"]
    assert abs(item_sum - tot) < 25000


def test_farm_types_balance_sheet_families():
    ft = client.get("/api/farm-types?geo=ON&year=2025&selected_farm_type=Dairy")
    assert ft.status_code == 200
    ft_json = ft.json()
    assert len(ft_json["comparison"]) == 14
    all_ft = next(r for r in ft_json["comparison"] if r["farm_type"] == "All Farm Types")
    assert all_ft["farm_count"] > 30000
    assert len(ft_json["statement"]) >= 40
    assert len(ft_json["scale_curve"]) == 9

    bs = client.get("/api/balance-sheet?geo=ON&year=2025")
    assert bs.status_code == 200
    bs_json = bs.json()
    assert bs_json["headline"]["equity"] > 0
    assert 10.0 < bs_json["headline"]["debt_to_asset"] < 30.0
    assert len(bs_json["lenders"]) >= 6

    ff = client.get("/api/farm-families?geo=ON&year=2023")
    assert ff.status_code == 200
    ff_json = ff.json()
    assert len(ff_json["by_farm_type"]) == 14
    all_ff = next(r for r in ff_json["by_farm_type"] if r["farm_type"] == "All Farm Types")
    assert all_ff["family_count"] > 30000
    assert len(ff_json["income_sources"]) == 8


def test_geography_provinces_census_omafa_geojson():
    p = client.get("/api/geography/provinces?year=2025")
    assert p.status_code == 200
    assert len(p.json()["provinces"]) == 10

    c_car = client.get("/api/geography/subprovincial?level=CAR&prov=ON")
    assert c_car.status_code == 200
    assert c_car.json()["count"] == 5

    c_cd = client.get("/api/geography/subprovincial?level=CD&prov=ON")
    assert c_cd.status_code == 200
    assert c_cd.json()["count"] >= 45

    det = client.get("/api/geography/subprovincial/detail?level=CD&boundary_uid=3539")
    assert det.status_code == 200
    assert det.json()["summary"]["region_name"] == "Middlesex"
    assert len(det.json()["municipalities"]) >= 5

    om = client.get("/api/geography/ontario-counties?year=2025")
    assert om.status_code == 200
    assert len(om.json()["counties"]) >= 45
    assert len(om.json()["county_breakdown"]) >= 10

    for layer in ("provinces", "car", "cd", "ontario_cd"):
        gj = client.get(f"/api/geo/{layer}")
        assert gj.status_code == 200
        assert len(gj.json()["features"]) > 0


def test_export_csv():
    r = client.get("/api/export/csv?dataset=commodities&geo=ON&year=2025&basis=nominal")
    assert r.status_code == 200
    assert "text/csv" in r.headers["content-type"]
    assert "Statistics Canada" in r.text


def test_sector_commodity_lens_end_to_end():
    # Ontario Grain Corn overview (exact corn receipts + Oilseed & Grain ATDP + 1993-2025 legacy)
    ov = client.get("/api/sector/overview?geo=ON&sector_id=corn&year=2025&include_legacy=true")
    assert ov.status_code == 200, ov.text
    ovd = ov.json()
    assert ovd["commodity_spotlight"]["annual_receipts"] > 1_000_000_000
    assert len(ovd["history"]) >= 30
    assert len(ovd["revenue_mix"]) >= 5

    # Ontario Grain Corn / Oilseed & Grain 100% reconciled driver waterfall
    dr = client.get("/api/sector/drivers?geo=ON&sector_id=corn&year=2025")
    assert dr.status_code == 200, dr.text
    drd = dr.json()
    assert abs(drd["reconciliation_check"]) < 1.0
    assert len(drd["waterfall_steps"]) >= 4

    # Ontario Grain Corn / Oilseed & Grain detailed expenses (in-year + 33-year history + OMAFA Jan 2026 Corn Budget)
    ex = client.get("/api/sector/expenses?geo=ON&sector_id=corn&year=2025&include_legacy=true")
    assert ex.status_code == 200, ex.text
    exd = ex.json()
    assert len(exd["items"]) == 20
    assert len(exd["pillar_history"]) >= 30
    assert len(exd["line_history"]["Fertilizers & Lime"]) >= 30
    assert exd["line_history"]["Fertilizers & Lime"][-1]["pct_of_opex"] is not None
    assert "Fertilizer" in exd["fipi_annual"]
    assert exd["fipi_map"]["Fertilizers & Lime"] == "Fertilizer"
    assert exd["omafa_corn_budget"] is not None
    assert len(exd["omafa_corn_budget"]["rows"]) >= 25
    assert exd["omafa_brm"]["available"] is True
    assert len(exd["omafa_brm"]["sub_commodities"]) == 15

    # Aggregate 40-year+ after-rebates expense history (1986-2025) + FIPI map
    agg_ex = client.get("/api/expenses?geo=ON&year=2025")
    assert agg_ex.status_code == 200
    aexd = agg_ex.json()
    assert len(aexd["line_history"]["Fertilizer & Lime"]) >= 40
    assert aexd["omafa_brm"]["available"] is True

    # Sector Balance Sheet (32-10-0102-01) & Sector Farm Family Income (32-10-0213-01)
    bs = client.get("/api/balance-sheet?geo=ON&year=2025&farm_type=Oilseed%20%26%20Grain")
    assert bs.status_code == 200, bs.text
    bsd = bs.json()
    assert bsd["mode"] == "sector_ffs"
    assert bsd["headline"]["equity"] > 1_000_000

    ff = client.get("/api/farm-families?geo=ON&year=2023&farm_type=Oilseed%20%26%20Grain")
    assert ff.status_code == 200, ff.text
    assert ff.json()["farm_type"] == "Oilseed & Grain"
    assert len(ff.json()["trend"]) >= 8
