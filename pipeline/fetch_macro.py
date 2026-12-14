"""Automated macro, trade, labour, World Bank Pink Sheet, and optional market futures fetchers.

Sources:
- Bank of Canada Valet API (Policy Rate V39079, Prime V80691311, 5Y GoC Bond BD.CDN.5YR.DQ.YLD, FXUSDCAD)
- Statistics Canada WDS batch coordinate API:
  * 12-10-0099-01: Provincial US merchandise trade by HS Section (seafood-free Vegetable/Fats/Food isolation)
  * 12-10-0175-01: Provincial merchandise trade by NAPCS & principal partner (All, US, China, Mexico, Japan)
  * 14-10-0063-01: Monthly LFS hourly wage rates (Agriculture & All Industries, CA + 10 provinces)
- World Bank Commodity Markets ("Pink Sheet") dynamic Excel link (Urea, DAP, Potash, WTI, NatGas, Grains)
- Optional Yahoo Finance v8 JSON CBOT/CME commodity futures (automatic USX cents -> USD /100 conversion)
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import datetime, timezone
from typing import Any

import httpx
import openpyxl

from pipeline.config import META_DIR, RAW_DIR, STATCAN_WDS_BASE

MACRO_DIR = RAW_DIR / "macro"
HEADERS = {
    "User-Agent": "OFA-Canadian-Farm-Income-Explorer/2.0 (https://ofa.on.ca)",
    "Accept": "application/json",
}

BOC_VALET_BASE = "https://www.bankofcanada.ca/valet/observations"
BOC_SERIES: list[dict[str, str]] = [
    {"series_id": "V39079", "label": "Bank of Canada Target Policy Rate", "unit": "Percent"},
    {"series_id": "V80691311", "label": "Chartered Bank Prime Business Rate", "unit": "Percent"},
    {"series_id": "BD.CDN.2YR.DQ.YLD", "label": "2-Year Government of Canada Benchmark Bond Yield", "unit": "Percent"},
    {"series_id": "BD.CDN.5YR.DQ.YLD", "label": "5-Year Government of Canada Benchmark Bond Yield", "unit": "Percent"},
    {"series_id": "BD.CDN.10YR.DQ.YLD", "label": "10-Year Government of Canada Benchmark Bond Yield", "unit": "Percent"},
    {"series_id": "FXUSDCAD", "label": "USD/CAD Daily Exchange Rate", "unit": "CAD per USD"},
]

# StatCan Geography Member ID -> Canonical geo_code (identical across 12-10-0099-01, 12-10-0175-01, 14-10-0063-01)
GEO_MEMBER_TO_CODE: dict[int, str] = {
    1: "CA",
    2: "NL",
    3: "PE",
    4: "NS",
    5: "NB",
    6: "QC",
    7: "ON",
    8: "MB",
    9: "SK",
    10: "AB",
    11: "BC",
}

# Yahoo Finance futures contracts — currency=='USX' is explicitly divided by 100.0
FUTURES_CONTRACTS: list[dict[str, Any]] = [
    {"symbol": "ZC=F", "name": "CBOT Corn Futures", "group": "Grains & Oilseeds", "display_unit": "USD/bu", "impact": "Feed & Grain Revenue"},
    {"symbol": "ZS=F", "name": "CBOT Soybean Futures", "group": "Grains & Oilseeds", "display_unit": "USD/bu", "impact": "Oilseed Revenue & Meal"},
    {"symbol": "ZW=F", "name": "CBOT Wheat Futures", "group": "Grains & Oilseeds", "display_unit": "USD/bu", "impact": "Wheat Revenue & Feed"},
    {"symbol": "LE=F", "name": "CME Live Cattle Futures", "group": "Livestock", "display_unit": "USD/lb", "impact": "Beef Receipts"},
    {"symbol": "HE=F", "name": "CME Lean Hogs Futures", "group": "Livestock", "display_unit": "USD/lb", "impact": "Hog Receipts"},
    {"symbol": "CL=F", "name": "NYMEX WTI Crude Oil", "group": "Energy", "display_unit": "USD/bbl", "impact": "Fuel & Freight"},
    {"symbol": "HO=F", "name": "NYMEX ULSD Diesel / Heating Oil", "group": "Energy", "display_unit": "USD/gal", "impact": "Diesel & Heating Fuel"},
    {"symbol": "NG=F", "name": "NYMEX Natural Gas", "group": "Energy", "display_unit": "USD/MMBtu", "impact": "Nitrogen Fertilizer & Drying"},
]


def _ensure_dirs() -> None:
    MACRO_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)


def fetch_boc_rates(start_date: str = "2000-01-01", force: bool = False) -> dict[str, Any]:
    """Fetch Bank of Canada Valet rates & FX from start_date to present, sorted strictly ascending."""
    _ensure_dirs()
    out_path = MACRO_DIR / "boc_rates.json"
    meta_path = META_DIR / "boc_rates_meta.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text(encoding="utf-8"))

    records: list[dict[str, Any]] = []
    latest_by_series: dict[str, dict[str, Any]] = {}
    term_premia_records: list[dict[str, Any]] = []
    mpr_cpi_records: list[dict[str, Any]] = []

    with httpx.Client(timeout=45.0, headers=HEADERS, follow_redirects=True) as client:
        for spec in BOC_SERIES:
            sid = spec["series_id"]
            url = f"{BOC_VALET_BASE}/{sid}/json?start_date={start_date}"
            resp = client.get(url)
            resp.raise_for_status()
            obs = resp.json().get("observations", [])
            # Always sort strictly ascending by date (guards against Valet descending recent=N order)
            obs_sorted = sorted(obs, key=lambda o: str(o.get("d", "")))
            for o in obs_sorted:
                d = o.get("d")
                raw_v = (o.get(sid) or {}).get("v")
                if d is None or raw_v in (None, ""):
                    continue
                try:
                    val = float(raw_v)
                except ValueError:
                    continue
                records.append(
                    {
                        "series_id": sid,
                        "label": spec["label"],
                        "unit": spec["unit"],
                        "obs_date": d,
                        "year": int(d[:4]),
                        "month": int(d[5:7]),
                        "value": val,
                    }
                )
            series_rows = [r for r in records if r["series_id"] == sid]
            if series_rows:
                last = series_rows[-1]
                latest_by_series[sid] = {
                    "date": last["obs_date"],
                    "value": last["value"],
                    "label": spec["label"],
                    "unit": spec["unit"],
                }

        # Official BoC GoC Term Premia (FVI_FINANCIAL_MARKETS_TP_GOC — ACM & Shadow-Rate 5Y/10Y)
        try:
            tp_url = f"{BOC_VALET_BASE}/group/FVI_FINANCIAL_MARKETS_TP_GOC/json?start_date={start_date}"
            tp_obs = client.get(tp_url).json().get("observations", [])
            for o in sorted(tp_obs, key=lambda x: str(x.get("d", ""))):
                d = o.get("d")
                if not d:
                    continue
                tp5_acm = (o.get("FVI_TP_GOC_5Y_ACM") or {}).get("v")
                tp10_acm = (o.get("FVI_TP_GOC_10Y_ACM") or {}).get("v")
                tp5_sr = (o.get("FVI_TP_GOC_5Y_SHADOWRATE") or {}).get("v")
                tp10_sr = (o.get("FVI_TP_GOC_10Y_SHADOWRATE") or {}).get("v")
                if tp5_acm in (None, "") or tp10_acm in (None, ""):
                    continue
                term_premia_records.append(
                    {
                        "obs_date": d,
                        "year": int(d[:4]),
                        "month": int(d[5:7]),
                        "tp_5y_acm": float(tp5_acm),
                        "tp_10y_acm": float(tp10_acm),
                        "tp_5y_sr": float(tp5_sr) if tp5_sr not in (None, "") else None,
                        "tp_10y_sr": float(tp10_sr) if tp10_sr not in (None, "") else None,
                    }
                )
            if term_premia_records:
                ltp = term_premia_records[-1]
                latest_by_series["FVI_TP_GOC_5Y_ACM"] = {
                    "date": ltp["obs_date"],
                    "value": ltp["tp_5y_acm"],
                    "label": "BoC 5Y GoC Term Premium (ACM)",
                    "unit": "Percent",
                }
                latest_by_series["FVI_TP_GOC_10Y_ACM"] = {
                    "date": ltp["obs_date"],
                    "value": ltp["tp_10y_acm"],
                    "label": "BoC 10Y GoC Term Premium (ACM)",
                    "unit": "Percent",
                }
        except Exception:
            pass

        # Dynamically discover latest published BoC MPR Annual Average CPI Forecast (Jan/Apr/Jul/Oct vintages)
        now_dt = datetime.now(timezone.utc)
        candidate_vintages: list[str] = []
        for yr_cand in (now_dt.year, now_dt.year - 1):
            for mo_cand in (10, 7, 4, 1):
                if yr_cand == now_dt.year and mo_cand > now_dt.month:
                    continue
                candidate_vintages.append(f"{yr_cand}M{mo_cand:02d}")
        for vint in candidate_vintages:
            series_id = f"MPR_{vint}_AARGG_CAN_CPI_YOY"
            try:
                resp = client.get(f"{BOC_VALET_BASE}/{series_id}/json")
                if resp.status_code != 200:
                    continue
                mpr_obs = resp.json().get("observations", [])
                parsed = []
                for o in sorted(mpr_obs, key=lambda x: str(x.get("d", ""))):
                    d = o.get("d")
                    raw_v = (o.get(series_id) or {}).get("v")
                    if d and raw_v not in (None, ""):
                        parsed.append(
                            {
                                "mpr_vintage": vint,
                                "year": int(d[:4]),
                                "cpi_yoy_pct": float(raw_v),
                            }
                        )
                if parsed:
                    mpr_cpi_records.extend(parsed)
                    break
            except Exception:
                continue

    payload = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "start_date": start_date,
        "latest": latest_by_series,
        "row_count": len(records),
        "records": records,
        "term_premia_records": term_premia_records,
        "mpr_cpi_records": mpr_cpi_records,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    meta_path.write_text(
        json.dumps(
            {
                "source_id": "macro_rates_boc",
                "fetched_at": payload["fetched_at"],
                "latest": latest_by_series,
                "row_count": len(records),
                "max_date": max((v["date"] for v in latest_by_series.values()), default=None),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return payload


def _wds_batch_fetch(
    client: httpx.Client,
    product_id: int,
    coords: list[str],
    latest_n: int,
    chunk_size: int = 80,
) -> list[dict[str, Any]]:
    """Fetch multiple StatCan WDS vectors via getDataFromCubePidCoordAndLatestNPeriods."""
    out: list[dict[str, Any]] = []
    for i in range(0, len(coords), chunk_size):
        batch = [
            {"productId": product_id, "coordinate": c, "latestN": latest_n}
            for c in coords[i : i + chunk_size]
        ]
        resp = client.post(f"{STATCAN_WDS_BASE}/getDataFromCubePidCoordAndLatestNPeriods", json=batch)
        resp.raise_for_status()
        for item in resp.json():
            if item.get("status") != "SUCCESS":
                continue
            obj = item.get("object") or {}
            out.append(obj)
    return out


def fetch_statcan_trade_and_wages(force: bool = False) -> dict[str, Any]:
    """Fetch targeted recent slices of StatCan 12-10-0099-01, 12-10-0175-01, and 14-10-0063-01 via WDS."""
    _ensure_dirs()
    out_path = MACRO_DIR / "statcan_trade_wages.json"
    meta_path = META_DIR / "statcan_trade_wages_meta.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text(encoding="utf-8"))

    hs_sections = {
        2: ("I", "Live animals and animal products"),
        3: ("II", "Vegetable products"),
        4: ("III", "Animal or vegetable fats and oils"),
        5: ("IV", "Prepared foodstuffs and beverages"),
        7: ("VI", "Chemical products (incl. fertilizers)"),
        17: ("XVI", "Machinery and mechanical appliances"),
    }
    trade_99 = {2: "Domestic exports", 4: "Total imports"}

    napcs_175 = {
        2: "Farm, fishing and intermediate food products",
        6: "Basic and industrial chemical, plastic and rubber products",
        8: "Industrial machinery, equipment and parts",
    }
    partners_175 = {
        1: "All countries",
        2: "United States",
        3: "China",
        4: "Mexico",
        6: "Japan",
    }
    trade_175 = {1: "Import", 2: "Domestic export"}

    naics_wages = {
        1: "All industries",
        3: "Agriculture",
    }

    us_hs_rows: list[dict[str, Any]] = []
    partner_rows: list[dict[str, Any]] = []
    wage_rows: list[dict[str, Any]] = []

    with httpx.Client(timeout=90.0, headers=HEADERS, follow_redirects=True) as client:
        # 1. Cube 12-10-0099-01: Provincial US trade by HS Section (latest 72 months = 6 full years)
        coords_99 = []
        coord_meta_99: dict[str, tuple[str, str, str, str]] = {}
        for g_id, g_code in GEO_MEMBER_TO_CODE.items():
            for t_id, t_lbl in trade_99.items():
                for hs_id, (sec_code, sec_lbl) in hs_sections.items():
                    coord = f"{g_id}.{t_id}.1.{hs_id}.0.0.0.0.0.0"
                    coords_99.append(coord)
                    coord_meta_99[coord] = (g_code, t_lbl, sec_code, sec_lbl)

        for obj in _wds_batch_fetch(client, 12100099, coords_99, latest_n=72):
            c = obj.get("coordinate")
            if c not in coord_meta_99:
                continue
            g_code, t_lbl, sec_code, sec_lbl = coord_meta_99[c]
            for pt in obj.get("vectorDataPoint") or []:
                val = pt.get("value")
                ref = pt.get("refPer")
                if val is None or not ref:
                    continue
                scalar = 10 ** int(pt.get("scalarFactorCode") or 0)
                us_hs_rows.append(
                    {
                        "ref_date": ref,
                        "year": int(ref[:4]),
                        "month": int(ref[5:7]),
                        "geo_code": g_code,
                        "trade_flow": t_lbl,
                        "hs_section": sec_code,
                        "hs_label": sec_lbl,
                        "value_cad": float(val) * scalar,
                    }
                )

        # 2. Cube 12-10-0175-01: Provincial trade by NAPCS & principal partner (latest 72 months)
        coords_175 = []
        coord_meta_175: dict[str, tuple[str, str, str, str]] = {}
        for g_id, g_code in GEO_MEMBER_TO_CODE.items():
            for t_id, t_lbl in trade_175.items():
                for n_id, n_lbl in napcs_175.items():
                    for p_id, p_lbl in partners_175.items():
                        coord = f"{g_id}.{t_id}.{n_id}.{p_id}.0.0.0.0.0.0"
                        coords_175.append(coord)
                        coord_meta_175[coord] = (g_code, t_lbl, n_lbl, p_lbl)

        for obj in _wds_batch_fetch(client, 12100175, coords_175, latest_n=72):
            c = obj.get("coordinate")
            if c not in coord_meta_175:
                continue
            g_code, t_lbl, n_lbl, p_lbl = coord_meta_175[c]
            for pt in obj.get("vectorDataPoint") or []:
                val = pt.get("value")
                ref = pt.get("refPer")
                if val is None or not ref:
                    continue
                scalar = 10 ** int(pt.get("scalarFactorCode") or 0)
                partner_rows.append(
                    {
                        "ref_date": ref,
                        "year": int(ref[:4]),
                        "month": int(ref[5:7]),
                        "geo_code": g_code,
                        "trade_flow": t_lbl,
                        "napcs_group": n_lbl,
                        "partner": p_lbl,
                        "value_cad": float(val) * scalar,
                    }
                )

        # 3. Cube 14-10-0063-01: Monthly LFS Average Hourly Wage Rate (latest 84 months)
        coords_63 = []
        coord_meta_63: dict[str, tuple[str, str]] = {}
        for g_id, g_code in GEO_MEMBER_TO_CODE.items():
            for n_id, n_lbl in naics_wages.items():
                coord = f"{g_id}.2.1.{n_id}.1.1.0.0.0.0"
                coords_63.append(coord)
                coord_meta_63[coord] = (g_code, n_lbl)

        for obj in _wds_batch_fetch(client, 14100063, coords_63, latest_n=84):
            c = obj.get("coordinate")
            if c not in coord_meta_63:
                continue
            g_code, n_lbl = coord_meta_63[c]
            for pt in obj.get("vectorDataPoint") or []:
                val = pt.get("value")
                ref = pt.get("refPer")
                if val is None or not ref:
                    continue
                wage_rows.append(
                    {
                        "ref_date": ref,
                        "year": int(ref[:4]),
                        "month": int(ref[5:7]),
                        "geo_code": g_code,
                        "industry": n_lbl,
                        "hourly_wage_cad": float(val),
                    }
                )

    payload = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "trade_us_hs_provincial": us_hs_rows,
        "trade_partner_napcs": partner_rows,
        "lfs_hourly_wages": wage_rows,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    meta_path.write_text(
        json.dumps(
            {
                "fetched_at": payload["fetched_at"],
                "counts": {
                    "trade_us_hs_provincial": len(us_hs_rows),
                    "trade_partner_napcs": len(partner_rows),
                    "lfs_hourly_wages": len(wage_rows),
                },
                "max_dates": {
                    "trade_us_hs_provincial": max((r["ref_date"] for r in us_hs_rows), default=None),
                    "trade_partner_napcs": max((r["ref_date"] for r in partner_rows), default=None),
                    "lfs_hourly_wages": max((r["ref_date"] for r in wage_rows), default=None),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return payload


def fetch_world_bank_pink_sheet(force: bool = False) -> dict[str, Any]:
    """Dynamically resolve the latest World Bank CMO Monthly Excel URL and parse fertilizer/energy prices."""
    _ensure_dirs()
    out_path = MACRO_DIR / "world_bank_pink_sheet.json"
    meta_path = META_DIR / "world_bank_pink_sheet_meta.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text(encoding="utf-8"))

    target_cols = {
        "urea": ("Urea (Black Sea/E. Europe)", "USD/mt"),
        "dap": ("DAP (US Gulf)", "USD/mt"),
        "tsp": ("TSP", "USD/mt"),
        "potassium chloride": ("Potash (Potassium Chloride)", "USD/mt"),
        "phosphate rock": ("Phosphate Rock", "USD/mt"),
        "crude oil, wti": ("WTI Crude Oil", "USD/bbl"),
        "natural gas, us": ("Henry Hub Natural Gas", "USD/MMBtu"),
        "maize": ("US Maize (Export)", "USD/mt"),
        "soybeans": ("US Soybeans (Export)", "USD/mt"),
        "wheat, us srw": ("US SRW Wheat", "USD/mt"),
    }

    records: list[dict[str, Any]] = []
    resolved_url: str | None = None
    updated_label: str | None = None

    with httpx.Client(timeout=45.0, headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True) as client:
        html = client.get("https://www.worldbank.org/en/research/commodity-markets").text
        m = re.search(r"https://thedocs\.worldbank\.org/[^\"]+CMO-Historical-Data-Monthly\.xlsx", html)
        if not m:
            raise RuntimeError("Could not resolve active World Bank CMO-Historical-Data-Monthly.xlsx link")
        resolved_url = m.group(0)
        xlsx_bytes = client.get(resolved_url).content

    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=True, read_only=True)
    ws = wb["Monthly Prices"]
    col_map: dict[int, tuple[str, str]] = {}

    for idx, row in enumerate(ws.iter_rows(values_only=True)):
        if idx == 3:
            for c in row:
                if c and "updated" in str(c).lower():
                    updated_label = str(c).strip()
        elif idx == 4:
            for ci, cell in enumerate(row):
                if not cell:
                    continue
                cname = str(cell).strip().lower()
                for key, (clean_lbl, unit) in target_cols.items():
                    if cname == key or (key == "potassium chloride" and "potassium chloride" in cname):
                        col_map[ci] = (clean_lbl, unit)
        elif idx >= 6:
            period = str(row[0] or "").strip()
            if not re.match(r"^\d{4}M\d{2}$", period):
                continue
            yr, mo = int(period[:4]), int(period[5:7])
            if yr < 2010:
                continue
            ref_date = f"{yr:04d}-{mo:02d}-01"
            for ci, (clean_lbl, unit) in col_map.items():
                if ci >= len(row):
                    continue
                val = row[ci]
                if isinstance(val, (int, float)):
                    records.append(
                        {
                            "ref_date": ref_date,
                            "year": yr,
                            "month": mo,
                            "commodity": clean_lbl,
                            "unit": unit,
                            "price_usd": round(float(val), 4),
                        }
                    )
    wb.close()

    payload = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "source_url": resolved_url,
        "updated_label": updated_label,
        "row_count": len(records),
        "max_date": max((r["ref_date"] for r in records), default=None),
        "records": records,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    meta_path.write_text(
        json.dumps(
            {
                "source_id": "world_bank_fertilizer",
                "fetched_at": payload["fetched_at"],
                "source_url": resolved_url,
                "updated_label": updated_label,
                "max_date": payload["max_date"],
                "row_count": len(records),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return payload


def fetch_yahoo_futures(force: bool = False) -> dict[str, Any]:
    """Fetch optional CBOT/CME/NYMEX commodity futures via Yahoo Finance v8 JSON.

    CRITICAL UNIT FIX: Automatically inspects `meta.currency`. Whenever currency is `USX`
    (US cents, used by CBOT grains ZC=F/ZS=F/ZW=F and CME livestock LE=F/HE=F), divides
    raw quotes by 100.0 so all displayed prices are exact USD/bu or USD/lb (never 100x cents).
    """
    _ensure_dirs()
    out_path = MACRO_DIR / "market_futures.json"
    meta_path = META_DIR / "market_futures_meta.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    with httpx.Client(timeout=20.0, headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True) as client:
        for spec in FUTURES_CONTRACTS:
            sym = spec["symbol"]
            try:
                resp = client.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=1y&interval=1d")
                resp.raise_for_status()
                res = resp.json()["chart"]["result"][0]
                meta = res.get("meta") or {}
                raw_currency = str(meta.get("currency") or "USD").upper()
                divisor = 100.0 if raw_currency == "USX" else 1.0

                closes = [
                    c for c in ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close", [])
                    if isinstance(c, (int, float))
                ]
                raw_price = meta.get("regularMarketPrice")
                if raw_price is None and closes:
                    raw_price = closes[-1]
                if raw_price is None:
                    continue

                price_usd = float(raw_price) / divisor
                prev_close = float(meta.get("chartPreviousClose") or (closes[-2] if len(closes) >= 2 else raw_price)) / divisor
                price_1m = (float(closes[-22]) / divisor) if len(closes) >= 22 else prev_close
                price_1y = (float(closes[0]) / divisor) if closes else prev_close

                pct_1m = ((price_usd - price_1m) / price_1m * 100.0) if price_1m > 0 else 0.0
                pct_1y = ((price_usd - price_1y) / price_1y * 100.0) if price_1y > 0 else 0.0
                as_of_ts = meta.get("regularMarketTime")
                as_of_date = (
                    datetime.fromtimestamp(int(as_of_ts), tz=timezone.utc).strftime("%Y-%m-%d")
                    if as_of_ts
                    else datetime.now(timezone.utc).strftime("%Y-%m-%d")
                )

                rows.append(
                    {
                        "symbol": sym,
                        "name": spec["name"],
                        "contract_group": spec["group"],
                        "exchange": str(meta.get("exchangeName") or ""),
                        "raw_currency": raw_currency,
                        "unit_divisor_applied": divisor,
                        "unit": spec["display_unit"],
                        "price_usd": round(price_usd, 4),
                        "pct_change_1m": round(pct_1m, 2),
                        "pct_change_1y": round(pct_1y, 2),
                        "as_of_date": as_of_date,
                        "impact_note": spec["impact"],
                    }
                )
            except Exception:
                continue

    payload = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "row_count": len(rows),
        "records": rows,
    }
    if rows:
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        meta_path.write_text(
            json.dumps(
                {
                    "source_id": "market_futures",
                    "fetched_at": payload["fetched_at"],
                    "row_count": len(rows),
                    "max_date": max((r["as_of_date"] for r in rows), default=None),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return payload


def fetch_statcan_cimt(
    years_exp: tuple[int, ...] = (2023, 2024, 2025),
    years_imp: tuple[int, ...] = (2024, 2025),
    force: bool = False,
) -> dict[str, Any]:
    """Download & unzip StatCan CIMT 71-607-X2021004 Domestic Export (HS-8) & Import (HS-10) CSV archives."""
    _ensure_dirs()
    cimt_dir = RAW_DIR / "cimt"
    cimt_dir.mkdir(parents=True, exist_ok=True)
    fetched: list[str] = []

    with httpx.Client(timeout=240.0, headers=HEADERS, follow_redirects=True) as client:
        for kind, yrs in [("Dom_Exp", years_exp), ("Imp", years_imp)]:
            for yr in yrs:
                tdir = cimt_dir / f"{kind.lower()}_{yr}"
                existing = list(tdir.rglob("ODPFN*.csv")) if tdir.exists() else []
                if existing and not force:
                    continue
                url = f"https://www150.statcan.gc.ca/n1/pub/71-607-x/2021004/zip/CIMT-CICM_{kind}_{yr}.zip"
                resp = client.get(url)
                resp.raise_for_status()
                tdir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    zf.extractall(tdir)
                fetched.append(f"{kind}_{yr}")

    meta = {
        "source_id": "statcan_cimt_71_607",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "years_exp": list(years_exp),
        "years_imp": list(years_imp),
        "downloaded": fetched,
    }
    (META_DIR / "statcan_cimt_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def fetch_all_macro(force: bool = False, include_futures: bool = True, verbose: bool = True) -> dict[str, Any]:
    """Orchestrate all Phase 2 macro, trade, labour, CIMT, Pink Sheet, and optional futures fetches."""
    summary: dict[str, Any] = {}
    if verbose:
        print("[BoC] Fetching Bank of Canada Valet rates, 2Y/5Y/10Y yields, Term Premia & MPR CPI...", flush=True)
    boc = fetch_boc_rates(force=force)
    summary["boc_rates"] = boc.get("row_count", 0)
    summary["boc_term_premia"] = len(boc.get("term_premia_records", []))
    summary["boc_mpr_cpi"] = len(boc.get("mpr_cpi_records", []))

    if verbose:
        print("[StatCan WDS] Fetching 12-10-0099-01 (US HS trade), 12-10-0175-01 (partners), 14-10-0063-01 (LFS wages)...", flush=True)
    tw = fetch_statcan_trade_and_wages(force=force)
    summary["trade_us_hs_provincial"] = len(tw.get("trade_us_hs_provincial", []))
    summary["trade_partner_napcs"] = len(tw.get("trade_partner_napcs", []))
    summary["lfs_hourly_wages"] = len(tw.get("lfs_hourly_wages", []))

    try:
        if verbose:
            print("[StatCan CIMT] Ensuring 71-607-X2021004 bulk HS-8 export & HS-10 import archives...", flush=True)
        cimt_meta = fetch_statcan_cimt(force=False)
        summary["cimt_downloaded"] = cimt_meta.get("downloaded", [])
    except Exception as exc:
        summary["cimt_error"] = str(exc)

    try:
        if verbose:
            print("[World Bank] Resolving & downloading live CMO Pink Sheet...", flush=True)
        wb = fetch_world_bank_pink_sheet(force=force)
        summary["world_bank_fertilizer"] = wb.get("row_count", 0)
    except Exception as exc:
        summary["world_bank_error"] = str(exc)

    if include_futures:
        try:
            if verbose:
                print("[Markets] Fetching CBOT/CME/NYMEX futures (USX cents -> USD corrected)...", flush=True)
            fut = fetch_yahoo_futures(force=force)
            summary["market_futures"] = fut.get("row_count", 0)
        except Exception as exc:
            summary["market_futures_error"] = str(exc)

    return summary
