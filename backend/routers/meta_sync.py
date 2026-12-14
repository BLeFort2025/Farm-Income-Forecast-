"""Metadata, data freshness, live update detection, and background sync endpoints."""

from __future__ import annotations

import hmac
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Query

from backend.db import close_shared_db, query_dicts, query_one
from backend.routers.sector_lens import SECTOR_PROFILES
from pipeline.sync import check_for_updates, run_sync

router = APIRouter(prefix="/api", tags=["meta-sync"])


def _web_sync_enabled() -> bool:
    """Guard heavy ETL sync/force-check endpoints off by default on Render cloud containers (512 MB RAM)."""
    explicit = os.environ.get("ALLOW_WEB_SYNC")
    if explicit is not None:
        return explicit.strip().lower() in ("1", "true", "yes", "on")
    # Default read-only on Render unless explicitly enabled
    if os.environ.get("RENDER") or os.environ.get("RENDER_SERVICE_ID"):
        return False
    return True


def _authorize_sync_request(x_sync_key: str | None) -> None:
    if not _web_sync_enabled():
        raise HTTPException(
            status_code=403,
            detail="Web sync is disabled in this read-only deployment (set ALLOW_WEB_SYNC=true on local/admin hosts).",
        )
    expected = os.environ.get("SYNC_API_KEY", "").strip()
    if expected:
        if not x_sync_key or not hmac.compare_digest(x_sync_key.strip(), expected):
            raise HTTPException(status_code=401, detail="Missing or invalid X-Sync-Key header.")

_UPDATE_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_SYNC_LOCK = threading.Lock()
_SYNC_STATE: dict[str, Any] = {
    "running": False,
    "started_at": None,
    "finished_at": None,
    "last_result": None,
    "error": None,
}


@router.get("/meta")
def get_meta() -> dict[str, Any]:
    geos = query_dicts(
        """
        SELECT geo_code, geo_name, short_name, pr_uid, region
        FROM dim_geo
        WHERE geo_code NOT IN ('ATL', 'PRA')
        ORDER BY sort_order
        """
    )

    def year_range(table: str) -> list[int]:
        row = query_one(f"SELECT MIN(year) AS min_y, MAX(year) AS max_y FROM {table}")
        return [int(row["min_y"]), int(row["max_y"])] if row and row["min_y"] is not None else [2015, 2025]

    cpi_row = query_one("SELECT MAX(base_year) AS base_year FROM cpi_annual")
    q_row = query_one("SELECT MAX(ref_date) AS max_ref FROM cash_receipts_quarterly")
    fppi_row = query_one("SELECT MAX(ref_date) AS max_ref FROM fppi_monthly")
    fipi_row = query_one("SELECT MAX(ref_date) AS max_ref FROM fipi_quarterly")
    manifest = query_dicts("SELECT * FROM etl_manifest ORDER BY category, table_number")

    nfi_range = year_range("net_farm_income")
    return {
        "geos": geos,
        "years": {
            "net_farm_income": nfi_range,
            "cash_receipts": year_range("cash_receipts_annual"),
            "expenses": year_range("operating_expenses"),
            "value_added": year_range("value_added"),
            "farm_types": year_range("farm_type_financials"),
            "balance_sheet": year_range("balance_sheet"),
            "farm_families": year_range("farm_family_income"),
            "omafa_county": year_range("omafa_ontario_county_fcr"),
        },
        "latest_year": nfi_range[1],
        "cpi_base_year": int(cpi_row["base_year"]) if cpi_row and cpi_row["base_year"] else 2025,
        "latest_quarterly_receipts": q_row["max_ref"] if q_row else None,
        "latest_fppi": fppi_row["max_ref"] if fppi_row else None,
        "latest_fipi": fipi_row["max_ref"] if fipi_row else None,
        "sectors": SECTOR_PROFILES,
        "manifest": manifest,
        "web_sync_enabled": _web_sync_enabled(),
    }


@router.get("/updates/check")
def check_updates(
    force: bool = Query(False),
    x_sync_key: str | None = Header(default=None),
) -> dict[str, Any]:
    now = time.time()
    sync_allowed = _web_sync_enabled()
    allow_force = False
    if force:
        if sync_allowed:
            expected = os.environ.get("SYNC_API_KEY", "").strip()
            allow_force = (not expected) or (bool(x_sync_key) and hmac.compare_digest(x_sync_key.strip(), expected))
        else:
            # In read-only cloud deployments, ignore unauthenticated cache-busting force=true requests
            allow_force = False
    if not allow_force and _UPDATE_CACHE["data"] is not None and (now - _UPDATE_CACHE["ts"]) < 300:
        return {**_UPDATE_CACHE["data"], "web_sync_enabled": sync_allowed}
    data = check_for_updates()
    _UPDATE_CACHE["ts"] = now
    _UPDATE_CACHE["data"] = data
    return {**data, "web_sync_enabled": sync_allowed}


def _run_sync_worker(force: bool) -> None:
    try:
        close_shared_db()
        res = run_sync(force=force, include_geo=False, verbose=False)
        _SYNC_STATE["last_result"] = res
        _SYNC_STATE["error"] = None
        _UPDATE_CACHE["ts"] = 0.0
        _UPDATE_CACHE["data"] = None
    except Exception as exc:
        _SYNC_STATE["error"] = str(exc)
    finally:
        _SYNC_STATE["finished_at"] = datetime.now(timezone.utc).isoformat()
        _SYNC_STATE["running"] = False


@router.post("/updates/sync")
def trigger_sync(
    background_tasks: BackgroundTasks,
    force: bool = Query(False),
    x_sync_key: str | None = Header(default=None),
) -> dict[str, Any]:
    _authorize_sync_request(x_sync_key)
    with _SYNC_LOCK:
        if _SYNC_STATE["running"]:
            return {"status": "already_running", "state": _SYNC_STATE}
        _SYNC_STATE["running"] = True
        _SYNC_STATE["started_at"] = datetime.now(timezone.utc).isoformat()
        _SYNC_STATE["finished_at"] = None
        _SYNC_STATE["error"] = None
    background_tasks.add_task(_run_sync_worker, force)
    return {"status": "started", "state": _SYNC_STATE}


@router.get("/updates/status")
def sync_status() -> dict[str, Any]:
    return _SYNC_STATE
