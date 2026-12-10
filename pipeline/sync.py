"""CLI and programmatic orchestrator for checking updates and syncing StatCan + OMAFA data."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from typing import Any

import duckdb

from pipeline.build_db import build_database
from pipeline.config import DB_PATH, STATCAN_TABLES
from pipeline.fetch_geo import fetch_all_boundaries
from pipeline.fetch_macro import fetch_all_macro
from pipeline.fetch_omafa import (
    download_omafa_brm_benchmarks,
    download_omafa_corn_budget,
    download_omafa_livestock_budgets,
    download_omafa_xlsx,
    fetch_omafa_corn_budget_metadata,
    fetch_omafa_metadata,
)
from pipeline.fetch_statcan import (
    download_statcan_csv,
    fetch_live_statcan_metadata,
    save_cube_metadata,
)


def read_local_manifest() -> dict[str, dict[str, Any]]:
    if not DB_PATH.exists():
        return {}
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        rows = con.execute("SELECT * FROM etl_manifest").fetchall()
        cols = [d[0] for d in con.description]
        return {dict(zip(cols, r))["source_id"]: dict(zip(cols, r)) for r in rows}
    except Exception:
        return {}
    finally:
        con.close()


def check_for_updates() -> dict[str, Any]:
    """Compare live StatCan WDS & Ontario CKAN release timestamps against local DuckDB manifest."""
    local = read_local_manifest()
    live_statcan = fetch_live_statcan_metadata()
    try:
        live_omafa = fetch_omafa_metadata()
    except Exception as exc:
        live_omafa = {"error": str(exc)}

    items: list[dict[str, Any]] = []
    updates_available: list[dict[str, Any]] = []

    for t in STATCAN_TABLES:
        sid = t["source_id"]
        pid = t["product_id"]
        remote = live_statcan.get(pid, {})
        loc = local.get(sid, {})
        remote_rel = remote.get("releaseTime")
        local_rel = loc.get("remote_release_time")
        remote_end = remote.get("cubeEndDate")
        local_end = loc.get("cube_end_date")

        needs_update = (
            not loc
            or (remote_rel and local_rel != remote_rel)
            or (remote_end and local_end != remote_end)
        )
        entry = {
            "source_id": sid,
            "provider": "Statistics Canada",
            "table_number": t["table_number"],
            "label": t["label"],
            "frequency": t["frequency"],
            "category": t["category"],
            "local_release_time": local_rel,
            "remote_release_time": remote_rel,
            "local_end_date": local_end,
            "remote_end_date": remote_end,
            "synced_at": loc.get("synced_at"),
            "row_count": loc.get("row_count", 0),
            "needs_update": bool(needs_update),
        }
        items.append(entry)
        if needs_update:
            updates_available.append(entry)

    # Check OMAFA CKAN dataset
    omafa_loc = local.get("omafa_county_fcr", {})
    omafa_remote_mod = live_omafa.get("last_modified") if isinstance(live_omafa, dict) else None
    omafa_needs = not omafa_loc or (omafa_remote_mod and omafa_loc.get("remote_release_time") != omafa_remote_mod)
    omafa_entry = {
        "source_id": "omafa_county_fcr",
        "provider": "Ontario Data Catalogue (OMAFA)",
        "table_number": "OMAFA-FCR-COUNTY",
        "label": "Ontario farm cash receipts by county and commodity",
        "frequency": "Annual",
        "category": "Sub-Provincial Ontario",
        "local_release_time": omafa_loc.get("remote_release_time"),
        "remote_release_time": omafa_remote_mod,
        "local_end_date": omafa_loc.get("cube_end_date"),
        "remote_end_date": "2025-01-01",
        "synced_at": omafa_loc.get("synced_at"),
        "row_count": omafa_loc.get("row_count", 0),
        "needs_update": bool(omafa_needs),
    }
    items.append(omafa_entry)
    if omafa_needs:
        updates_available.append(omafa_entry)

    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "total_sources": len(items),
        "updates_count": len(updates_available),
        "up_to_date": len(updates_available) == 0,
        "updates_available": updates_available,
        "sources": items,
    }


def run_sync(force: bool = False, include_geo: bool = True, verbose: bool = True) -> dict[str, Any]:
    """Incrementally fetch outdated sources (or all if force=True) and rebuild DuckDB."""
    status = check_for_updates()
    live_meta = fetch_live_statcan_metadata()
    needs_ids = {u["source_id"] for u in status["updates_available"]}

    downloaded: list[str] = []
    for t in STATCAN_TABLES:
        sid = t["source_id"]
        pid = t["product_id"]
        if pid in live_meta:
            save_cube_metadata(pid, live_meta[pid])
        if force or sid in needs_ids:
            if verbose:
                print(f"[StatCan] Downloading {t['table_number']} ({t['label']})...", flush=True)
            download_statcan_csv(pid, force=True)
            downloaded.append(sid)

    omafa_meta = fetch_omafa_metadata()
    if force or "omafa_county_fcr" in needs_ids:
        if verbose:
            print("[OMAFA] Downloading Ontario county farm cash receipts workbook...", flush=True)
        download_omafa_xlsx(meta=omafa_meta, force=True)
        downloaded.append("omafa_county_fcr")

    corn_meta = fetch_omafa_corn_budget_metadata()
    if force or not (DB_PATH.parent / "raw" / "omafa_corn_budget.xlsx").exists():
        if verbose:
            print("[OMAFA] Downloading Ontario Grain Corn enterprise budget workbook...", flush=True)
        download_omafa_corn_budget(meta=corn_meta, force=True)
        downloaded.append("omafa_corn_budget")

    if force or not (DB_PATH.parent / "raw" / "meta" / "omafa_brm_meta.json").exists():
        if verbose:
            print("[OMAFA] Downloading 15 Ontario BRM sub-commodity financial benchmark workbooks...", flush=True)
        download_omafa_brm_benchmarks(force=force)
        downloaded.append("omafa_brm_benchmarks")

    if force or not (DB_PATH.parent / "raw" / "omafa_calf_finish.xlsx").exists():
        if verbose:
            print("[OMAFA] Downloading Ontario Beef & Sheep livestock enterprise calculators...", flush=True)
        download_omafa_livestock_budgets(force=force)
        downloaded.append("omafa_livestock_budgets")

    if verbose:
        print("[Macro] Syncing Bank of Canada rates, StatCan trade/wages, World Bank & futures...", flush=True)
    fetch_all_macro(force=True, include_futures=True, verbose=verbose)
    downloaded.append("phase2_macro_trade_futures")

    if include_geo:
        if verbose:
            print("[Geo] Ensuring Statistics Canada 2021 Cartographic Boundary GeoJSON layers...", flush=True)
        fetch_all_boundaries(force=force)

    if verbose:
        print("[DuckDB] Rebuilding analytical database...", flush=True)
    counts = build_database(omafa_meta=omafa_meta)
    if verbose:
        print("[Done] Built farm_income.duckdb:", json.dumps(counts, indent=2), flush=True)

    return {
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "downloaded_sources": downloaded,
        "row_counts": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Canadian Farm Income Explorer Data Sync")
    parser.add_argument("--check", action="store_true", help="Check if StatCan/OMAFA have newer releases")
    parser.add_argument("--update", action="store_true", help="Download outdated sources and rebuild DuckDB")
    parser.add_argument("--force", action="store_true", help="Force re-download of all sources and rebuild")
    parser.add_argument("--build-only", action="store_true", help="Fetch missing GeoJSON only and rebuild DuckDB from local raw cache")
    parser.add_argument("--macro", action="store_true", help="Refresh Phase 2 BoC rates, StatCan trade/wages, OMAFA livestock, Pink Sheet & futures and rebuild DuckDB")
    parser.add_argument("--skip-geo", action="store_true", help="Skip boundary GeoJSON downloads")
    args = parser.parse_args()

    if args.check:
        res = check_for_updates()
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["up_to_date"] else 2)
    elif args.macro:
        print("[OMAFA] Downloading Ontario Beef & Sheep enterprise calculators...", flush=True)
        download_omafa_livestock_budgets(force=True)
        macro_res = fetch_all_macro(force=True, include_futures=True, verbose=True)
        print("[Macro] Fetched:", json.dumps(macro_res, indent=2), flush=True)
        print("[DuckDB] Rebuilding analytical database with Phase 2 tables...", flush=True)
        counts = build_database()
        print(json.dumps(counts, indent=2))
    elif args.build_only:
        if not args.skip_geo:
            print("[Geo] Ensuring Statistics Canada 2021 Cartographic Boundary GeoJSON layers...", flush=True)
            fetch_all_boundaries(force=False)
        print("[DuckDB] Rebuilding analytical database from cached raw files...", flush=True)
        counts = build_database()
        print(json.dumps(counts, indent=2))
    elif args.update or args.force:
        res = run_sync(force=args.force, include_geo=not args.skip_geo, verbose=True)
        print(json.dumps(res, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
