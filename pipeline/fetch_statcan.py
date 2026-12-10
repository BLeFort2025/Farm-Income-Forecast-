"""Statistics Canada Web Data Service (WDS) metadata monitor and bulk CSV downloader."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import httpx

from pipeline.config import META_DIR, RAW_DIR, STATCAN_TABLES, STATCAN_WDS_BASE

HEADERS = {
    "User-Agent": "OFA-Canadian-Farm-Income-Explorer/1.0 (https://ofa.on.ca)",
    "Accept": "application/json",
}


def fetch_live_statcan_metadata(product_ids: list[int] | None = None) -> dict[int, dict[str, Any]]:
    """Query StatCan WDS getCubeMetadata in a single fast batch call (<2s)."""
    pids = product_ids or [t["product_id"] for t in STATCAN_TABLES]
    payload = [{"productId": pid} for pid in pids]
    with httpx.Client(timeout=45.0, headers=HEADERS, follow_redirects=True) as client:
        resp = client.post(f"{STATCAN_WDS_BASE}/getCubeMetadata", json=payload)
        resp.raise_for_status()
        items = resp.json()

    result: dict[int, dict[str, Any]] = {}
    for item in items:
        obj = item.get("object")
        if not obj or "productId" not in obj:
            continue
        pid = int(obj["productId"])
        result[pid] = obj
    return result


def save_cube_metadata(pid: int, meta: dict[str, Any]) -> Path:
    META_DIR.mkdir(parents=True, exist_ok=True)
    path = META_DIR / f"{pid}_meta.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def load_cached_metadata(pid: int) -> dict[str, Any] | None:
    path = META_DIR / f"{pid}_meta.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def download_statcan_csv(pid: int, force: bool = False) -> Path:
    """Download and extract a StatCan full table CSV zip into data/raw/{pid}.csv."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RAW_DIR / f"{pid}.csv"
    zip_path = RAW_DIR / f"{pid}.zip"

    if csv_path.exists() and not force:
        return csv_path

    with httpx.Client(timeout=180.0, headers=HEADERS, follow_redirects=True) as client:
        url_resp = client.get(f"{STATCAN_WDS_BASE}/getFullTableDownloadCSV/{pid}/en")
        url_resp.raise_for_status()
        body = url_resp.json()
        if body.get("status") != "SUCCESS" or not body.get("object"):
            raise RuntimeError(f"StatCan CSV download URL failed for {pid}: {body}")
        download_url = body["object"]

        with client.stream("GET", download_url) as stream:
            stream.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in stream.iter_bytes(chunk_size=1024 * 256):
                    f.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        data_members = [
            name for name in zf.namelist()
            if name.lower().endswith(".csv") and "metadata" not in name.lower()
        ]
        if not data_members:
            raise RuntimeError(f"No data CSV found inside {zip_path}: {zf.namelist()}")
        with zf.open(data_members[0]) as src, open(csv_path, "wb") as dst:
            while True:
                buf = src.read(1024 * 512)
                if not buf:
                    break
                dst.write(buf)

    # Remove zip archive once CSV is cleanly extracted to keep disk tidy
    zip_path.unlink(missing_ok=True)
    return csv_path


def extract_dimension_hierarchy(meta: dict[str, Any], dim_index: int = -1) -> list[dict[str, Any]]:
    """Return member hierarchy (id, parent_id, name, depth, is_leaf) for a cube dimension."""
    dims = meta.get("dimension", [])
    if not dims:
        return []
    dim = dims[dim_index]
    members = dim.get("member", [])
    parent_ids = {m.get("parentMemberId") for m in members if m.get("parentMemberId") is not None}
    by_id = {m["memberId"]: m for m in members}

    def get_depth(mid: int) -> int:
        depth = 0
        curr = by_id.get(mid)
        seen: set[int] = set()
        while curr and curr.get("parentMemberId") is not None and curr["parentMemberId"] not in seen:
            seen.add(curr["memberId"])
            curr = by_id.get(curr["parentMemberId"])
            depth += 1
        return depth

    rows = []
    for idx, m in enumerate(members):
        mid = m["memberId"]
        rows.append(
            {
                "member_id": mid,
                "parent_member_id": m.get("parentMemberId"),
                "member_name": m["memberNameEn"],
                "depth": get_depth(mid),
                "is_leaf": mid not in parent_ids,
                "sort_order": idx,
            }
        )
    return rows
