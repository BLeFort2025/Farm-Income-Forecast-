"""Ontario Data Catalogue (OMAFA) metadata monitor and Excel downloaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from pipeline.config import (
    META_DIR,
    OMAFA_CKAN_API,
    OMAFA_FINANCIAL_ANALYSIS_API,
    RAW_DIR,
)

HEADERS = {
    "User-Agent": "OFA-Canadian-Farm-Income-Explorer/1.0 (https://ofa.on.ca)",
    "Accept": "application/json",
}


def fetch_omafa_metadata() -> dict[str, Any]:
    """Fetch live CKAN metadata for OMAFA Ontario farm cash receipts by county & commodity."""
    with httpx.Client(timeout=30.0, headers=HEADERS, follow_redirects=True) as client:
        resp = client.get(OMAFA_CKAN_API)
        resp.raise_for_status()
        pkg = resp.json()["result"]

    resources = pkg.get("resources", [])
    selected = None
    for res in resources:
        fmt = (res.get("format") or "").upper()
        name = (res.get("name") or "").lower()
        url = (res.get("url") or "").lower()
        if ("XLS" in fmt or url.endswith(".xlsx")) and "french" not in name and "français" not in name and "_fr" not in url:
            selected = res
            break
    if not selected and resources:
        selected = resources[0]

    return {
        "source_id": "omafa_county_fcr",
        "title": pkg.get("title", "Ontario farm cash receipts by county and commodity"),
        "metadata_modified": pkg.get("metadata_modified"),
        "resource_id": selected.get("id") if selected else None,
        "resource_name": selected.get("name") if selected else None,
        "last_modified": (selected.get("last_modified") or pkg.get("metadata_modified")) if selected else None,
        "url": selected.get("url") if selected else None,
        "format": selected.get("format") if selected else None,
    }


def download_omafa_xlsx(meta: dict[str, Any] | None = None, force: bool = False) -> tuple[Path, dict[str, Any]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    xlsx_path = RAW_DIR / "omafa_county_fcr.xlsx"
    meta_path = META_DIR / "omafa_county_fcr_meta.json"

    if meta is None:
        meta = fetch_omafa_metadata()

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if xlsx_path.exists() and not force:
        return xlsx_path, meta

    url = meta.get("url")
    if not url:
        raise RuntimeError("No downloadable resource URL found for OMAFA county FCR dataset.")

    with httpx.Client(timeout=120.0, headers=HEADERS, follow_redirects=True) as client:
        with client.stream("GET", url) as stream:
            stream.raise_for_status()
            with open(xlsx_path, "wb") as f:
                for chunk in stream.iter_bytes(chunk_size=1024 * 128):
                    f.write(chunk)

    return xlsx_path, meta


def fetch_omafa_corn_budget_metadata() -> dict[str, Any]:
    """Fetch live CKAN metadata for OMAFA Grain Corn Enterprise Budget (corn2.xlsx)."""
    with httpx.Client(timeout=30.0, headers=HEADERS, follow_redirects=True) as client:
        resp = client.get(OMAFA_FINANCIAL_ANALYSIS_API)
        resp.raise_for_status()
        pkg = resp.json()["result"]

    selected = None
    for res in pkg.get("resources", []):
        nm = (res.get("name") or "").lower()
        url = (res.get("url") or "").lower()
        if "grain corn" in nm or url.endswith("corn2.xlsx"):
            selected = res
            break

    return {
        "source_id": "omafa_corn_budget",
        "title": selected.get("name", "Grain Corn-Conventional Enterprise Budget Tool") if selected else "OMAFA Grain Corn Budget",
        "last_modified": (selected.get("last_modified") or pkg.get("metadata_modified")) if selected else None,
        "url": selected.get("url") if selected else None,
    }


def download_omafa_corn_budget(
    meta: dict[str, Any] | None = None, force: bool = False
) -> tuple[Path | None, dict[str, Any]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    xlsx_path = RAW_DIR / "omafa_corn_budget.xlsx"
    meta_path = META_DIR / "omafa_corn_budget_meta.json"

    if meta is None:
        meta = fetch_omafa_corn_budget_metadata()
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    url = meta.get("url")
    if not url:
        return None, meta
    if xlsx_path.exists() and not force:
        return xlsx_path, meta

    with httpx.Client(timeout=60.0, headers=HEADERS, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        xlsx_path.write_bytes(resp.content)
    return xlsx_path, meta


OMAFA_BRM_BENCHMARK_SLUGS: dict[str, tuple[str, str]] = {
    # resource name keyword -> (clean sub-commodity label, matching ATDP farm_type)
    "field crops": ("Field Crops (>200 ac, Corn/Soy/Wheat)", "Oilseed & Grain"),
    "apple": ("Apples", "Fruit & Tree Nuts"),
    "grapes": ("Grapes", "Fruit & Tree Nuts"),
    "tender fruit": ("Tender Fruit", "Fruit & Tree Nuts"),
    "field vegetable": ("Field Vegetables", "Vegetables & Melons"),
    "greenhouse tomato": ("Greenhouse Tomatoes", "Greenhouse & Nursery"),
    "greenhouse pepper": ("Greenhouse Peppers", "Greenhouse & Nursery"),
    "greenhouse cucumber": ("Greenhouse Cucumbers", "Greenhouse & Nursery"),
    "greenhouse flower": ("Greenhouse Flowers", "Greenhouse & Nursery"),
    "beef cow calf": ("Beef Cow-Calf", "Beef Cattle & Feedlots"),
    "beef feedlot": ("Beef Feedlot", "Beef Cattle & Feedlots"),
    "swine farrow to finish": ("Swine Farrow-to-Finish", "Hogs & Pigs"),
    "swine finish": ("Swine Finishing", "Hogs & Pigs"),
    "dairy goat": ("Dairy Goat", "Dairy"),
    "sheep": ("Sheep", "Other Livestock"),
}


def download_omafa_brm_benchmarks(force: bool = False) -> list[dict[str, Any]]:
    """Download all 15 official OMAFA Ontario Farm Financial Analysis benchmark workbooks."""
    brm_dir = RAW_DIR / "omafa_brm"
    brm_dir.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=45.0, headers=HEADERS, follow_redirects=True) as client:
        pkg = client.get(OMAFA_FINANCIAL_ANALYSIS_API).json()["result"]
        downloaded: list[dict[str, Any]] = []
        for res in pkg.get("resources", []):
            rname = (res.get("name") or "").strip().lower()
            if rname not in OMAFA_BRM_BENCHMARK_SLUGS:
                continue
            label, farm_type = OMAFA_BRM_BENCHMARK_SLUGS[rname]
            slug = rname.replace(" ", "_")
            out_path = brm_dir / f"{slug}.xlsx"
            url = res.get("url")
            if url and (force or not out_path.exists()):
                resp = client.get(url)
                resp.raise_for_status()
                out_path.write_bytes(resp.content)
            downloaded.append(
                {
                    "slug": slug,
                    "label": label,
                    "farm_type": farm_type,
                    "path": str(out_path),
                    "last_modified": res.get("last_modified") or pkg.get("metadata_modified"),
                }
            )
    (META_DIR / "omafa_brm_meta.json").write_text(json.dumps(downloaded, indent=2), encoding="utf-8")
    return downloaded


def download_omafa_livestock_budgets(force: bool = False) -> list[dict[str, Any]]:
    """Download official OMAFA livestock enterprise calculators (Calf-to-Finish Beef & Accelerated Ewe Flock)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    targets = {
        "calf_finish.xlsx": ("omafa_beef_calf_finish", "Calf to Finish Beef Feedlot Calculator"),
        "acceleweflock.xlsx": ("omafa_sheep_ewe_flock", "Accelerated Ewe Flock Enterprise Budget"),
    }
    results: list[dict[str, Any]] = []
    with httpx.Client(timeout=45.0, headers=HEADERS, follow_redirects=True) as client:
        pkg = client.get(OMAFA_FINANCIAL_ANALYSIS_API).json()["result"]
        for res in pkg.get("resources", []):
            url = (res.get("url") or "").strip()
            low_url = url.lower()
            matched = None
            for fname, meta_pair in targets.items():
                if low_url.endswith(fname):
                    matched = (fname, meta_pair[0], meta_pair[1])
                    break
            if not matched:
                continue
            fname, slug, label = matched
            out_path = RAW_DIR / f"omafa_{fname}"
            if force or not out_path.exists():
                resp = client.get(url)
                resp.raise_for_status()
                out_path.write_bytes(resp.content)
            results.append(
                {
                    "slug": slug,
                    "label": label,
                    "filename": fname,
                    "path": str(out_path),
                    "last_modified": res.get("last_modified") or pkg.get("metadata_modified"),
                    "url": url,
                }
            )
    (META_DIR / "omafa_livestock_budgets_meta.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
