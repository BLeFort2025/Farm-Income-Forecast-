"""Thread-safe DuckDB read connection manager & GitHub Releases auto-bootstrapper."""

from __future__ import annotations

import gzip
import logging
import os
import shutil
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import duckdb
import httpx

from pipeline.config import DB_PATH

logger = logging.getLogger(__name__)
_BOOTSTRAP_LOCK = threading.Lock()


def ensure_database_ready(db_path: Path = DB_PATH) -> bool:
    """Ensure local DuckDB database exists; if missing, auto-download from FARM_INCOME_DB_URL.

    Supports both gzip-compressed GitHub Release assets (`*.duckdb.gz`) and raw `.duckdb` URLs,
    following redirects automatically (including GitHub Releases CDN) with optional `GITHUB_TOKEN`
    auth for private repositories.
    """
    if db_path.exists() and db_path.stat().st_size > 1_000_000:
        return True

    with _BOOTSTRAP_LOCK:
        if db_path.exists() and db_path.stat().st_size > 1_000_000:
            return True

        db_url = os.environ.get("FARM_INCOME_DB_URL", "").strip()
        if not db_url:
            logger.warning(
                "DuckDB file missing at %s and FARM_INCOME_DB_URL is not set. "
                "Set FARM_INCOME_DB_URL to your GitHub Release asset URL (e.g. farm_income.duckdb.gz).",
                db_path,
            )
            return False

        db_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_download = db_path.with_suffix(".download.tmp")
        tmp_db = db_path.with_suffix(".duckdb.tmp")
        headers: dict[str, str] = {"User-Agent": "canadian-farm-income-explorer/1.0"}
        gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
        if gh_token:
            headers["Authorization"] = f"Bearer {gh_token}"

        logger.info("Downloading DuckDB database from %s ...", db_url)
        try:
            with httpx.stream("GET", db_url, headers=headers, follow_redirects=True, timeout=300.0) as resp:
                resp.raise_for_status()
                with open(tmp_download, "wb") as f_out:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        f_out.write(chunk)

            # Auto-detect gzip by magic bytes (1f 8b) or .gz suffix
            with open(tmp_download, "rb") as f_check:
                magic = f_check.read(2)
            is_gzip = magic == b"\x1f\x8b" or db_url.lower().endswith(".gz")

            if is_gzip:
                logger.info("Decompressing gzip DuckDB archive into %s ...", tmp_db)
                with gzip.open(tmp_download, "rb") as f_in, open(tmp_db, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
                tmp_download.unlink(missing_ok=True)
            else:
                tmp_download.replace(tmp_db)

            # Verify valid DuckDB database before atomic swap
            con = duckdb.connect(str(tmp_db), read_only=True)
            try:
                cnt = con.execute("SELECT COUNT(*) FROM net_farm_income").fetchone()[0]
                if not cnt or cnt <= 0:
                    raise RuntimeError("Downloaded DuckDB database failed integrity check (empty net_farm_income).")
            finally:
                con.close()

            tmp_db.replace(db_path)
            logger.info(
                "DuckDB database ready at %s (%.1f MB).",
                db_path,
                db_path.stat().st_size / (1024 * 1024),
            )
            return True
        except Exception:
            tmp_download.unlink(missing_ok=True)
            tmp_db.unlink(missing_ok=True)
            logger.exception("Failed to bootstrap DuckDB database from %s", db_url)
            raise


@contextmanager
def get_db() -> Iterator[duckdb.DuckDBPyConnection]:
    """Open a fast read-only DuckDB connection per request (allows concurrent reads & clean swaps)."""
    if not DB_PATH.exists():
        ensure_database_ready(DB_PATH)
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        yield con
    finally:
        con.close()


def query_dicts(sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
    with get_db() as con:
        cur = con.execute(sql, params or [])
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def query_one(sql: str, params: list[Any] | None = None) -> dict[str, Any] | None:
    rows = query_dicts(sql, params)
    return rows[0] if rows else None
