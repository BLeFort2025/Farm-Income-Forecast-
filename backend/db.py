"""Thread-safe shared DuckDB read-only connection manager & verified GitHub Releases auto-bootstrapper."""

from __future__ import annotations

import gzip
import hashlib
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
_CON_LOCK = threading.Lock()
_SHARED_CON: duckdb.DuckDBPyConnection | None = None
_SHARED_KEY: tuple[str, float, int] | None = None


def close_shared_db() -> None:
    """Close the shared read-only DuckDB handle cleanly (used on app shutdown & before ETL swap)."""
    global _SHARED_CON, _SHARED_KEY
    with _CON_LOCK:
        if _SHARED_CON is not None:
            try:
                _SHARED_CON.close()
            except Exception:
                pass
            _SHARED_CON = None
            _SHARED_KEY = None


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _resolve_expected_sha256(db_url: str, headers: dict[str, str]) -> str | None:
    """Read expected SHA-256 from FARM_INCOME_DB_SHA256 env var or optional sibling .sha256 asset."""
    env_hash = os.environ.get("FARM_INCOME_DB_SHA256", "").strip().lower()
    if env_hash:
        return env_hash.split()[0]
    try:
        resp = httpx.get(f"{db_url}.sha256", headers=headers, follow_redirects=True, timeout=15.0)
        if resp.status_code == 200 and resp.text.strip():
            token = resp.text.strip().split()[0].lower()
            if len(token) == 64 and all(c in "0123456789abcdef" for c in token):
                return token
    except Exception:
        pass
    return None


def ensure_database_ready(db_path: Path = DB_PATH) -> bool:
    """Ensure local DuckDB database exists; if missing, auto-download & verify from FARM_INCOME_DB_URL.

    Supports both gzip-compressed GitHub Release assets (`*.duckdb.gz`) and raw `.duckdb` URLs,
    verifying SHA-256 integrity whenever `FARM_INCOME_DB_SHA256` or a sibling `.sha256` file is published.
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

        expected_sha = _resolve_expected_sha256(db_url, headers)
        logger.info("Downloading DuckDB database from %s ...", db_url)
        try:
            with httpx.stream("GET", db_url, headers=headers, follow_redirects=True, timeout=300.0) as resp:
                resp.raise_for_status()
                with open(tmp_download, "wb") as f_out:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        f_out.write(chunk)

            if expected_sha:
                actual_sha = _compute_sha256(tmp_download)
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"Downloaded DuckDB archive failed SHA-256 integrity check: "
                        f"expected {expected_sha}, got {actual_sha}."
                    )
                logger.info("Verified SHA-256 checksum for downloaded DuckDB archive (%s...).", actual_sha[:12])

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
                os.replace(tmp_download, tmp_db)

            # Verify valid DuckDB database before atomic swap
            con = duckdb.connect(str(tmp_db), read_only=True)
            try:
                cnt = con.execute("SELECT COUNT(*) FROM net_farm_income").fetchone()[0]
                if not cnt or cnt <= 0:
                    raise RuntimeError("Downloaded DuckDB database failed integrity check (empty net_farm_income).")
            finally:
                con.close()

            close_shared_db()
            os.replace(tmp_db, db_path)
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


def _get_shared_connection() -> duckdb.DuckDBPyConnection:
    global _SHARED_CON, _SHARED_KEY
    if not DB_PATH.exists():
        ensure_database_ready(DB_PATH)
    st = DB_PATH.stat()
    key = (str(DB_PATH.resolve()), st.st_mtime, st.st_size)
    with _CON_LOCK:
        if _SHARED_CON is not None and _SHARED_KEY == key:
            return _SHARED_CON
        if _SHARED_CON is not None:
            try:
                _SHARED_CON.close()
            except Exception:
                pass
        con = duckdb.connect(str(DB_PATH), read_only=True)
        # Bound memory and threads cleanly for Render Free Tier (512 MB RAM)
        mem_lim = os.environ.get("DUCKDB_MEMORY_LIMIT", "256MB").strip() or "256MB"
        threads = int(os.environ.get("DUCKDB_THREADS", "2"))
        con.execute(f"SET memory_limit='{mem_lim}'")
        con.execute(f"SET threads={max(1, min(threads, 8))}")
        _SHARED_CON = con
        _SHARED_KEY = key
        return _SHARED_CON


@contextmanager
def get_db() -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield an isolated per-request cursor from the shared read-only DuckDB handle."""
    shared = _get_shared_connection()
    cur = shared.cursor()
    try:
        yield cur
    finally:
        cur.close()


def query_dicts(sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
    with get_db() as con:
        cur = con.execute(sql, params or [])
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def query_one(sql: str, params: list[Any] | None = None) -> dict[str, Any] | None:
    rows = query_dicts(sql, params)
    return rows[0] if rows else None
