r"""Package a compacted gzip archive of data/farm_income.duckdb for GitHub Releases.

Usage:
    .\.venv\Scripts\python.exe scripts\build_release_db.py

Creates:
    release_artifacts/farm_income.duckdb.gz
    release_artifacts/farm_income.duckdb.gz.sha256
"""

from __future__ import annotations

import gzip
import hashlib
import shutil
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
SRC_DB = ROOT / "data" / "farm_income.duckdb"
OUT_DIR = ROOT / "release_artifacts"
COMPACT_DB = OUT_DIR / "farm_income.compact.duckdb"
OUT_GZ = OUT_DIR / "farm_income.duckdb.gz"
OUT_SHA = OUT_DIR / "farm_income.duckdb.gz.sha256"


def main() -> None:
    if not SRC_DB.exists():
        raise FileNotFoundError(f"Source database not found: {SRC_DB}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    COMPACT_DB.unlink(missing_ok=True)

    # Create a clean, compacted DuckDB copy (reclaims free pages & optimizes row groups)
    con = duckdb.connect()
    try:
        con.execute(f"ATTACH '{SRC_DB.as_posix()}' AS src (READ_ONLY)")
        con.execute(f"ATTACH '{COMPACT_DB.as_posix()}' AS dst")
        con.execute("COPY FROM DATABASE src TO dst")
        con.execute("CHECKPOINT dst")
    finally:
        con.close()

    # Compress with gzip (streaming 1 MB chunks) and compute SHA-256
    h = hashlib.sha256()
    with open(COMPACT_DB, "rb") as f_in, gzip.open(OUT_GZ, "wb", compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out, length=1024 * 1024)

    with open(OUT_GZ, "rb") as f_gz:
        while chunk := f_gz.read(1024 * 1024):
            h.update(chunk)

    digest = h.hexdigest()
    OUT_SHA.write_text(f"{digest}  {OUT_GZ.name}\n", encoding="utf-8")

    src_mb = SRC_DB.stat().st_size / (1024 * 1024)
    cmp_mb = COMPACT_DB.stat().st_size / (1024 * 1024)
    gz_mb = OUT_GZ.stat().st_size / (1024 * 1024)
    COMPACT_DB.unlink(missing_ok=True)

    print(f"Source DB:     {src_mb:.2f} MB ({SRC_DB})")
    print(f"Compacted DB:  {cmp_mb:.2f} MB")
    print(f"Release GZ:    {gz_mb:.2f} MB ({OUT_GZ})")
    print(f"SHA-256:       {digest}")


if __name__ == "__main__":
    main()
