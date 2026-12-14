"""Canadian Farm Income Explorer — FastAPI application entry point."""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.db import close_shared_db, ensure_database_ready
from backend.routers import (
    export_forecast,
    farm_types_families,
    forecast,
    geography,
    meta_sync,
    overview,
    revenues_expenses,
    sector_lens,
)
from pipeline.config import DB_PATH


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ready = ensure_database_ready(DB_PATH)
    if ready and os.environ.get("PREWARM_FORECAST_BASELINE", "true").strip().lower() not in ("0", "false", "no"):
        def _warm() -> None:
            try:
                forecast.get_cached_baseline()
            except Exception:
                pass
        threading.Thread(target=_warm, daemon=True, name="forecast-prewarm").start()
    yield
    close_shared_db()


app = FastAPI(
    title="Canadian Farm Income Explorer API",
    description="Empirical Statistics Canada & OMAFA farm income breakdowns for Canada and Ontario (OFA).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

_cors_origins_env = os.environ.get("CORS_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _cors_origins_env.split(",") if o.strip()] if _cors_origins_env != "*" else ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=(_cors_origins != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(meta_sync.router)
app.include_router(overview.router)
app.include_router(revenues_expenses.router)
app.include_router(farm_types_families.router)
app.include_router(geography.router)
app.include_router(sector_lens.router)
app.include_router(forecast.router)
app.include_router(export_forecast.router)


@app.get("/api/health")
def health() -> JSONResponse:
    ready = DB_PATH.exists() and DB_PATH.stat().st_size > 1_000_000
    payload: dict[str, Any] = {
        "status": "ok" if ready else "db_missing",
        "db_ready": ready,
        "db_size_mb": round(DB_PATH.stat().st_size / (1024 * 1024), 2) if ready else 0.0,
    }
    return JSONResponse(content=payload, status_code=200 if ready else 503)


# Serve built React static bundle if present (production single-process mode)
DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="frontend")
