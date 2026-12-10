# Multi-stage Docker image for Canadian Farm Income Explorer (React 18 + FastAPI + DuckDB)
# Compatible with Render, Hugging Face Spaces (Docker SDK, port 7860), Railway, and Fly.io.

# --- Stage 1: Build React + TypeScript + Vite + Tailwind production bundle ---
FROM node:20-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- Stage 2: Lean Python 3.13 runtime serving FastAPI + compiled React SPA ---
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# Create non-root user (UID 1000 required by Hugging Face Spaces Docker)
RUN useradd -m -u 1000 appuser

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend, pipeline, lightweight GeoJSON maps & tariff seed files, and built frontend
COPY backend/ ./backend/
COPY pipeline/ ./pipeline/
COPY data/geo/ ./data/geo/
COPY data/seed/ ./data/seed/
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

# Ensure /app/data is writable by appuser so startup can auto-download FARM_INCOME_DB_URL
RUN mkdir -p /app/data/raw && chown -R appuser:appuser /app

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '7860'); urllib.request.urlopen(f'http://127.0.0.1:{p}/api/health', timeout=5)"

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
