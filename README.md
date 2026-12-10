# Canadian Farm Income Explorer (OFA)

Interactive Canadian farm income analytics and real-time Phase 2 forecasting application styled to the **Ontario Federation of Agriculture (OFA) Brand Identity Guidelines (2025-26)**. Powered by verified Statistics Canada, Bank of Canada, and OMAFA datasets in DuckDB (`data/farm_income.duckdb`), FastAPI, React 18, TypeScript, Tailwind CSS, and Apache ECharts.

## Key Capabilities

- **10 Analytical Views:** Overview, Forecast & Shocks (with 1,000-path vectorized Monte Carlo & Ontario Enterprise Budget Stress-Tester), Drivers, Commodities, Expenses (dollar, % share, and indexed drill-downs), Farm Types (ATDP), Maps & Regions (48 Ontario counties + CARs), Farm Balance Sheet, Farm Families (Off-Farm vs. Farm Income), and Data Guide & CSV Export.
- **Empirical Calibration (Zero Heuristics):** Live StatCan WDS & CIMT (`71-607-X2021004`) trade shares, 2023 StatCan Detail SUT (`36-10-0478-01`) import shares, Bank of Canada Valet rates/term premia/MPR CPI, StatCan KLEMS productivity anchors, 2021 Census unpooled county Goat (`32-10-0373-01`) & Grape (`32-10-0315-01`) shares, and 18 Ontario per-acre/per-head enterprise budgets (live OMAFA `corn2.xlsx`, `calf_finish.xlsx`, `acceleweflock.xlsx`, Oct 2026 OMAFA Swine PDF, 2025 ODFAP Dairy, and OMAFA Pub 60).

## Local Quick Start

1. **Launch the app (FastAPI API + React UI):**
   ```powershell
   .\scripts\start.ps1
   ```
   Or serve the pre-built production bundle from a single FastAPI process:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` (single-process mode) or `http://localhost:5173` (dev mode).

## Cloud Deployment (GitHub + Render or Hugging Face Spaces)

Because `data/farm_income.duckdb` (~133 MB) exceeds GitHub's 100 MB per-file limit, the compiled database is distributed as a compressed **GitHub Release** asset (`farm_income.duckdb.gz`) and auto-downloaded on container startup via `FARM_INCOME_DB_URL`.

1. **Build the compressed database release archive locally:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\build_release_db.py
   ```
   Upload `release_artifacts/farm_income.duckdb.gz` to a GitHub Release (e.g. tag `v1.0.0-data`) on your repository and copy its direct asset download URL:
   `https://github.com/<your-username>/<your-repo>/releases/download/v1.0.0-data/farm_income.duckdb.gz`

2. **Deploy on Render (1-Click Blueprint):**
   - Go to [Render Dashboard](https://dashboard.render.com/) -> **New +** -> **Blueprint**, connect this GitHub repo (`render.yaml` is pre-configured).
   - Set environment variable `FARM_INCOME_DB_URL` to your GitHub Release asset URL above (and `GITHUB_TOKEN` only if your GitHub repo is private).
   - Render builds the multi-stage `Dockerfile`, downloads and verifies `farm_income.duckdb` on startup, and serves the full app over HTTPS.

3. **Or Deploy on Hugging Face Spaces (Free Docker, 16 GB RAM):**
   - Create a new Space with **SDK: Docker** (Blank template), link or mirror this GitHub repo (or push directly), and add `FARM_INCOME_DB_URL` in **Settings -> Variables and secrets**.
   - The `Dockerfile` defaults to `PORT=7860` and non-root `uid=1000`, matching Hugging Face Spaces Docker requirements out of the box.

## Automated Data Update Alerts & Syncing

The app queries Statistics Canada's Web Data Service (`getCubeMetadata`) and the Ontario Data Catalogue CKAN API and surfaces an in-app alert banner whenever tracked datasets release updates.

- **Check for updates:** `.\scripts\sync_data.ps1`
- **Download outdated tables & rebuild DuckDB:** `.\scripts\sync_data.ps1 -Update`
- **Refresh Phase 2 macro rates, CIMT trade, wages, World Bank & futures:** `.\.venv\Scripts\python.exe -m pipeline.sync --macro`
- **Schedule weekly sync (Mondays 9:00 AM ET):** `.\scripts\register_auto_sync.ps1 -AutoApply`

## Verification Suite

Run all 38 accounting reconciliation, empirical calibration, forecasting, and API tests:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
