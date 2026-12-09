# Start PostgreSQL 17 + PostGIS (D: drive), FastAPI backend, and Vite frontend
$ErrorActionPreference = "Stop"

$pgCtl = "d:\planetIQ\.postgres\pgsql\bin\pg_ctl.exe"
$pgData = "d:\planetIQ\.postgres\data"
$pgLog = "d:\planetIQ\.postgres\postgres.log"

$status = & $pgCtl -D $pgData status 2>&1
if ($LASTEXITCODE -ne 0) {
  Write-Host "Starting PostgreSQL 17 + PostGIS..."
  & $pgCtl -D $pgData -l $pgLog start | Out-Null
}

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..."
Start-Process -FilePath "d:\planetIQ\backend\.venv\Scripts\python.exe" `
  -ArgumentList "-m", "uvicorn", "app.main:app", "--app-dir", "d:\planetIQ\backend", "--host", "127.0.0.1", "--port", "8000" `
  -WorkingDirectory "d:\planetIQ"

Write-Host "Starting Vite frontend on http://localhost:5173 ..."
npm run dev
