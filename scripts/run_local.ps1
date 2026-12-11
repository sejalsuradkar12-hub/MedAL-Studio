$ErrorActionPreference = "Stop"

Write-Host "Starting MedAL Studio local stack..."
& powershell -ExecutionPolicy Bypass -File "d:\Sayalis Project\scripts\setup_local_pg.ps1"

# Apply migrations
Set-Location "d:\Sayalis Project\backend"
& "d:\Sayalis Project\.venv\Scripts\alembic.exe" upgrade head

# Start Backend (8000) & Frontend (5173)
Start-Process -FilePath "d:\Sayalis Project\.venv\Scripts\uvicorn.exe" -ArgumentList "app.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory "d:\Sayalis Project\backend"
Set-Location "d:\Sayalis Project\frontend"
npm run dev
