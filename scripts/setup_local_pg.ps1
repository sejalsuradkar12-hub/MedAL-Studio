$ErrorActionPreference = "Stop"

$PgBin = "C:\Program Files\PostgreSQL\13\bin"
if (-not (Test-Path "$PgBin\initdb.exe")) {
    $PgBin = "C:\Program Files\PostgreSQL\16\bin"
}
if (-not (Test-Path "$PgBin\initdb.exe")) {
    throw "PostgreSQL bin directory not found."
}

$DataDir = "d:\Sayalis Project\.pgdata"
$PwFile = "d:\Sayalis Project\.pgpass_init.tmp"
$Port = 5433

if (-not (Test-Path "$DataDir\PG_VERSION")) {
    Write-Host "Initializing isolated project PostgreSQL cluster in $DataDir ..."
    Set-Content -Path $PwFile -Value "medal_pass" -NoNewline -Encoding Ascii
    & "$PgBin\initdb.exe" -D $DataDir -U medal_user --pwfile=$PwFile -E UTF8 --locale=C -A scram-sha-256
    Remove-Item $PwFile -Force
    Add-Content -Path "$DataDir\postgresql.conf" -Value "`nport = $Port`nlisten_addresses = '127.0.0.1'`n"
}

$listening = Test-NetConnection -ComputerName 127.0.0.1 -Port $Port -InformationLevel Quiet
if (-not $listening) {
    $PidFile = Join-Path $DataDir "postmaster.pid"
    if (Test-Path $PidFile) {
        $oldPid = Get-Content $PidFile -TotalCount 1 -ErrorAction SilentlyContinue
        $runningProc = $null
        if ($oldPid -match '^\d+$') {
            $runningProc = Get-Process -Id ([int]$oldPid) -ErrorAction SilentlyContinue
        }
        if (-not $runningProc -or $runningProc.ProcessName -notlike "postgres*") {
            Write-Host "Cleaning stale postmaster.pid (old PID $oldPid not running)..."
            Remove-Item $PidFile -Force
        }
    }
    Write-Host "Starting project PostgreSQL server on port $Port ..."
    Start-Process -FilePath "$PgBin\postgres.exe" -ArgumentList "-D", "`"$DataDir`"", "-p", "$Port" -WindowStyle Hidden
    $ready = $false
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Seconds 1
        & "$PgBin\pg_isready.exe" -h 127.0.0.1 -p $Port -U medal_user -d postgres -q
        if ($LASTEXITCODE -eq 0) {
            $ready = $true
            break
        }
    }
    if (-not $ready) {
        throw "PostgreSQL failed to become ready on port $Port. Check $DataDir\postgres.log."
    }
} else {
    Write-Host "Project PostgreSQL server is already running."
}

$env:PGPASSWORD = "medal_pass"
$DbExists = & "$PgBin\psql.exe" -h 127.0.0.1 -p $Port -U medal_user -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='medal_studio';"
if ($DbExists -ne "1") {
    Write-Host "Creating medal_studio database..."
    & "$PgBin\createdb.exe" -h 127.0.0.1 -p $Port -U medal_user medal_studio
}
Write-Host "PostgreSQL ready at postgresql+psycopg2://medal_user:medal_pass@127.0.0.1:$Port/medal_studio"
