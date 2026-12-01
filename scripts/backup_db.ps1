[CmdletBinding()]
param(
    [string]$DatabaseName,
    [int]$RetainCount = 14
)

$ErrorActionPreference = "Stop"

$BackendDir = Split-Path -Parent $PSScriptRoot
$EnvPath = Join-Path $BackendDir ".env"
if (-not (Test-Path $EnvPath)) {
    throw "Missing .env file at $EnvPath"
}

$EnvMap = @{}
foreach ($line in Get-Content $EnvPath) {
    $trimmed = $line.Trim()
    if (-not $trimmed -or $trimmed.StartsWith("#")) { continue }
    $eqIdx = $trimmed.IndexOf("=")
    if ($eqIdx -lt 1) { continue }
    $k = $trimmed.Substring(0, $eqIdx).Trim()
    $v = $trimmed.Substring($eqIdx + 1).Trim().Trim('"').Trim("'")
    $EnvMap[$k] = $v
}

$DbName = if ($DatabaseName) { $DatabaseName } elseif ($EnvMap["DB_NAME"]) { $EnvMap["DB_NAME"] } else { "lexisprint_ssc" }
$DbUser = if ($EnvMap["DB_USER"]) { $EnvMap["DB_USER"] } else { "lexi_user" }
$DbHost = if ($EnvMap["DB_HOST"]) { $EnvMap["DB_HOST"] } else { "127.0.0.1" }
$DbPort = if ($EnvMap["DB_PORT"]) { $EnvMap["DB_PORT"] } else { "5432" }
$DbPassword = $EnvMap["DB_PASSWORD"]

$PgDumpCmd = Get-Command "pg_dump" -ErrorAction SilentlyContinue
if (-not $PgDumpCmd) {
    $PgBins = Get-ChildItem "C:\Program Files\PostgreSQL\*\bin\pg_dump.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
    if ($PgBins) {
        $PgDumpPath = $PgBins[0].FullName
    } else {
        throw "pg_dump not found in PATH or C:\Program Files\PostgreSQL\*\bin"
    }
} else {
    $PgDumpPath = $PgDumpCmd.Source
}

$BackupsDir = Join-Path $BackendDir "backups"
if (-not (Test-Path $BackupsDir)) {
    New-Item -ItemType Directory -Path $BackupsDir | Out-Null
}

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$OutFile = Join-Path $BackupsDir "${DbName}_${Timestamp}.dump"

$OldPgPass = $env:PGPASSWORD
try {
    if ($DbPassword) {
        $env:PGPASSWORD = $DbPassword
    }
    & $PgDumpPath -h $DbHost -p $DbPort -U $DbUser -F c -f $OutFile $DbName
    if ($LASTEXITCODE -ne 0) {
        throw "pg_dump failed with exit code $LASTEXITCODE"
    }
} finally {
    if ($null -eq $OldPgPass) {
        Remove-Item Env:PGPASSWORD -ErrorAction SilentlyContinue
    } else {
        $env:PGPASSWORD = $OldPgPass
    }
}

# Keep only the most recent $RetainCount dumps for this database prefix
$AllBackups = Get-ChildItem -Path $BackupsDir -Filter "${DbName}_*.dump" | Sort-Object LastWriteTimeUtc -Descending
if ($AllBackups.Count -gt $RetainCount) {
    $ToDelete = $AllBackups | Select-Object -Skip $RetainCount
    foreach ($file in $ToDelete) {
        Remove-Item $file.FullName -Force
    }
}

Write-Output "Backup created: $OutFile (retaining latest $RetainCount)"
