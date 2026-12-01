[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$DumpFile,
    [string]$DatabaseName,
    [switch]$Force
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

$BackupsDir = Join-Path $BackendDir "backups"
if (-not $DumpFile) {
    $Candidates = Get-ChildItem -Path $BackupsDir -Filter "*.dump" -ErrorAction SilentlyContinue | Sort-Object LastWriteTimeUtc -Descending
    if (-not $Candidates) {
        throw "No .dump files found in $BackupsDir"
    }
    Write-Output "Available backups:"
    for ($i = 0; $i -lt $Candidates.Count; $i++) {
        Write-Output "  [$i] $($Candidates[$i].Name)"
    }
    $Choice = Read-Host "Enter index to restore"
    $Index = [int]$Choice
    if ($Index -lt 0 -or $Index -ge $Candidates.Count) {
        throw "Invalid backup index."
    }
    $DumpFile = $Candidates[$Index].FullName
} elseif (-not (Test-Path $DumpFile)) {
    $Joined = Join-Path $BackupsDir $DumpFile
    if (Test-Path $Joined) {
        $DumpFile = $Joined
    } else {
        throw "Dump file not found: $DumpFile"
    }
}

if (-not $Force) {
    $Confirm = Read-Host "Type YES to overwrite database '$DbName' using '$(Split-Path -Leaf $DumpFile)'"
    if ($Confirm -ne "YES") {
        Write-Output "Restore cancelled."
        exit 0
    }
}

$PgRestoreCmd = Get-Command "pg_restore" -ErrorAction SilentlyContinue
if (-not $PgRestoreCmd) {
    $PgBins = Get-ChildItem "C:\Program Files\PostgreSQL\*\bin\pg_restore.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
    if ($PgBins) {
        $PgRestorePath = $PgBins[0].FullName
    } else {
        throw "pg_restore not found in PATH or C:\Program Files\PostgreSQL\*\bin"
    }
} else {
    $PgRestorePath = $PgRestoreCmd.Source
}

$OldPgPass = $env:PGPASSWORD
try {
    if ($DbPassword) {
        $env:PGPASSWORD = $DbPassword
    }
    & $PgRestorePath -h $DbHost -p $DbPort -U $DbUser -d $DbName --clean --if-exists --no-owner --no-privileges $DumpFile
    if ($LASTEXITCODE -ne 0) {
        throw "pg_restore failed with exit code $LASTEXITCODE"
    }
} finally {
    if ($null -eq $OldPgPass) {
        Remove-Item Env:PGPASSWORD -ErrorAction SilentlyContinue
    } else {
        $env:PGPASSWORD = $OldPgPass
    }
}

Write-Output "Restored '$DbName' successfully from $(Split-Path -Leaf $DumpFile)"
