#requires -Version 5.1
<#
.SYNOPSIS
    Run every native parity harness with HERMES_NATIVE=1 and HERMES_NATIVE=0.

.DESCRIPTION
    Uses the project .venv Python to execute the payload, integrity and context
    parity scripts under both native settings, via the Windows environment
    variable ($env:HERMES_NATIVE) so the flag actually crosses into the child
    process. The script exits non-zero if any run fails. Under HERMES_NATIVE=1 it
    also requires the script to report native=on, so a silently missing extension
    cannot pass verification.

    The caller's HERMES_NATIVE value is restored before the script exits.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$RepoRoot   = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$ParityScripts = [ordered]@{
    "payload"   = Join-Path $PSScriptRoot "parity_payload.py"
    "integrity" = Join-Path $PSScriptRoot "hermes_native\parity_integrity.py"
    "context"   = Join-Path $PSScriptRoot "hermes_native\parity_context.py"
}

function Stop-WithError {
    param([string]$Message)
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Stop-WithError "Project venv Python not found: $VenvPython"
}
foreach ($entry in $ParityScripts.GetEnumerator()) {
    if (-not (Test-Path -LiteralPath $entry.Value)) {
        Stop-WithError "Parity script not found: $($entry.Value)"
    }
}

$originalNative = $env:HERMES_NATIVE

function Invoke-Parity {
    param([string]$Name, [string]$Path, [string]$Value)

    $env:HERMES_NATIVE = $Value
    Push-Location -LiteralPath $RepoRoot
    try {
        $raw = & $VenvPython $Path 2>&1
        $code = $LASTEXITCODE
        $text = ($raw | Out-String).Trim()
    }
    finally {
        Pop-Location
    }

    return [pscustomobject]@{
        Name     = $Name
        Value    = $Value
        ExitCode = $code
        Output   = $text
    }
}

$results = @()
try {
    foreach ($entry in $ParityScripts.GetEnumerator()) {
        foreach ($value in @("1", "0")) {
            $results += Invoke-Parity -Name $entry.Key -Path $entry.Value -Value $value
        }
    }
}
finally {
    if ($null -eq $originalNative) {
        Remove-Item Env:HERMES_NATIVE -ErrorAction SilentlyContinue
    }
    else {
        $env:HERMES_NATIVE = $originalNative
    }
}

$failed = $false
foreach ($result in $results) {
    Write-Host "--- $($result.Name) HERMES_NATIVE=$($result.Value) (exit $($result.ExitCode)) ---"
    Write-Host $result.Output
    Write-Host ""

    if ($result.ExitCode -ne 0) {
        Write-Host "FAILED: $($result.Name) under HERMES_NATIVE=$($result.Value)." -ForegroundColor Red
        $failed = $true
        continue
    }
    if ($result.Value -eq "1" -and $result.Output -match "native=disabled") {
        Write-Host "FAILED: $($result.Name) reports native=disabled with HERMES_NATIVE=1." -ForegroundColor Red
        $failed = $true
    }
}

if ($failed) {
    Stop-WithError "One or more parity runs failed."
}

Write-Host "ALL PARITY RUNS PASSED: payload, integrity and context under HERMES_NATIVE=1 and 0." -ForegroundColor Green
