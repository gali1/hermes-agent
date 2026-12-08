#requires -Version 5.1
<#
.SYNOPSIS
    Build the hermes_native PyO3 extension as a release wheel.

.DESCRIPTION
    Uses the bundled Python 3.14.9 for PYO3_PYTHON so the resulting abi3 wheel
    matches the runtime interpreter, prepends the Windows Cargo bin directory to
    PATH, and writes the wheel to rust\hermes_native\dist.

    Run from Windows PowerShell (not cmd/WSL) because the workspace path contains
    spaces. This script does not touch any crate source; it only builds.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$RepoRoot      = Split-Path -Parent $PSScriptRoot
$CrateDir      = Join-Path $PSScriptRoot "hermes_native"
$DistDir       = Join-Path $CrateDir "dist"
$BundledPython = "C:\Users\Gadafi Ali\AppData\Local\hermes\tools\python-3.14.9+20261021-win32-x64\python.exe"
$CargoBin      = "C:\Users\Gadafi Ali\.cargo\bin"

function Stop-WithError {
    param([string]$Message)
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path -LiteralPath $CrateDir)) {
    Stop-WithError "Crate directory not found: $CrateDir"
}
if (-not (Test-Path -LiteralPath (Join-Path $CrateDir "Cargo.toml"))) {
    Stop-WithError "Cargo.toml not found under: $CrateDir"
}
if (-not (Test-Path -LiteralPath (Join-Path $CrateDir "pyproject.toml"))) {
    Stop-WithError "pyproject.toml not found under: $CrateDir"
}
if (-not (Test-Path -LiteralPath $BundledPython)) {
    Stop-WithError "Bundled Python not found: $BundledPython"
}
if (-not (Test-Path -LiteralPath (Join-Path $CargoBin "cargo.exe"))) {
    Stop-WithError "cargo.exe not found under: $CargoBin"
}

$env:PYO3_PYTHON = $BundledPython
$env:PATH = $CargoBin + ";" + $env:PATH

# Fail early if maturin is missing instead of letting the build error be opaque.
& $BundledPython -c "import maturin" 2>$null
if ($LASTEXITCODE -ne 0) {
    Stop-WithError "maturin is not installed for the bundled Python. Install it into that interpreter first."
}

if (-not (Test-Path -LiteralPath $DistDir)) {
    New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
}

Write-Host "Building hermes_native (release) with:"
Write-Host "  PYO3_PYTHON = $env:PYO3_PYTHON"
Write-Host "  cargo       = $(Join-Path $CargoBin 'cargo.exe')"
Write-Host "  out         = $DistDir"

Push-Location -LiteralPath $CrateDir
try {
    & $BundledPython -m maturin build --release --out $DistDir
    $buildExit = $LASTEXITCODE
}
finally {
    Pop-Location
}

if ($null -eq $buildExit) {
    Stop-WithError "maturin did not run; no exit code was returned."
}
if ($buildExit -ne 0) {
    Stop-WithError "maturin build failed with exit code $buildExit. See output above."
}

$wheel = Get-ChildItem -LiteralPath $DistDir -Filter "hermes_native-*.whl" -File |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if (-not $wheel) {
    Stop-WithError "Build reported success but no hermes_native-*.whl was found in $DistDir"
}

Write-Host ""
Write-Host "Build OK: $($wheel.FullName)" -ForegroundColor Green
Write-Host "Next: .\install_native.ps1" -ForegroundColor Green
