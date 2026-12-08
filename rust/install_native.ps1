#requires -Version 5.1
<#
.SYNOPSIS
    Install the built hermes_native wheel into both the bundled Python and .venv.

.DESCRIPTION
    - Bundled Python (3.14.9): pip install --force-reinstall --no-deps into its
      own Lib\site-packages.
    - Project venv (<repo>\.venv): that venv has no pip, so the bundled pip is
      run with --target <repo>\.venv\Lib\site-packages. --upgrade lets pip
      replace an existing install in the target directory.

    After installing, both interpreters are asked to import hermes_native and
    report the version and module path. Any missing symbol or unexpected load
    path fails the script.

    Script is idempotent: re-running it force-reinstalls the same or a newer
    wheel and re-runs the checks.
#>
[CmdletBinding()]
param(
    [string]$Wheel,
    [switch]$SkipBundled,
    [switch]$SkipVenv
)

$ErrorActionPreference = "Stop"

$RepoRoot      = Split-Path -Parent $PSScriptRoot
$DistDir       = Join-Path (Join-Path $PSScriptRoot "hermes_native") "dist"
$BundledPython = "C:\Users\Gadafi Ali\AppData\Local\hermes\tools\python-3.14.9+20261021-win32-x64\python.exe"
$BundledSite   = "C:\Users\Gadafi Ali\AppData\Local\hermes\tools\python-3.14.9+20261021-win32-x64\Lib\site-packages"
$VenvPython    = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VenvSite      = Join-Path $RepoRoot ".venv\Lib\site-packages"

function Stop-WithError {
    param([string]$Message)
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

function Resolve-Wheel {
    param([string]$ExplicitPath)
    if ($ExplicitPath) {
        if (-not (Test-Path -LiteralPath $ExplicitPath)) {
            Stop-WithError "Wheel not found: $ExplicitPath"
        }
        return (Resolve-Path -LiteralPath $ExplicitPath).Path
    }
    if (-not (Test-Path -LiteralPath $DistDir)) {
        Stop-WithError "dist directory not found: $DistDir. Run build_native.ps1 first."
    }
    $found = Get-ChildItem -LiteralPath $DistDir -Filter "hermes_native-*.whl" -File |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if (-not $found) {
        Stop-WithError "No hermes_native-*.whl in $DistDir. Run build_native.ps1 first."
    }
    return $found.FullName
}

function Assert-NativeImport {
    param(
        [string]$Python,
        [string]$ExpectedDir,
        [string]$Label
    )

    $check = "import hermes_native as n; required=('encode','decode','loads','bytes_saved','blake2b_hex','payload_hash','verify_chain','canonical_json','estimate_tokens','elision_marker','content_text','estimate_message_tokens'); missing=[x for x in required if not hasattr(n,x)]; assert not missing, 'missing symbols: '+','.join(missing); print(n.__version__+'|'+n.__file__)"

    $raw = & $Python -c $check 2>&1
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host ($raw | Out-String)
        throw "$Label import check failed (exit $code)."
    }

    $line = ($raw | Out-String).Trim().Split([char]10)[-1].Trim()
    $parts = $line.Split([char]'|')
    if ($parts.Count -lt 2) {
        throw "$Label returned an unexpected check result: $line"
    }
    $version = $parts[0]
    $modulePath = $parts[1]

    $expected = [System.IO.Path]::GetFullPath($ExpectedDir).TrimEnd('\')
    if (-not $modulePath.StartsWith($expected, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "$Label loaded hermes_native from an unexpected path: $modulePath (expected under $expected)"
    }

    Write-Host ("[{0}] hermes_native {1} -> {2}" -f $Label, $version, $modulePath) -ForegroundColor Green
    return $version
}

$wheelPath = Resolve-Wheel -ExplicitPath $Wheel
Write-Host "Using wheel: $wheelPath"

if (-not $SkipBundled) {
    if (-not (Test-Path -LiteralPath $BundledPython)) {
        Stop-WithError "Bundled Python not found: $BundledPython"
    }
    Write-Host "Installing into bundled Python site-packages..."
    & $BundledPython -m pip install --force-reinstall --no-deps --no-warn-script-location $wheelPath
    if ($LASTEXITCODE -ne 0) {
        Stop-WithError "pip install into bundled Python failed (exit $LASTEXITCODE)."
    }
}

if (-not $SkipVenv) {
    if (-not (Test-Path -LiteralPath $VenvPython)) {
        Stop-WithError "Project venv Python not found: $VenvPython"
    }
    if (-not (Test-Path -LiteralPath $VenvSite)) {
        Stop-WithError "Project venv site-packages not found: $VenvSite"
    }
    Write-Host "Installing into .venv site-packages via bundled pip --target..."
    & $BundledPython -m pip install --force-reinstall --no-deps --upgrade --no-warn-script-location --target $VenvSite $wheelPath
    if ($LASTEXITCODE -ne 0) {
        Stop-WithError "pip --target install into .venv failed (exit $LASTEXITCODE)."
    }
}

$versions = @()
if (-not $SkipBundled) {
    $versions += Assert-NativeImport -Python $BundledPython -ExpectedDir $BundledSite -Label "bundled"
}
if (-not $SkipVenv) {
    $versions += Assert-NativeImport -Python $VenvPython -ExpectedDir $VenvSite -Label ".venv"
}

if ($versions.Count -eq 2 -and $versions[0] -ne $versions[1]) {
    Stop-WithError "Installed versions differ: bundled=$($versions[0]) .venv=$($versions[1])"
}

Write-Host ""
Write-Host "Install OK. Next: .\verify_native.ps1" -ForegroundColor Green
