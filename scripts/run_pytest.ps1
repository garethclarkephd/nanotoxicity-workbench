<#
.SYNOPSIS
    Run the nanotoxicity-workbench pytest suite strictly inside the repository .venv.

.DESCRIPTION
    Resolves the repository root regardless of current directory, bootstraps .venv
    via `uv sync --dev` if missing, places .venv\Scripts first on PATH for any
    child subprocess tests, prints the active .venv Python version, and executes
    `python -m pytest` forwarding any arguments (defaulting to `-q`).

.EXAMPLE
    .\scripts\run_pytest.ps1

.EXAMPLE
    .\scripts\run_pytest.ps1 tests\unit\test_mcp_tools.py -v
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PytestArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvScripts = Join-Path $VenvDir "Scripts"
$VenvPython = Join-Path $VenvScripts "python.exe"

if (-not (Test-Path $VenvPython)) {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "Virtualenv not found at '$VenvPython' and 'uv' is not on PATH. Install uv (https://docs.astral.sh/uv/) and run 'uv sync --dev'."
    }
    Write-Host "Bootstrapping .venv via 'uv sync --dev'..." -ForegroundColor Cyan
    Push-Location $RepoRoot
    try {
        & uv sync --dev
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } finally {
        Pop-Location
    }
}

$env:VIRTUAL_ENV = $VenvDir
$env:PATH = "$VenvScripts;$env:PATH"
$env:PYTHONUTF8 = "1"

if (-not $PytestArgs -or $PytestArgs.Count -eq 0) {
    $PytestArgs = @("-q")
}

Push-Location $RepoRoot
try {
    $pyVer = (& $VenvPython --version) 2>&1
    Write-Host "Using venv interpreter: $VenvPython ($pyVer)" -ForegroundColor DarkGray
    & $VenvPython -m pytest @PytestArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
