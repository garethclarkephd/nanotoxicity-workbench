<#
.SYNOPSIS
    Build the repository the way a reviewer receives it and time every step.

.DESCRIPTION
    Clones the current checkout into a scratch directory, runs uv sync, nanotox
    doctor, the test suite, the tutorial export and a cold MCP handshake, then
    writes review-clone-report.json next to the clone. Section 0.4 and section 1
    of the reviewer checklist read that report.

    Nothing is installed into the working repository: the clone gets its own
    .venv, and the scratch directory is yours to delete.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\review\clean_clone.ps1

.EXAMPLE
    .\scripts\review\clean_clone.ps1 -Dest D:\scratch\nanotox-review -SkipTutorial
#>
[CmdletBinding()]
param(
    [string]$Source = "",
    [string]$Dest = (Join-Path $env:TEMP ("nanotox-review-" + (Get-Date -Format "yyyyMMdd-HHmmss"))),
    [string]$Ref = "HEAD",
    [switch]$SkipTests,
    [switch]$SkipTutorial,
    [switch]$KeepExisting
)

if (-not $Source) {
    $Source = if ($PSScriptRoot) {
        (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
    } else {
        (Get-Location).Path
    }
}

$ErrorActionPreference = "Continue"
$steps = [ordered]@{}

function Invoke-Step {
    param(
        [string]$Name,
        [string]$Command,
        [string]$WorkDir,
        [switch]$Optional
    )
    Write-Host ""
    Write-Host "== $Name" -ForegroundColor Cyan
    Write-Host "   $Command" -ForegroundColor DarkGray
    $started = Get-Date
    Push-Location $WorkDir
    $output = & cmd /c "$Command 2>&1"
    $code = $LASTEXITCODE
    Pop-Location
    $seconds = [math]::Round(((Get-Date) - $started).TotalSeconds, 1)
    $text = ($output | Out-String)
    $script:steps[$Name] = [ordered]@{
        command   = $Command
        exit_code = if ($Optional -and $code -ne 0) { $null } else { $code }
        seconds   = $seconds
        tail      = ($text -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -Last 12) -join "`n"
    }
    $colour = if ($code -eq 0) { "Green" } else { "Red" }
    Write-Host ("   exit {0} in {1}s" -f $code, $seconds) -ForegroundColor $colour
    if ($code -ne 0) {
        ($text -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -Last 12) |
            ForEach-Object { Write-Host "   | $_" -ForegroundColor DarkYellow }
    }
    return $code
}

if ((Test-Path $Dest) -and -not $KeepExisting) {
    Write-Host "Removing existing $Dest" -ForegroundColor DarkGray
    Remove-Item -Recurse -Force $Dest
}
New-Item -ItemType Directory -Force -Path $Dest | Out-Null
$clone = Join-Path $Dest "clone"

Write-Host "Source : $Source"
Write-Host "Clone  : $clone"
Write-Host "Ref    : $Ref"

Invoke-Step -Name "git clone" -WorkDir $Dest -Command "git clone --no-local `"$Source`" clone" | Out-Null
if (-not (Test-Path $clone)) {
    Write-Error "clone failed; stopping"
    exit 1
}
Invoke-Step -Name "git checkout" -WorkDir $clone -Command "git checkout --quiet $Ref" | Out-Null

# A reviewer's clone must not inherit the working tree's venv or caches.
Invoke-Step -Name "uv sync" -WorkDir $clone -Command "uv sync --dev" | Out-Null
Invoke-Step -Name "doctor" -WorkDir $clone -Command "uv run nanotox doctor" | Out-Null
Invoke-Step -Name "doctor --json" -WorkDir $clone -Command "uv run nanotox doctor --json" | Out-Null
Invoke-Step -Name "doctor --compile-bytecode" -WorkDir $clone -Command "uv run nanotox doctor --compile-bytecode" | Out-Null

if (-not $SkipTests) {
    Invoke-Step -Name "pytest" -WorkDir $clone -Command "uv run pytest -q" | Out-Null
}
if (-not $SkipTutorial) {
    $html = Join-Path $Dest "tutorial01.html"
    Invoke-Step -Name "marimo export" -WorkDir $clone `
        -Command "uv run marimo export html tutorials/01_core_shell_sterics.py -o `"$html`"" | Out-Null
}

# Cold MCP handshake, measured from the clone so the timing is a reviewer's timing.
$coldStart = Join-Path $clone "scripts\review\mcp_cold_start.py"
if (Test-Path $coldStart) {
    Invoke-Step -Name "mcp cold start" -WorkDir $clone `
        -Command "uv run python scripts/review/mcp_cold_start.py --repeat 2" | Out-Null
} else {
    Invoke-Step -Name "mcp cold start" -WorkDir $clone -Optional `
        -Command "uv run python `"$PSScriptRoot\mcp_cold_start.py`" --repo . --repeat 2" | Out-Null
}

$report = [ordered]@{
    source     = $Source
    clone      = $clone
    ref        = $Ref
    started_at = (Get-Date -Format "s")
    steps      = $steps
}
$reportPath = Join-Path $Dest "review-clone-report.json"
$report | ConvertTo-Json -Depth 6 | Set-Content -Path $reportPath -Encoding utf8

Write-Host ""
Write-Host "Report : $reportPath" -ForegroundColor Cyan
# PS 5.1 will not read a property off an OrderedDictionary's values, so sum by hand.
$total = 0.0
foreach ($entry in $steps.GetEnumerator()) { $total += [double]$entry.Value.seconds }
Write-Host ("Total  : {0}s across {1} steps" -f [math]::Round($total, 1), $steps.Count)
$failed = @($steps.GetEnumerator() | Where-Object { $null -ne $_.Value.exit_code -and $_.Value.exit_code -ne 0 })
if ($failed.Count -gt 0) {
    Write-Host ("FAILED : " + (($failed | ForEach-Object { $_.Key }) -join ", ")) -ForegroundColor Red
} else {
    Write-Host "All steps succeeded" -ForegroundColor Green
}
Write-Host ""
Write-Host "Feed it back into the checklist with:" -ForegroundColor DarkGray
Write-Host "  uv run python scripts\review\review.py --id 0.4 --clone-dir `"$Dest`"" -ForegroundColor DarkGray
if ($failed.Count -gt 0) { exit 1 } else { exit 0 }
