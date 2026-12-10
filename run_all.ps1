# =============================================================================
# PowerShell One-Click Automation Script for NLP Sentence Matching
# =============================================================================
param(
    [switch]$Quick,
    [switch]$Retrain
)

$PSScriptRoot = Split-Path -Parent -Path $MyInvocation.MyCommand.Definition
Set-Location -Path $PSScriptRoot

$pythonExe = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    $pythonExe = "python"
}

$argsList = @("run_all.py")
if ($Quick) { $argsList += "--quick" }
if ($Retrain) { $argsList += "--retrain" }

Write-Host "=============================================================================" -ForegroundColor Cyan
Write-Host "Running NLP Sentence Matching Master Pipeline in PowerShell" -ForegroundColor Cyan
Write-Host "=============================================================================" -ForegroundColor Cyan

& $pythonExe @argsList
