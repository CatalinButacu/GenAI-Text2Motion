# Start-Process powershell -ArgumentList "-ExecutionPolicy Bypass -File scripts/training/run_twins.ps1 -Parts 'tokenizer/T generator/G' -RunName causal [-TokenizerCkpt runs/checkpoints/tokenizer/T.pt]" -WindowStyle Hidden
param(
    [string]$Parts = "",
    [string]$Config = "",
    [Parameter(Mandatory = $true)][ValidatePattern("^[A-Za-z0-9_]+$")][string]$RunName,
    [string]$TokenizerCkpt = "",
    [int]$Epochs = 60,
    [int]$PretrainEpochs = 0,
    [double]$MaxHours = 72,
    [int]$StaleMinutes = 90
)
$ErrorActionPreference = "Stop"
Import-Module (Join-Path $PSScriptRoot "TrainingRun.psm1") -Force
$null = Enter-RepoRoot -StartDirectory $PSScriptRoot
if ([bool]$Parts -eq [bool]$Config) { throw "pass -Parts or -Config, exactly one" }
foreach ($path in @($Config, $TokenizerCkpt) | Where-Object { $_ }) {
    if (-not (Test-Path $path)) { throw "missing input: $path" }
}
$source = if ($Parts) { @("--parts") + ($Parts -split "\s+" | Where-Object { $_ }) } else { @("--config", $Config) }
$root = "runs/outputs/twins/$RunName"
New-Item -ItemType Directory -Force $root | Out-Null
$tokenizer = if ($TokenizerCkpt) { @("--tokenizer_ckpt", $TokenizerCkpt) } else { @("--tokenizer", "fsq") }
$arguments = @(
    "-m", "text2motion.app.cli", "run", "--workflow", "EVALUATE",
    "--root", $root, "--run_name", $RunName
) + $tokenizer + @("--generator_epochs", "$Epochs") + $source
if ($PretrainEpochs -gt 0) {
    $arguments += @("--pretrain_epochs", "$PretrainEpochs")
}
Write-Host "=== twins $RunName start $(Get-Date -Format u); finished steps are skipped, a stopped twin resumes ==="
$code = Invoke-TrainingStep -Tag "twins_$RunName" -LogFile "$root/run.log" `
    -MaxHours $MaxHours -StaleMinutes $StaleMinutes -Arguments $arguments
if (-not (Write-DoneMarker -Path "$root/DONE.txt" -ExitCodes @($code))) {
    exit 1
}
