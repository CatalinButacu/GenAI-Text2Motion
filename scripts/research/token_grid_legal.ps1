# powershell -ExecutionPolicy Bypass -File scripts/research/token_grid_legal.ps1 -StopMetric feature_mse_norm -StopTarget 0.001 [-Epochs 500] [-MaxHoursPerCell 20]
param(
    [Parameter(Mandatory = $true)][ValidateSet("feature_mse_norm", "recon_fid", "feature_l2", "mpjpe_mm")][string]$StopMetric,
    [Parameter(Mandatory = $true)][double]$StopTarget,
    [int]$Epochs = 500,
    [int]$EvalEvery = 5,
    [int]$PatienceEpochs = 50,
    [double]$MaxHoursPerCell = 20,
    [int]$StaleMinutes = 30,
    [string]$Only = ""
)
$ErrorActionPreference = "Stop"
Import-Module (Join-Path $PSScriptRoot "..\training\TrainingRun.psm1") -Force
$null = Enter-RepoRoot -StartDirectory $PSScriptRoot
Assert-NoTokenizerTraining
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONPATH = "src"
$dir = "runs/outputs/token_grid_legal"
$null = New-Item -ItemType Directory -Force $dir
$cellsPath = "configs/grid/cells.json"
if (-not (Test-Path $cellsPath)) { throw "$cellsPath is missing; run scripts/research/token_grid_legal.py first" }
$help = & $python -m text2motion.app.cli train-tokenizer --help | Out-String
foreach ($flag in @("--stop_metric", "--stop_target")) {
    if ($help -notmatch [regex]::Escape($flag)) { throw "train-tokenizer has no $flag; the stop target cannot be applied" }
}
function Write-Queue([string]$text) { "$((Get-Date).ToString('s')) $text" | Out-File -Append "$dir/runner.log" -Encoding utf8 }
function Find-Heartbeat([string]$name, [datetime]$since, [Diagnostics.Process]$process) {
    while (-not $process.HasExited -and ((Get-Date) - $since).TotalMinutes -lt $StaleMinutes) {
        $run = Get-ChildItem "runs/logs/train" -Directory -Filter "*_tokenizer_$name" -ErrorAction SilentlyContinue |
            Where-Object { $_.CreationTime -ge $since } | Sort-Object Name | Select-Object -Last 1
        if ($run) { return (Join-Path $run.FullName "heartbeat") }
        Start-Sleep -Seconds 20
    }
    return ""
}
function Invoke-GuardedJob([string]$tag, [string[]]$arguments, [double]$hours, [string]$heartbeatName) {
    $log = "$dir/$tag.log"
    $started = Get-Date
    $process = Start-Process -FilePath $python -ArgumentList (Join-QuotedArguments -Arguments (@("-u") + $arguments)) `
        -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    $null = $process.Handle
    $process.Id | Out-File "$dir/$tag.pid" -Encoding ascii
    $heartbeat = if ($heartbeatName) { Find-Heartbeat $heartbeatName $started $process } else { "" }
    $stale = if ($heartbeat) { $StaleMinutes } else { 0 }
    $guard = @("-ExecutionPolicy", "Bypass", "-File", "scripts/training/local_guard.ps1", "-TargetPid", $process.Id,
        "-StaleMinutes", $stale, "-MaxHours", $hours, "-PollSeconds", 60)
    if ($heartbeat) { $guard += @("-HeartbeatPath", $heartbeat) }
    & powershell @guard | Out-File -Append "$log.guard" -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        if (-not $process.HasExited) { Stop-Process -Id $process.Id -Force }
        return 124
    }
    $process.WaitForExit()
    return $process.ExitCode
}
$cells = Get-Content $cellsPath -Raw | ConvertFrom-Json
$codes = @()
Write-Queue "queue starts: $($cells.Count) cells, stop $StopMetric <= $StopTarget, epochs $Epochs"
foreach ($cell in $cells) {
    if ($Only -and $cell.name -notlike $Only) { continue }
    if (Test-Path $cell.native) { Write-Queue "SKIP $($cell.name) (scored)"; continue }
    $request = @("--config", $cell.config, "--tokenizer", "fsq", "--exploratory", "--final_split", "val",
        "--epochs", "$Epochs", "--eval_every", "$EvalEvery", "--patience_epochs", "$PatienceEpochs",
        "--batch_size", "$($cell.batch)", "--micro_batches", "$($cell.micro_batches)", "--window", "$($cell.window)",
        "--lr_schedule", "cosine", "--stop_metric", $StopMetric, "--stop_target", "$StopTarget", "--precision", "bf16")
    if (-not (Test-Path $cell.gate)) {
        $code = Invoke-GuardedJob "gate_$($cell.name)" (@("scripts/training/tokenizer_preflight.py", "--out", $cell.gate, "--gate_steps", "1500", "--") + $request) 1 ""
        $codes += $code; Write-Queue "gate $($cell.name) exit $code"
        if ($code -ne 0) { Write-Queue "STOP: gate $($cell.name) failed"; break }
    }
    $trained = "$dir/$($cell.name).trained"
    if (-not (Test-Path $trained)) {
        $resume = Get-ResumeFlag -ResumePath ($cell.checkpoint -replace "\.pt$", "_last.pt")
        $train = @("-m", "text2motion.app.cli", "train-tokenizer") + $request + @("--ckpt_name", "$($cell.name).pt", $resume)
        $code = Invoke-GuardedJob "train_$($cell.name)" $train $MaxHoursPerCell $cell.name
        $codes += $code; Write-Queue "train $($cell.name) exit $code"
        if ($code -ne 0) { Write-Queue "STOP: train $($cell.name) failed"; break }
        "trained $((Get-Date).ToUniversalTime().ToString('u'))" | Out-File $trained -Encoding utf8
    }
    $score = @("scripts/research/tokenizer_native_scores.py", "--config", $cell.config, "--ckpt", $cell.checkpoint,
        "--heldout", "data/HumanML3D_120fps_heldout", "--heldout-fps", "120", "--out", $cell.native)
    $code = Invoke-GuardedJob "score_$($cell.name)" $score 2 ""
    $codes += $code; Write-Queue "score $($cell.name) exit $code"
    if ($code -ne 0) { Write-Queue "STOP: score $($cell.name) failed"; break }
}
$null = Write-DoneMarker -Path "$dir/DONE.txt" -ExitCodes $codes
Write-Queue "queue exit"
