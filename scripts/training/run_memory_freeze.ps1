# powershell -NoProfile -ExecutionPolicy Bypass -File scripts\training\run_memory_freeze.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")
$env:PYTHONPATH = "src"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
Import-Module (Join-Path $PSScriptRoot "TrainingRun.psm1") -Force

$out = "runs\outputs\memory_freeze_20261216"
$checkpointDir = "runs\checkpoints\generator"
$tokenizer = "runs\checkpoints\tokenizer\tgl_fsq_20fps_100ms.pt"
$a1 = "configs\generator\a1\long_a1_120.yaml"
$python = (Resolve-Path ".venv\Scripts\python.exe").Path
$guard = (Join-Path $PSScriptRoot "local_guard.ps1")
$shell = (Get-Process -Id $PID).Path
$parts = @("--parts", "data/legal20", "tokenizer/causal_heading_d2", "generator/rotary_w320_small_mapper")
$tag = "freeze20261216"

function Write-Queue([string]$Text) {
    "$(Get-Date -Format s) $Text" | Add-Content "$out\runner.log"
}

function Assert-Headroom {
    $deadline = (Get-Date).AddHours(2)
    do {
        $ram = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory
        $free = & nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0) { throw "nvidia-smi failed: $LASTEXITCODE" }
        if ($ram -ge 4MB -and [int]$free -ge 2048) { return }
        Write-Queue "waiting: RAM $ram KiB, VRAM $free MiB"
        Start-Sleep -Seconds 30
    } while ((Get-Date) -lt $deadline)
    throw "no GPU/RAM headroom within two hours"
}

function Invoke-Guarded([string]$Name, [int]$Hours, [string[]]$Cli) {
    Assert-Headroom
    $line = Join-QuotedArguments -Arguments (@("-u") + $Cli)
    Write-Queue "start $Name ($Hours h limit): $line"
    $job = Start-Process $python -ArgumentList $line -PassThru -NoNewWindow `
        -RedirectStandardOutput "$out\$Name.log" -RedirectStandardError "$out\$Name.err"
    $null = $job.Handle
    $watchdog = $null
    $target = $job.Id
    try {
        Start-Sleep -Milliseconds 750
        $child = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($job.Id) AND Name='python.exe'"
        $target = if ($child) { [int]$child.ProcessId } else { $job.Id }
        $guardLine = "-NoProfile -ExecutionPolicy Bypass -File `"$guard`" -TargetPid $target -MaxHours $Hours -StaleMinutes 0 -PollSeconds 15"
        $watchdog = Start-Process $shell -ArgumentList $guardLine -PassThru -NoNewWindow `
            -RedirectStandardOutput "$out\$Name.guard.log" -RedirectStandardError "$out\$Name.guard.err"
        Write-Queue "pid $($job.Id), watched $target, guard $($watchdog.Id) for $Name"
        $job.WaitForExit()
        Write-Queue "exit $Name $($job.ExitCode)"
        if ($job.ExitCode -ne 0) { throw "$Name failed with exit $($job.ExitCode); see $out\$Name.err" }
    } finally {
        if (-not $job.HasExited) {
            Stop-Process -Id $target -ErrorAction Stop
            $job.WaitForExit()
        }
        if ($watchdog) { $null = $watchdog.WaitForExit(20000) }
        if ($watchdog -and -not $watchdog.HasExited) { Stop-Process -Id $watchdog.Id }
    }
}

function Invoke-Phase(
    [string]$Name, [string]$Backbone, [int]$Epochs, [string]$TrainPart,
    [string]$Init, [int]$CfgScale
) {
    $gate = "$out\${Name}_gate.json"
    $recipe = $parts
    if ($TrainPart) { $recipe += "train/$TrainPart" }
    $common = $recipe + @("--overfit_gate", $gate, "--tokenizer_ckpt", $tokenizer,
        "--backbone", $Backbone, "--exploratory")
    if ($Init) {
        if (-not (Test-Path $Init -PathType Leaf)) {
            throw "missing matched-budget checkpoint $Init (inspect the previous phase for early stop)"
        }
        $common += @("--init_ckpt", $Init)
    }
    Invoke-Guarded "${Name}_gate" 1 (@("-m", "text2motion.app.cli", "sanity-overfit", "--lr", "0.001") + $common)
    Invoke-Guarded $Name 16 (@("-m", "text2motion.app.cli", "train-generator") + $common + @(
        "--epochs", "$Epochs", "--eval_every", "5", "--patience", "10", "--val_ce_patience", "0",
        "--max_eval_clips", "730", "--cfg_scale", "$CfgScale", "--batch_size", "32", "--grad_accum", "2",
        "--num_workers", "0", "--keep_checks", "--ckpt_name", "$Name.pt"))
}

function Invoke-FreezePair([string]$Backbone, [int]$Epochs) {
    $base1 = "${tag}_${Backbone}_base1"
    $base2 = "${tag}_${Backbone}_base2"
    $prior = "${tag}_${Backbone}_prior"
    $mapper = "${tag}_${Backbone}_mapper"
    $suffix = "_check{0:D3}.pt" -f $Epochs
    Invoke-Phase $base1 $Backbone $Epochs "" "" 1
    Invoke-Phase $base2 $Backbone $Epochs "" "$checkpointDir\$base1$suffix" 1
    Invoke-Phase $prior $Backbone $Epochs "motion_prior" "" 0
    Invoke-Phase $mapper $Backbone $Epochs "map_motion_frozen" "$checkpointDir\$prior$suffix" 1
    $states = @(@($base1, $base2, $prior, $mapper) | ForEach-Object { "$checkpointDir\${_}_last.pt" })
    Invoke-Guarded "score_$Backbone" 2 (@("-m", "scripts.evaluation.freeze_action_score") + $parts + @(
        "--backbone", $Backbone, "--tokenizer_ckpt", $tokenizer, "--phase_epochs", "$Epochs",
        "--out", "$out\freeze_$Backbone.json", "--ckpts", "$checkpointDir\$base2$suffix",
        "$checkpointDir\$mapper$suffix", "--phase_states") + $states)
}

if (Test-Path $out) { throw "refusing to overwrite $out" }
foreach ($file in @($tokenizer, $a1, $guard)) {
    if (-not (Test-Path $file -PathType Leaf)) { throw "missing queue input: $file" }
}
$null = New-Item -ItemType Directory -Path $out
$PID | Set-Content "$out\queue.pid"
$errors = @()
foreach ($item in @(@{Name = "mamba"; A1 = 80; N = 100}, @{Name = "transformer"; A1 = 120; N = 115})) {
    $name = $item.Name
    $checkpoint = "$checkpointDir\long_a1_120_${name}_check{0:D3}.pt" -f $item.A1
    $a1Args = @("--config", $a1, "--tokenizer_ckpt", $tokenizer, "--backbone", $name, "--ckpt", $checkpoint)
    try {
        Invoke-Guarded "recall_$name" 6 (@("-m", "scripts.evaluation.recall_probe") + $a1Args + @(
            "--delays", "0", "35", "100", "300", "--policies", "full_context", "window_35",
            "reset_19_keep_16", "--out_path", "$out\recall_$name.json"))
    } catch {
        $errors += $_
        Write-Queue "FAILED: $_"
    }
}
Write-Queue "clean twins skipped: timed recall requires generator.per_step_text"
foreach ($item in @(@{Name = "mamba"; N = 100}, @{Name = "transformer"; N = 115})) {
    try {
        Invoke-FreezePair $item.Name $item.N
    } catch {
        $errors += $_
        Write-Queue "FAILED: $_"
    }
}
foreach ($item in @(@{Name = "mamba"; A1 = 80}, @{Name = "transformer"; A1 = 120})) {
    $name = $item.Name
    try {
        Invoke-Guarded "ce_in_range_$name" 2 @("-m", "scripts.evaluation.history_ce_sweep", "--config", $a1,
            "--tokenizer_ckpt", $tokenizer, "--backbone", $name, "--ckpt",
            ("$checkpointDir\long_a1_120_${name}_check{0:D3}.pt" -f $item.A1),
            "--max_target_exclusive", "601", "--out", "$out\ce_in_range_$name.json")
    } catch {
        $errors += $_
        Write-Queue "FAILED: $_"
    }
}
if ($errors.Count) { throw "$($errors.Count) queue stage(s) failed; see $out\runner.log" }
Write-Queue "queue complete"
