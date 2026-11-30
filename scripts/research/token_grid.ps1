# powershell -ExecutionPolicy Bypass -File scripts/research/token_grid.ps1 -Stage screen [-MaxHoursPerCell 30]
param(
    [Parameter(Mandatory = $true)][ValidateSet("screen", "long")][string]$Stage,
    [double]$MaxHoursPerCell = 30,
    [int]$StaleMinutes = 30
)
Import-Module (Join-Path $PSScriptRoot "..\training\TrainingRun.psm1") -Force
$null = Enter-RepoRoot -StartDirectory $PSScriptRoot
Assert-NoTokenizerTraining
$python = ".\.venv\Scripts\python.exe"
$cellsPath = "runs/outputs/token_grid/cells_$Stage.json"
if (-not (Test-Path $cellsPath)) {
    throw "$cellsPath is missing; run scripts/research/token_grid.py plan --stage $Stage first"
}
$cells = Get-Content $cellsPath -Raw | ConvertFrom-Json
$codes = @()
foreach ($cell in $cells) {
    if (Test-Path $cell.native) {
        Write-Host "SKIP $($cell.name) (scored in $($cell.native))"
        continue
    }
    $checkpoint = "runs/checkpoints/tokenizer/$($cell.name).pt"
    $trained = "runs/outputs/token_grid/$($cell.name).trained"
    if (-not (Test-Path $trained)) {
        $resume = Get-ResumeFlag -ResumePath "runs/checkpoints/tokenizer/$($cell.name)_last.pt"
        $patience = if ($cell.patience -gt 0) { @("--patience_epochs", "$($cell.patience)") } else { @() }
        $arguments = @(
            "-m", "text2motion.app.cli", "train-tokenizer", "--config", $cell.config,
            "--tokenizer", $cell.family, "--exploratory", "--final_split", "val",
            "--epochs", "$($cell.epochs)", "--eval_every", "$($cell.eval_every)",
            "--batch_size", "$($cell.batch)", "--micro_batches", "$($cell.micro_batches)", "--window", "$($cell.window)",
            "--lr_schedule", $cell.lr_schedule, "--ckpt_name", "$($cell.name).pt", $resume
        ) + $patience
        $code = Invoke-TrainingStep -Tag "train_$($cell.name)" -LogFile "runs/outputs/token_grid/$($cell.name).log" `
            -MaxHours $MaxHoursPerCell -StaleMinutes $StaleMinutes -Arguments $arguments
        $codes += $code
        if ($code -ne 0) {
            break
        }
        "trained $((Get-Date).ToUniversalTime().ToString('u'))" | Out-File $trained -Encoding utf8
    }
    $code = Invoke-TrainingStep -Tag "score_$($cell.name)" -LogFile "runs/outputs/token_grid/$($cell.name)_native.log" `
        -MaxHours 2 -Arguments @(
            "scripts/research/tokenizer_native_scores.py", "--config", $cell.config, "--ckpt", $checkpoint,
            "--heldout", "data/HumanML3D_120fps_heldout", "--heldout-fps", "120", "--out", $cell.native
        )
    $codes += $code
    if ($code -ne 0) {
        break
    }
    & $python scripts/research/token_grid.py collect --stage $Stage
}
& $python scripts/research/token_grid.py collect --stage $Stage --paper
$null = Write-DoneMarker -Path "runs/outputs/token_grid/DONE_$Stage.txt" -ExitCodes $codes
