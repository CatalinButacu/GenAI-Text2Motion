# Import-Module (Join-Path $PSScriptRoot "TrainingRun.psm1") -Force
Set-StrictMode -Version 3.0

function Enter-RepoRoot {
    param([Parameter(Mandatory = $true)][string]$StartDirectory)
    $root = $StartDirectory
    while ($root -and -not (Test-Path (Join-Path $root "pyproject.toml"))) {
        $root = Split-Path $root -Parent
    }
    if (-not $root) {
        throw "repo root (pyproject.toml) not found above $StartDirectory"
    }
    Set-Location $root
    $env:PYTHONPATH = "src"
    New-Item -ItemType Directory -Force "runs/outputs" | Out-Null
    return $root
}

function Get-ResumeFlag {
    param([Parameter(Mandatory = $true)][string]$ResumePath)
    if (Test-Path $ResumePath) {
        return "--resume"
    }
    return ""
}

function Test-RunComplete {
    param(
        [Parameter(Mandatory = $true)][string]$ResumePath,
        [Parameter(Mandatory = $true)][int]$Epochs,
        [string]$Python = ".\.venv\Scripts\python.exe"
    )
    if (-not (Test-Path $ResumePath)) {
        return $false
    }
    $read = "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=True, mmap=True)['epoch'] + 1)"
    $reached = & $Python -c $read $ResumePath
    if ($LASTEXITCODE -ne 0) {
        throw "cannot read the epoch from $ResumePath"
    }
    return ([int]$reached -ge $Epochs)
}

function Join-QuotedArguments {
    param([Parameter(Mandatory = $true)][AllowEmptyString()][string[]]$Arguments)
    $quoted = foreach ($argument in ($Arguments | Where-Object { $_ })) {
        if ($argument -match '[\s"]') {
            '"' + ($argument -replace '"', '\"') + '"'
        }
        else {
            $argument
        }
    }
    return ($quoted -join " ")
}

function Get-NewestHeartbeat {
    param([Parameter(Mandatory = $true)][datetime]$Since)
    return Get-ChildItem "runs/logs/train" -Recurse -Filter "heartbeat" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -ge $Since } |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
}

function __StopTrainingProcess([Diagnostics.Process]$Process) {
    $snapshot = @(Get-CimInstance Win32_Process -ErrorAction Stop)
    $ids = @($Process.Id)
    for ($index = 0; $index -lt $ids.Count; $index++) {
        $parentId = $ids[$index]
        $ids += @($snapshot | Where-Object { $_.ParentProcessId -eq $parentId } |
            ForEach-Object { [int]$_.ProcessId })
    }
    $stopped = @()
    foreach ($processId in $ids) {
        $alive = Get-CimInstance Win32_Process -Filter "ProcessId=$processId" -ErrorAction Stop
        if ($alive -and ($processId -ne $Process.Id -or -not $Process.HasExited)) {
            $original = $snapshot | Where-Object { $_.ProcessId -eq $processId }
            if ($original -and $original.CreationDate -ne $alive.CreationDate) {
                throw "refusing to stop reused PID $processId"
            }
            try {
                $stopped += Stop-Process -Id $processId -Force -PassThru -ErrorAction Stop
            }
            catch [Microsoft.PowerShell.Commands.ProcessCommandException] {
                Wait-Process -Id $processId -Timeout 10 -ErrorAction SilentlyContinue
                if (Get-CimInstance Win32_Process -Filter "ProcessId=$processId" -ErrorAction Stop) {
                    throw
                }
                Write-Host "Process $processId exited before termination"
            }
        }
    }
    foreach ($child in $stopped) {
        $child.WaitForExit()
        $child.Dispose()
    }
    $Process.WaitForExit()
}

function Invoke-TrainingStep {
    param(
        [Parameter(Mandatory = $true)][string]$Tag,
        [Parameter(Mandatory = $true)][AllowEmptyString()][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$LogFile,
        [double]$MaxHours = 72,
        [int]$StaleMinutes = 0,
        [string]$Python = ".\.venv\Scripts\python.exe",
        [int]$PollSeconds = 60,
        [int]$StaleExitCode = 124,
        [switch]$StreamLogs
    )
    $argumentLine = Join-QuotedArguments -Arguments (@("-u") + $Arguments)
    Write-Host "RUN ${Tag}: $Python $argumentLine"
    $started = Get-Date
    $process = Start-Process -FilePath $Python -ArgumentList $argumentLine -PassThru -NoNewWindow `
        -RedirectStandardOutput $LogFile -RedirectStandardError "$LogFile.err"
    $null = $process.Handle
    $reason = ""
    $stopCode = 124
    $readers = @()
    try {
        if ($StreamLogs) {
            foreach ($path in @($LogFile, "$LogFile.err")) {
                $absolutePath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($path)
                $stream = [IO.File]::Open($absolutePath, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
                $readers += [IO.StreamReader]::new($stream, [Text.Encoding]::UTF8)
            }
        }
        while (-not $process.WaitForExit($PollSeconds * 1000)) {
            foreach ($reader in $readers) {
                [Console]::Write($reader.ReadToEnd())
            }
            $hours = ((Get-Date) - $started).TotalHours
            if ($hours -ge $MaxHours) {
                $reason = "time budget of $MaxHours h reached"
                break
            }
            if ($StaleMinutes -le 0) {
                continue
            }
            $heartbeat = Get-NewestHeartbeat -Since $started
            $lastSign = if ($heartbeat) { $heartbeat.LastWriteTime } else { $started }
            $age = ((Get-Date) - $lastSign).TotalMinutes
            if ($age -ge $StaleMinutes) {
                $reason = "no heartbeat for $([math]::Round($age)) min"
                $stopCode = $StaleExitCode
                break
            }
        }
        if ($reason) {
            __StopTrainingProcess $process
        }
        foreach ($reader in $readers) {
            [Console]::Write($reader.ReadToEnd())
        }
        if ($reason) {
            $stamp = (Get-Date).ToUniversalTime().ToString("u")
            "$stamp  $Tag KILLED: $reason" | Out-File -Append "runs/outputs/GUARD_KILL.txt" -Encoding utf8
            Write-Host "KILLED ${Tag}: $reason"
            return $stopCode
        }
        $code = $process.ExitCode
        $elapsed = [math]::Round(((Get-Date) - $started).TotalHours, 2)
        Write-Host "EXIT ${Tag}: code $code after $elapsed h"
        return $code
    }
    finally {
        if (-not $process.HasExited) {
            __StopTrainingProcess $process
        }
        foreach ($reader in $readers) {
            $reader.Dispose()
        }
    }
}

function Write-DoneMarker {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][int[]]$ExitCodes
    )
    $failed = @($ExitCodes | Where-Object { $_ -ne 0 })
    if ($failed.Count -gt 0) {
        Write-Host "NOT DONE: $($failed.Count) step(s) failed; no marker at $Path"
        return $false
    }
    "done $((Get-Date).ToUniversalTime().ToString('u'))" | Out-File $Path -Encoding utf8
    Write-Host "DONE: marker written to $Path"
    return $true
}

function Assert-NoTokenizerTraining {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like "*train-tokenizer*" })
    if ($busy.Count -gt 0) {
        throw "a tokenizer trainer already runs (PID $($busy[0].ProcessId)); the 4 GB GPU fits one"
    }
}

function Invoke-TokenizerSweep {
    param(
        [Parameter(Mandatory = $true)][hashtable[]]$Variants,
        [Parameter(Mandatory = $true)][string]$DoneMarker,
        [int]$Epochs = 500,
        [double]$MaxHoursPerRun = 72
    )
    Assert-NoTokenizerTraining
    $codes = @()
    foreach ($variant in $Variants) {
        $stem = [IO.Path]::GetFileNameWithoutExtension($variant.name)
        $resume = "runs/checkpoints/tokenizer/${stem}_last.pt"
        if (Test-RunComplete -ResumePath $resume -Epochs $Epochs) {
            Write-Host "SKIP $stem (all $Epochs epochs are in $resume)"
            $codes += 0
            continue
        }
        $code = Invoke-TrainingStep -Tag "sweep_$stem" -LogFile "runs/outputs/sweep_$stem.log" `
            -MaxHours $MaxHoursPerRun -Arguments @(
                "-m", "text2motion.app.cli", "train-tokenizer", "--config", $variant.cfg,
                "--tokenizer", $variant.mech, "--epochs", "$Epochs", "--batch_size", "128",
                "--eval_every", "25", "--ckpt_name", $variant.name,
                (Get-ResumeFlag -ResumePath $resume)
            )
        $codes += $code
        if ($code -ne 0) {
            break
        }
    }
    return Write-DoneMarker -Path $DoneMarker -ExitCodes $codes
}

Export-ModuleMember -Function Enter-RepoRoot, Join-QuotedArguments, Get-ResumeFlag, Test-RunComplete, Invoke-TrainingStep, Write-DoneMarker, Invoke-TokenizerSweep, Assert-NoTokenizerTraining
