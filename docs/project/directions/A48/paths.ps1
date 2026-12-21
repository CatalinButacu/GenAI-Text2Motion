$ErrorActionPreference = 'Stop'
$root = 'D:\thesis'
$out = Join-Path $root 'runs\outputs\A48'
$limit = 960
$summary = 'paths-result.json'
if (Test-Path "$out\paths-result.json") { throw 'Result already recorded' }
if (Test-Path "$root\runs\logs\epic_runner\STOP") { throw 'Repository stop marker present' }
$marker = "$root\runs\outputs\GUARD_KILL.txt"
if (Test-Path $marker) { Get-Content $marker -Tail 4 }
$vram = & nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits
if ($LASTEXITCODE -ne 0 -or [int]$vram -lt 2048) { throw "Insufficient free GPU memory: $vram MiB" }
$ram = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory
if ($ram -lt 4MB) { throw "Insufficient free RAM: $ram KiB" }
$busy = & nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits
if ($LASTEXITCODE -ne 0) { throw 'Unable to list GPU processes' }
$desktop = @('brave','SourceTree','ArmouryCrateKeyControl','Notepad++')
foreach ($line in $busy) {
    if ($line -match '^\s*[0-9]+\s*$') {
        $process = Get-Process -Id ([int]$line) -ErrorAction SilentlyContinue
        if ($process -and $process.Path -eq (Join-Path $env:SystemRoot "explorer.exe")) { continue }
        if ($process -and $desktop -notcontains $process.ProcessName) {
            throw "Another GPU process is active: $line ($($process.ProcessName))"
        }
    } elseif ($line -and $line -ne 'No running processes found') {
        throw "Unexpected GPU process report: $line"
    }
}
Write-Output "Preflight: $vram MiB GPU and $ram KiB RAM free"
$tag = "paths-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '_v2'
$env:A37_TAG = $tag
$env:PYTHONPATH = "$root\docs\project\directions\A39;$root\docs\project\directions\A40;$root\docs\project\directions\A41;$root\docs\project\directions\A42;$root\docs\project\directions\A45;$root\docs\project\directions\A46;$root\docs\project\directions\A47;$root\src;$root"
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTORCH_ALLOC_CONF = 'roundup_power2_divisions:4'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$clock = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process -FilePath "$root\.venv\Scripts\python.exe" -ArgumentList "$PSScriptRoot\paths.py" `
    -WorkingDirectory $root -RedirectStandardOutput "$out\$tag.log" `
    -RedirectStandardError "$out\$tag.err" -PassThru -WindowStyle Hidden
$null = $p.Handle
$p.Id | Set-Content "$out\$tag.launch.pid"
Write-Output "$tag launcher PID $($p.Id)"
$guard = $null
while (-not $p.HasExited) {
    if ($null -eq $guard -and (Test-Path "$out\$tag.pid")) {
        $target = [int](Get-Content "$out\$tag.pid")
        $hours = ([Math]::Max(1, $limit - $clock.Elapsed.TotalSeconds) / 3600.0).ToString([Globalization.CultureInfo]::InvariantCulture)
        $guard = Start-Process powershell.exe -ArgumentList @(
            '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "$root\scripts\training\local_guard.ps1",
            '-TargetPid', $target, '-StaleMinutes', 0, '-MaxHours', $hours, '-PollSeconds', 2
        ) -WorkingDirectory $root -RedirectStandardOutput "$out\$tag.guard.log" `
            -RedirectStandardError "$out\$tag.guard.err" -PassThru -WindowStyle Hidden
    }
    if ($clock.Elapsed.TotalSeconds -ge $limit) {
        $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $($p.Id)"
        foreach ($child in $children) {
            if ($child.CommandLine -and $child.CommandLine.Contains("$PSScriptRoot\paths.py")) {
                Stop-Process -Id $child.ProcessId -Force -ErrorAction SilentlyContinue
            }
        }
        if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
        throw "$tag exceeded $limit seconds"
    }
    Start-Sleep -Seconds 2
    $p.Refresh()
}
$p.WaitForExit()
Write-Output "$tag elapsed $([Math]::Round($clock.Elapsed.TotalSeconds, 1)) seconds"
Get-Content "$out\$tag.log" -Tail 8
if ($p.ExitCode -ne 0) {
    Get-Content "$out\$tag.err" -Tail 20
    throw "$tag exited with code $($p.ExitCode)"
}
if (-not (Test-Path "$out\$summary")) { throw "$tag did not produce $summary" }
