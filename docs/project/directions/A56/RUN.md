# T3–T5 | Evaluate the six checkpoints once

[Week plan](WEEK.md) · [Research record](HISTORY.md) · [Analysis](DECIDE.md)

Use Windows PowerShell at `D:\thesis` on the machine with the local models. Only step 7 launches an evaluation. Do not launch training. Recreate the variables in step 1 if you reopen the terminal.

## T3 | Check state and inputs

1. Confirm the folder, A56 task state and outputs.

```powershell
$root = 'D:\thesis'
$a = Join-Path $root 'docs\project\directions\A56'
$out = Join-Path $root 'runs\outputs\A56'
$python = Join-Path $root '.venv\Scripts\python.exe'
if ((Get-Location).Path -ne $root) { throw 'Open PowerShell at D:\thesis' }
git status --short
Import-Csv docs/project/epic_tasks.csv | Where-Object epic -eq A56 |
    Select-Object id,status,depends_on,evidence
Get-ChildItem $out -Filter 'evaluate*' | Select-Object Name,Length,LastWriteTime
Get-ChildItem $out -Filter '*-A*.json' | Select-Object Name,Length
Get-CimInstance Win32_Process | Where-Object {
    $_.Name -in 'powershell.exe','pwsh.exe','python.exe' -and
    $_.CommandLine -match 'A56[\\/](evaluate|adapt)\.(py|ps1)'
} | Select-Object ProcessId,ParentProcessId,CommandLine
```

2. Decide where to resume.

| Observation | Action |
| --- | --- |
| Matching process alive | Go to step 8. Record the PID. Never start a second copy. |
| Complete `evaluate-result.json` and monitor finished | Go to step 10. |
| Partial groups or stale monitor with no live process | See recovery below. The evaluator does not automatically resume. |
| No matching process or evaluation output | Continue to step 3. |

3. Check required local files. The launcher imports helpers from A50, A52 and A54. The registry helper also resolves A1 entries. Keep the existing virtual environment, offline CLIP cache and compiled Mamba kernel.

```powershell
$required = @(
    $python, "$a\evaluate.ps1", "$a\run.ps1", "$a\evaluate.py", "$a\report.py",
    "$root\runs\outputs\A34\T10\lock.json",
    "$root\runs\outputs\A34\view\Mean.npy", "$root\runs\outputs\A34\view\Std.npy",
    "$root\configs\studio_thesis.yaml", "$root\configs\generator\studio_a34\heading.yaml",
    "$root\docs\project\directions\A55\validation.csv", "$root\data\models\smplx_models"
)
foreach ($file in $required) {
    if (!(Test-Path -LiteralPath $file)) { throw "Missing $file" }
}
Select-String -Path configs/studio_thesis.yaml -Pattern 'a34-heading|a34-rvq|a1-'
Select-String -Path configs/generator/studio_a34/heading.yaml -Pattern 'heading_correction'
Get-ChildItem data/models/smplx_models -Recurse -Filter '*.npz' | Select-Object Name
```

4. Verify the four fine-tuned files and locked A34 assets. Stop on a mismatch.

```powershell
foreach ($version in 'A55','A56') {
    $dir = Join-Path $root "runs\outputs\$version"
    $r = Get-Content "$dir\adapt-result.json" -Raw | ConvertFrom-Json
    foreach ($name in 'mamba','transformer') {
        $hash = (Get-FileHash "$dir\$name.pt" -Algorithm SHA256).Hash
        if ($hash -ne $r.$name.sha256 -or $r.$name.clips -ne 670) {
            throw "$version $name failed verification"
        }
    }
}
$locked = (Get-Content runs/outputs/A34/T10/lock.json -Raw | ConvertFrom-Json).checkpoints
foreach ($name in 'rvq','mamba','transformer') {
    if ((Get-FileHash $locked.$name.path -Algorithm SHA256).Hash -ne $locked.$name.sha256) {
        throw "A34 $name failed verification"
    }
}
```

5. Check the stop marker, GPU and RAM. The wrapper requires 2 GB free VRAM and 4 GB free RAM and checks for competing processes. Do not disable guards or terminate unrelated processes. No simultaneous benchmark, timing test or other evaluation.

```powershell
if (Test-Path runs/logs/epic_runner/STOP) { throw 'Repository stop requested' }
nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv
(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
Get-Process python -ErrorAction SilentlyContinue | Select-Object Id,StartTime,CPU
```

6. Mark T3 done with the checks and date in `docs/project/epic_tasks.csv`. If the machine is busy, leave evaluation pending. The resource check must still pass at launch.

## T4 | Launch and monitor

7. Recheck step 1. Only the orchestrator runs this block once. Keep the printed log prefix. The 1,200-second guard is a ceiling. The [evaluation](evaluate.py) runs A34, A55 and A56 first for Mamba, then for Transformer. Each group yields 384 rows.

```powershell
if (Test-Path "$out\evaluate-result.json") { throw 'Result already present' }
if (Test-Path "$root\runs\logs\epic_runner\STOP") { throw 'Repository stop requested' }
$active = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -in 'powershell.exe','pwsh.exe','python.exe' -and
    $_.CommandLine -match 'A56[\\/](evaluate|adapt)\.(py|ps1)'
}
if ($active) { throw 'An A56 process is already active' }
$tag = Join-Path $out ('evaluate-monitor-' + (Get-Date -Format yyyyMMdd-HHmmss))
$p = Start-Process powershell.exe -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File $a\evaluate.ps1" -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$tag.log" -RedirectStandardError "$tag.err"
$p.Id | Set-Content "$tag.pid"
Write-Output "$tag PID $($p.Id)"
```

8. Mark T4 running after confirming the log or process. The monitor, launcher and actual Python PID can differ. Verify command lines because Windows can reuse PIDs. Check after roughly a minute, then when a model completes or an error appears. Read only short tails.

```powershell
Get-ChildItem $out -Filter 'evaluate*.pid' | ForEach-Object {
    $idValue = [int](Get-Content $_.FullName -First 1)
    Get-CimInstance Win32_Process -Filter "ProcessId = $idValue" |
        Select-Object ProcessId,Name,CommandLine
}
foreach ($pattern in 'evaluate-*_v2.log','evaluate-*_v2.err','evaluate-monitor-*.err') {
    $last = Get-ChildItem $out -Filter $pattern | Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if ($last) { Get-Content $last.FullName -Tail 5 }
}
Get-ChildItem $out -Filter '*-A*.json' | Select-Object Name,Length,LastWriteTime
```

9. If the original session remains open, use `$p.WaitForExit()` and check `$p.ExitCode`. After a restart, inspect the monitor logs and verify the aggregate. The printed model summaries only cover negated prompts.

## T5 | Verify the output before analysis

10. Confirm all six files match the aggregate. Check IDs, unique rows, prompt assignments and body samples with the read-only commands below.

```powershell
$data = Get-Content "$out\evaluate-result.json" -Raw | ConvertFrom-Json
if (@($data.PSObject.Properties).Count -ne 6) { throw 'Expected six groups' }
$reference = $null
foreach ($m in 'mamba','transformer') {
    foreach ($v in 'A34','A55','A56') {
        $key = "$m-$v"
        $g = $data.$key
        $part = Get-Content "$out\$key.json" -Raw | ConvertFrom-Json
        if (($part | ConvertTo-Json -Depth 10 -Compress) -ne ($g | ConvertTo-Json -Depth 10 -Compress)) { throw "$key mismatch" }
        if ($g.rows.Count -ne 384) { throw "$key row count" }
        $draws = @($g.rows | Group-Object seed)
        if ($draws.Count -ne 64) { throw "$key seed count" }
        foreach ($d in $draws) {
            $pairs = ($d.Group | ForEach-Object { "$($_.negative)-$($_.action)" } | Sort-Object) -join ','
            if ($pairs -ne '0-stand,0-turn,0-walk,1-stand,1-turn,1-walk') { throw "$key incomplete pair" }
            if (@($d.Group.variant | Sort-Object -Unique).Count -ne 1) { throw "$key variant mismatch" }
        }
        $mapping = ($g.rows | ForEach-Object { "$($_.seed)-$($_.variant)" } | Sort-Object -Unique) -join ','
        if ($reference -and $mapping -ne $reference) { throw "$key seed assignment" }
        $reference = $mapping
        foreach ($i in 0,1) {
            if (@($g.rows | Where-Object variant -eq $i).Count -ne 192) { throw "$key variant count" }
        }
        if ($v -eq 'A56') {
            if ($g.fits.Count -ne 9) { throw "$key mesh count" }
            foreach ($action in 'turn','walk','stand') {
                $bodies = @($g.fits | Where-Object action -eq $action)
                if ((($bodies.body | Sort-Object) -join ',') -ne 'female,male,neutral') { throw "$key $action bodies" }
                foreach ($fit in $bodies) {
                    if ($fit.model -ne $m -or $null -eq $fit.cm -or [double]::IsNaN([double]$fit.cm) -or [double]::IsInfinity([double]$fit.cm) -or [double]$fit.cm -lt 0) { throw "$key fit error" }
                }
            }
        } elseif ($g.fits.Count -ne 0) { throw "$key unexpected body fit" }
    }
}
```

11. Record T4 and T5 separately. T4 evidence is the aggregate and six group counts. T5 evidence is the 18 samples, body names and fit-error range. Each sample covers frames 36 through 43 of the first negated draw per action for each A56 model. These checks cover mesh integrity only. Continue to [T6](DECIDE.md).

## Recovery

| Situation | Next action |
| --- | --- |
| Missing file or hash mismatch | Recheck the root, original archive and local drive. Keep existing artifacts intact. Record the exact path. |
| STOP, low RAM or busy GPU | Do not remove the marker or bypass the guard. Wait for availability. |
| No progress after launch | Read the newest monitor error, Python error and guard logs. Verify any Python child before retrying. |
| CLIP or import error | Confirm the wrapper used the local environment, offline flags, cached model and helper paths. |
| Interrupted after some groups | Preserve partial JSON and logs. The script starts at the beginning and can overwrite groups. Rebuild the aggregate only from six complete, verified groups of the same protocol. For fewer groups, add a verified partial-resume path before relaunching. Never merge across different prompts, seeds, weights or protocols. |
| Report fails with valid raw data | Repair the report or input path and rerun only the CPU report. |
| Same criterion fails twice, claim changes or budget would be exceeded | Record both attempts where applicable. Stop at the owner decision in AGENTS.md. |
