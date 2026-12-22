# T6–T9 | From raw results to the next decision

[Week plan](WEEK.md) · [Research record](HISTORY.md) · [Run and verify](RUN.md)

## T6 | Build and audit the tables

1. Confirm the T4 aggregate and T5 sample checks. Restore the PowerShell variables from RUN.md step 1 if needed. Run only the CPU report. It reads the A56 raw files and A55's existing validation table.

```powershell
if (!(Test-Path "$out\evaluate-result.json")) { throw 'Complete T4 first' }
& $python "$a\report.py"
if ($LASTEXITCODE -ne 0) { throw 'Report failed' }
$expected = @{ 'scores.csv'=12; 'paired.csv'=40; 'trials.csv'=2304; 'fits.csv'=18; 'validation.csv'=6 }
foreach ($name in $expected.Keys) {
    $count = @(Import-Csv (Join-Path $a $name)).Count
    if ($count -ne $expected[$name]) { throw "$name unexpected row count $count" }
}
```

2. Inspect the small tables. Never paste all the raw observations into a model.

```powershell
Import-Csv "$a\scores.csv" | Format-Table model,negative,version,n,turn,walk,stand,both,walk_degrees,stand_degrees
Import-Csv "$a\paired.csv" | Where-Object { $_.negative -eq '1' -and $_.reference -eq 'A34' } |
    Format-Table model,metric,change,low,high,exact_p
Import-Csv "$a\validation.csv" | Format-Table model,version,fid,top1,skate
Import-Csv "$a\fits.csv" | Measure-Object cm -Minimum -Maximum
```

3. Recompute the main count from the raw rows for **every** score row. Use the same draw for both actions. Never multiply separate success rates to estimate joint success.

```powershell
$trials = Import-Csv "$a\trials.csv"
foreach ($s in (Import-Csv "$a\scores.csv")) {
    $part = @($trials | Where-Object {
        $_.model -eq $s.model -and $_.version -eq $s.version -and $_.negative -eq $s.negative
    })
    $both = 0
    foreach ($draw in ($part | Group-Object seed)) {
        $turn = $draw.Group | Where-Object action -eq 'turn'
        $walk = $draw.Group | Where-Object action -eq 'walk'
        $both += [int]$turn.hit * [int]$walk.hit
    }
    if ($part.Count -ne 192 -or $both -ne [int]$s.both) { throw 'Joint count mismatch' }
    foreach ($action in 'turn','walk','stand') {
        $rows = @($part | Where-Object action -eq $action)
        $hits = @($rows | Where-Object hit -eq '1').Count
        $drift = ($rows | ForEach-Object { [Math]::Abs([double]$_.angle) } | Measure-Object -Average).Average
        $field = $action + '_degrees'
        if ($hits -ne [int]$s.$action -or [Math]::Abs($drift - [double]$s.$field) -gt 0.0001) { throw "Check $field" }
    }
}
```

4. Check the units. `negative=0` is affirmative, `negative=1` is negated. Each model and version uses 64 draws, 32 per prompt family. Each draw produces six four-second motions. The same seeds recur across model, version and cue. The 2,304 rows are dependent. Both families share the same trained checkpoint. There are no independent training-seed replications.

5. Read the actual strings in [evaluate.py](evaluate.py). A turn requires at least 90° net shoulder rotation with speed below 0.5 m/s. Walk requires forward velocity above 0.5 and below 2.0 m/s. Stand requires horizontal speed below 0.30 m/s. Heading drift is the mean absolute net change in degrees. A walk can pass its speed check while drifting. Report both quantities.

6. Verify the comparison direction. Each `paired.csv` change is A56 minus its named reference. For binary hits the difference is a proportion. Multiply by 100 for percentage points. For drift a negative difference favors A56. The script uses 20,000 paired bootstrap resamples and two-sided exact McNemar tests on discordant binary outcomes. These intervals and p-values are exploratory and unadjusted. Report uncertainty alongside the observed difference. A wide interval crossing zero leaves the direction uncertain.

## T7 | Decide separately for each architecture

7. Make one small comparison table for Mamba and one for Transformer. Use A34 with corrected decoding as the primary reference. Use A55 to check whether the caption intervention helped relative to the preceding training recipe. Use the cached validation scores from the same corrected protocol. Do not mix in historical uncorrected scores.

8. Answer in this order.

   - Did more matched negated pairs pass both the turn and walk checks?
   - Did explicit turns improve without losing walk success? Did stand success hold?
   - Did walking and standing drift stay at or below the corrected parent's values, separately?
   - Did affirmative instructions retain their behavior? Does the finding hold in each family? For family-level checks group `trials.csv` by `variant`, using 32 draws per family.
   - Did FID, text retrieval and sliding support the same conclusion? The pre-evaluation evidence already shows regressions. Describe those even if joint success improves.
   - Did all three SMPL-X bodies produce finite moving meshes? Treat this as a separate compatibility result.

9. Record the observed trade-off. Do not reward a smaller negation gap if the model simply stops moving or fails to turn. A56 changes both caption scheduling and a contrast penalty, so the two effects are not independently identified. A55 and A56 use a single training seed. Two sentence families do not establish general language understanding.

10. Keep Studio and the paper archive unchanged. If both families improve with preserved stability and quality, propose a broader independent confirmation before promotion. If turns improve but drift rises, propose isolating the drift problem. If joint success does not improve, propose a matched ablation separating caption augmentation from contrastive loss. If one architecture benefits, report that asymmetry. Select one next question from the observed evidence. No A57 launch without owner approval.

## T8 | Write an experiment-led English draft

11. Create `docs/project/directions/A56/CASE_STUDY.md` after verification. Aim for one page that can fit within the 40-page dissertation. Keep it separate from the frozen submission.

12. Use a short title, one question, a methods paragraph, a table, a results paragraph and two limitations. State the common parent, frozen tokenizer, corrected decoder, matched seeds, 64 draws per form and 32 per family. Include a short example of the two opposite instructions.

13. In each table row show architecture, version, negated joint hits out of 64, explicit turns, walk hits, walk drift and standing drift. Include the affirmative comparison in the paragraph or a second compact panel. Cite the local scores, paired contrasts and validation CSVs next to claims. Use counts and units. Do not invent placeholders for missing numbers.

14. End with a decision and one question for the next experiment. Do not claim that heading reconstruction success proves generation quality, that a short mesh sample proves live performance, or that a kinematic proxy guarantees semantic correctness.

## T9 | Verify and close

15. Run the focused checks from the root. Reuse the local environment. The existing Pyright file is local to this workstation. Inspect its extra paths if imports fail.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $python -m pytest -q tests/studio tests/tokenization/test_heading_correction.py --basetemp="$out\check-$(Get-Date -Format yyyyMMddHHmmss)"
& .\.venv\Scripts\ruff.exe check $a
& $python -m pyright --pythonpath $python --project "$out\pyright.json" docs/project/directions/A56/*.py
& $python scripts/maintenance/check_problems.py --check
```

16. Update one line per task in `docs/project/epic_tasks.csv`. Link measured evidence and record any failed check. Mark A56 done in `epics.csv` once the study is complete. A negative scientific result can complete the study. A missing evaluation cannot.

17. Check `git status --short` and review the exact diff. Commit only the A56 sources, tracked tables, draft and relevant project rows. Leave unrelated edits intact. Keep weights, logs, raw JSON and full transcripts local. Never push or rewrite history.

18. Update `CURRENT.md`, `STATUS.md` and `handoff/studio-power.md`. Include the task, commit, evidence, PID or no active job, next action, finish criterion and pending owner decision in under 150 words. Finish the chat with the verdict for each model, the most important number, the remaining risk and one proposed next step.
