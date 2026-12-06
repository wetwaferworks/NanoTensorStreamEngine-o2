# NOT LAUNCHED. Roadmap item 1 driver (Data, 2026-11-30). Waiting for JD's CPU-profiling window to close.
# Runs from the scratch root, one job at a time, BelowNormal, affinity cores 0-3 (0xF).
# Logs wall time and peak working set per job (TheWorkstation i5-12450H) to data\fidelity\runs\r30.log.
# Skips a job when data\fidelity\runs\r30-NAME.done exists (resume after interrupt).
$ErrorActionPreference = 'Stop'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$runs = 'data\fidelity\runs'; $log = "$runs\r30.log"
$only = Get-Content 'reports-roadmap-2026-11-30\fidelity\work\m2-only.txt' -Raw
$S = 'build\fidelity\fid-sigma.exe'; $Q = 'build\fidelity\fid-quant.exe'; $D = 'build\fidelity\fid-distill.exe'; $A = 'build\fidelity\nq2-infer-lab-std.exe'
$E = '--teacher data\fidelity\text\eval-all.ids --gammas 6,1.5,-1.5 --ref data\fidelity\ref\eval-raw.f32'
$jobs = @(
 @('tc-L20-t1', $S, "--dir data\fidelity\variants\sw-L20 $E --max-seqs 1 --threads 1 --out $runs\r30-tc-L20-t1.tsv"),
 @('tc-L20-t4', $S, "--dir data\fidelity\variants\sw-L20 $E --max-seqs 1 --threads 4 --out $runs\r30-tc-L20-t4.tsv"),
 @('anchor-raw-t4', $A, "--dir sigma-3b --ids 1 --tokens 1 --steps 1 --threads 4"),
 @('sw-L20.e', $S, "--dir data\fidelity\variants\sw-L20 $E --max-seqs 4 --threads 4 --out $runs\sw-L20.tsv"),
 @('sw-L20.rm', 'rm', 'data\fidelity\variants\sw-L20')
)
foreach ($L in 21..25) {
 $jobs += ,@("sw-L$L.q", $Q, "--model sigma-3b --out data\fidelity\variants\sw-L$L --report $runs\sw-L$L.quant.tsv --hess data\fidelity\hess --from-state data\fidelity\states\m1-8 --only encoder.layers.$L. --threads 4")
 $jobs += ,@("sw-L$L.e", $S, "--dir data\fidelity\variants\sw-L$L $E --max-seqs 4 --threads 4 --out $runs\sw-L$L.tsv")
 $jobs += ,@("sw-L$L.rm", 'rm', "data\fidelity\variants\sw-L$L")
}
$jobs += @(
 @('m2-plan', 'py', 'reports-roadmap-2026-11-30\fidelity\work\build-m2-plan.py 2 reports-roadmap-2026-11-30\fidelity\work'),
 @('m2-2.q', $Q, "--model sigma-3b --out data\fidelity\variants\m2-2 --report $runs\m2-2.quant.tsv --hess data\fidelity\hess --from-state data\fidelity\states\m1-8 --only ONLY --threads 4"),
 @('m2-2.e', $S, "--dir data\fidelity\variants\m2-2 $E --threads 4 --out $runs\m2-2.tsv"),
 @('m2-2.rm', 'rm', 'data\fidelity\variants\m2-2'),
 @('m1-4r.q', $Q, "--model sigma-3b --out data\fidelity\variants\m1-4r --report $runs\m1-4r.quant.tsv --hess data\fidelity\hess --from-state data\fidelity\states\m1-4 --threads 4"),
 @('m1-4r.e', $S, "--dir data\fidelity\variants\m1-4r $E --threads 4 --out $runs\m1-4r.tsv"),
 @('m1-4r.rm', 'rm', 'data\fidelity\variants\m1-4r'),
 @('m5-4.d', $D, "--dir sigma-3b --state data\fidelity\states\m1-4 --teacher data\fidelity\text\calib-all.ids --ref data\fidelity\ref\calib-raw.f32 --gammas 6,3,0,-3 --steps 8 --batch 4 --out-state data\fidelity\states\m5-4 --log $runs\m5-4.distill.log --threads 4"),
 @('m5-4.q', $Q, "--model sigma-3b --out data\fidelity\variants\m5-4 --report $runs\m5-4.quant.tsv --hess data\fidelity\hess --from-state data\fidelity\states\m5-4 --threads 4"),
 @('m5-4.e', $S, "--dir data\fidelity\variants\m5-4 $E --threads 4 --out $runs\m5-4.tsv"),
 @('m5-4.rm', 'rm', 'data\fidelity\variants\m5-4'),
 @('anchor-raw-t1', $A, "--dir sigma-3b --ids 1 --tokens 1 --steps 1 --threads 1")
)
function Log($t) { Add-Content $log ("[{0:yyyy-MM-dd HH:mm:ss}] {1}" -f (Get-Date), $t) }
foreach ($j in $jobs) {
 $n, $exe, $a = $j
 if (Test-Path "$runs\r30-$n.done") { continue }
 if ($exe -eq 'rm') { $full=[IO.Path]::GetFullPath($a); $root=[IO.Path]::GetFullPath('data\fidelity\variants'); if ($full.StartsWith($root+'\') -and (Test-Path $full)) { Remove-Item -Recurse -Force $full }; New-Item -ItemType File "$runs\r30-$n.done" | Out-Null; Log "$n removed $a"; continue }
 if ($exe -eq 'py') { python $a.Split(' ') | Out-Null; New-Item -ItemType File "$runs\r30-$n.done" | Out-Null; Log "$n built"; continue }
 $a = $a -replace 'ONLY', (Get-Content 'reports-roadmap-2026-11-30\fidelity\work\m2-only.txt' -Raw).Trim()
 if ($a -match '--out (data\\fidelity\\variants\\\S+)') { New-Item -ItemType Directory -Force $Matches[1] | Out-Null }
 if ($a -match '--out-state (\S+)') { New-Item -ItemType Directory -Force $Matches[1] | Out-Null }
 Log "$n start: $exe $a"
 $sw = [Diagnostics.Stopwatch]::StartNew()
 $p = Start-Process -FilePath $exe -ArgumentList $a -RedirectStandardOutput "$runs\r30-$n.out" -RedirectStandardError "$runs\r30-$n.err" -NoNewWindow -PassThru
 $null = $p.Handle  # cache the handle so ExitCode is not blank (PARKED-2026-11-28 note)
 try { $p.ProcessorAffinity = [IntPtr]0xF; $p.PriorityClass = 'BelowNormal' } catch { Log "  affinity/priority failed: $_" }
 $peak = 0; $nt = 0
 while (-not $p.HasExited) { Start-Sleep 5; try { $p.Refresh(); if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 }; $nt = [Math]::Max($nt, $p.Threads.Count) } catch {} }
 $p.WaitForExit(); $rc = $p.ExitCode
 Log ("{0} exit {1} after {2:N0} s, peak working set {3:N0} MB, max OS threads {4} (TheWorkstation i5-12450H, cores 0-3)" -f $n, $rc, $sw.Elapsed.TotalSeconds, ($peak/1MB), $nt)
 if ($rc -eq 0) { New-Item -ItemType File -Force "$runs\r30-$n.done" | Out-Null } else { Log "  stopped: nonzero exit"; break }
}
Log 'r30 driver finished'

