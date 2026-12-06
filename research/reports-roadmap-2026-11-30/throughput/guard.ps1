# guard.ps1 - shared free-RAM guard for chain-b / chain-c (scratch). Threshold 1500 MB available.
$script:GuardMB = 1500
function AvailMB { [int](Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue }
# Start a process and poll it; kill it (own job only) if available RAM drops below the threshold or it runs past $TimeoutS.
# Returns a hashtable: rc, wall_s, peak_ws_mb, aborted (''|'ram'|'timeout'), min_avail_mb, read_bytes, read_ops
function GuardedRun($exe, $argList, $out, $err, $aff, $TimeoutS) {
  $r = @{ rc = $null; wall_s = 0; peak_ws_mb = 0; aborted = ''; min_avail_mb = (AvailMB); read_bytes = 0; read_ops = 0 }
  $sw = [Diagnostics.Stopwatch]::StartNew()
  $p = Start-Process $exe -ArgumentList $argList -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
  $null = $p.Handle; try { $p.PriorityClass = 'BelowNormal'; if ($aff) { $p.ProcessorAffinity = [IntPtr]$aff } } catch {}
  while (-not $p.HasExited) {
    Start-Sleep -Milliseconds 1000
    try { $p.Refresh(); $w = $p.PeakWorkingSet64 / 1MB; if ($w -gt $r.peak_ws_mb) { $r.peak_ws_mb = [int]$w }
          $ci = Get-CimInstance Win32_Process -Filter "ProcessId=$($p.Id)"; if ($ci) { $r.read_bytes = $ci.ReadTransferCount; $r.read_ops = $ci.ReadOperationCount } } catch {}
    $a = AvailMB; if ($a -lt $r.min_avail_mb) { $r.min_avail_mb = $a }
    if ($a -lt $script:GuardMB) { try { $p.Kill() } catch {}; $r.aborted = 'ram'; break }
    if ($sw.Elapsed.TotalSeconds -gt $TimeoutS) { try { $p.Kill() } catch {}; $r.aborted = 'timeout'; break }
  }
  $p.WaitForExit(); $r.rc = $p.ExitCode; $r.wall_s = [math]::Round($sw.Elapsed.TotalSeconds, 1); return $r
}
