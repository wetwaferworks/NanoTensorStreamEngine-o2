# r31-run.ps1 - SN_XS_SEQSCAN (buffered + FILE_FLAG_SEQUENTIAL_SCAN) and SN_XS_DIRECT (unbuffered, aligned, overlapped 2 MiB @ QD 8)
# A/B against flags-off on TheWorkstation i5-12450H. One flag at a time. Scratch only.
# 1) build sn-engine-r31.exe + test_sn_dread.exe into throughput\r31 (supernemo\sn-engine.exe is not touched)
# 2) test_sn_dread: logic + read-only real-pack check (every read site, every mode, bit-identical to flags-off)
# 3) (a) baseline, flags off: 4 new tokens, --cache-mb 1024, 8 threads twice, then 1 thread; plus flags-off 4 threads
# 4) each flag alone at 1/4/8 threads: full token SHA-256 must equal flags-off; bytes read per prefill / per token, then tok/s
# typeperf logs memory + disk counters once per second to r31\counters.csv for the whole chain; per-run process read bytes
# are sampled once per second to r31\<run>.io.csv (unix ms, bytes) to split load / prefill / decode bytes.
# Guard (guard2): kill own job only if Pages Output/sec > 500 for 5 s straight, or Available < floor.
#   floor = 750 MB while JD is off the machine; 1500 MB if a user session is active (input within 300 s) or a game runs.
#   Pages Input/sec is logged but never trips (Chief: 120k-265k/s on the pack is reads, not swap).
param([switch]$SkipBuild, [switch]$SkipBaseline, [switch]$SkipFlags, [string]$Runs = 'off-t8,seq-t8,seq-t4,seq-t1,dir-t8,dir-t4,dir-t1', [switch]$NoCounters, [string]$ExeName = 'sn-engine-r31.exe', [int]$CacheMb = 1024, [switch]$StopOnAbort)
$ErrorActionPreference = 'Continue'
$R = 'D:\scratch\ntse-o2-2026-11-27'; $W = "$R\reports-roadmap-2026-11-30\throughput"; $D = "$W\r31"; $L = "$D\r31.log"
New-Item -ItemType Directory -Force $D | Out-Null
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$P = 'D:\models\nemotron-3.5-super-vl-nanotensor\nemotron-3.5-super-vl'; $CK = 'D:\models\nemotron-3.5-super-vl-120b-a12b-bf16\original'
$EXE = "$D\$ExeName"; $TEST = "$D\test_sn_dread.exe"
$PROMPT = 'List the eight planets of the solar system in order from the Sun, separated by commas.'
$R7 = 0.183
foreach ($v in 'SN_XS_BIGREAD','SN_XS_READAHEAD','SN_XS_OVERLAP','SN_XS_DIRECT','SN_XS_DIRECT_QD','SN_XS_SEQSCAN','SN_XS_PREAD','SN_XS_PREAD_QD','SN_PROF') { Remove-Item "env:$v" -ErrorAction SilentlyContinue }
function Log($s) { Add-Content $L ("[{0:HH:mm:ss}] {1}" -f (Get-Date), $s) }

# ---------------------------------------------------------------- guard2
Add-Type -Name LI -Namespace R31 -MemberDefinition '[StructLayout(LayoutKind.Sequential)] public struct L { public uint cb; public uint t; } [DllImport("user32.dll")] public static extern bool GetLastInputInfo(ref L l);' -ErrorAction SilentlyContinue
$script:GAMES = 'javaw','java','Minecraft*','MinecraftLauncher','steam','EpicGamesLauncher','RobloxPlayerBeta','FortniteClient*','*-Win64-Shipping'
function IdleS { $l = New-Object R31.LI+L; $l.cb = 8; if ([R31.LI]::GetLastInputInfo([ref]$l)) { $now = [int64][BitConverter]::ToUInt32([BitConverter]::GetBytes([Environment]::TickCount), 0); $d = $now - [int64]$l.t; if ($d -lt 0) { $d += 4294967296 }; return [int]($d / 1000) } return 99999 }
function GameOn { [bool](Get-Process -Name $script:GAMES -ErrorAction SilentlyContinue) }
function FloorMB { if ((IdleS) -lt 300 -or (GameOn)) { 1500 } else { 750 } }
function MemNow { $m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory; @{ avail = [int]$m.AvailableMBytes; pout = [int64]$m.PagesOutputPersec; pin = [int64]$m.PagesInputPersec } }
# returns rc, wall_s, peak_ws_mb, aborted (''|'floor'|'pageout'|'timeout'|'nostart'), min_avail_mb, floor_mb, max_pout, max_pin, read_bytes, read_ops
function GuardedRun2($exe, $argList, $out, $err, $aff, $TimeoutS, $ioCsv) {
  $m0 = MemNow; $fl = FloorMB
  $r = @{ rc = $null; wall_s = 0; peak_ws_mb = 0; aborted = ''; min_avail_mb = $m0.avail; floor_mb = $fl; max_pout = 0; max_pin = 0; read_bytes = 0; read_ops = 0 }
  if ($m0.avail -lt $fl + 250) { $r.aborted = 'nostart'; return $r }
  $sw = [Diagnostics.Stopwatch]::StartNew(); $hot = 0
  if ($ioCsv) { Set-Content $ioCsv ("start_ms,{0},0" -f [DateTimeOffset]::Now.ToUnixTimeMilliseconds()) }
  $p = Start-Process $exe -ArgumentList $argList -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
  $null = $p.Handle; try { $p.PriorityClass = 'BelowNormal'; if ($aff) { $p.ProcessorAffinity = [IntPtr]$aff } } catch {}
  while (-not $p.HasExited) {
    Start-Sleep -Milliseconds 1000
    try { $p.Refresh(); $w = $p.PeakWorkingSet64 / 1MB; if ($w -gt $r.peak_ws_mb) { $r.peak_ws_mb = [int]$w }
          $ci = Get-CimInstance Win32_Process -Filter "ProcessId=$($p.Id)"; if ($ci) { $r.read_bytes = $ci.ReadTransferCount; $r.read_ops = $ci.ReadOperationCount
            if ($ioCsv) { Add-Content $ioCsv ("{0},{1},{2}" -f [DateTimeOffset]::Now.ToUnixTimeMilliseconds(), $ci.ReadTransferCount, $ci.ReadOperationCount) } } } catch {}
    $m = MemNow; $fl = FloorMB; if ($fl -gt $r.floor_mb) { $r.floor_mb = $fl }
    if ($m.avail -lt $r.min_avail_mb) { $r.min_avail_mb = $m.avail }
    if ($m.pout -gt $r.max_pout) { $r.max_pout = $m.pout }; if ($m.pin -gt $r.max_pin) { $r.max_pin = $m.pin }
    if ($m.pout -gt 500) { $hot++ } else { $hot = 0 }
    if ($m.avail -lt $fl) { try { $p.Kill() } catch {}; $r.aborted = 'floor'; break }
    if ($hot -ge 5) { try { $p.Kill() } catch {}; $r.aborted = 'pageout'; break }
    if ($sw.Elapsed.TotalSeconds -gt $TimeoutS) { try { $p.Kill() } catch {}; $r.aborted = 'timeout'; break }
  }
  $p.WaitForExit(); if ($ioCsv) { Add-Content $ioCsv ("end_ms,{0},0" -f [DateTimeOffset]::Now.ToUnixTimeMilliseconds()) }
  $r.rc = $p.ExitCode; $r.wall_s = [math]::Round($sw.Elapsed.TotalSeconds, 1); return $r
}

# ---------------------------------------------------------------- build
if (-not $SkipBuild) {
  $env:Path = 'C:\msys64\ucrt64\bin;' + $env:Path
  $F = '-O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -D_POSIX_C_SOURCE=200809L -ffp-contract=off' -split ' '
  Push-Location "$R\supernemo"; $Lx = '..\littlenemo\src'
  $o1 = & gcc @F -o $EXE src\sn_engine.c src\sn_model.c src\sn_pack.c src\sn_dread.c src\sn_pqk.c src\sn_moe.c src\sn_vision.c src\sn_image.c src\sn_gemm.c src\sn_cuda.c "$Lx\mamba.c" "$Lx\attn.c" "$Lx\pool.c" "$Lx\tokenizer.c" "$Lx\json.c" -lm -lpsapi 2>&1; $rc1 = $LASTEXITCODE
  $o2 = & gcc @F -o $TEST tests\test_sn_dread.c src\sn_dread.c src\sn_pack.c src\sn_pqk.c -lm 2>&1; $rc2 = $LASTEXITCODE
  Pop-Location
  Log "BUILD sn-engine-r31 rc=$rc1 test_sn_dread rc=$rc2 $(($o1 + $o2) -join ' | ')"
  if ($rc1 -ne 0 -or $rc2 -ne 0) { Log 'STOP: build failed'; exit 1 }
  Log ("BUILD sha256_16 engine={0} test={1}" -f (Get-FileHash $EXE).Hash.Substring(0,16).ToLower(), (Get-FileHash $TEST).Hash.Substring(0,16).ToLower())
}

# ---------------------------------------------------------------- read-path unit test on the real pack (read-only)
$testOk = $true
if (-not $SkipFlags) {
  $r = GuardedRun2 $TEST @('--pack', $P, "$P.shapes.tsv", '6') "$D\test.out" "$D\test.err" 0xFF 900 $null
  Log ("TEST test_sn_dread --pack (6 sets x 6 flag modes) rc={0} wall_s={1} min_avail_MB={2} floor_MB={3} max_pout={4} aborted={5}" -f $r.rc, $r.wall_s, $r.min_avail_mb, $r.floor_mb, $r.max_pout, $r.aborted)
  Get-Content "$D\test.out", "$D\test.err" | ? { $_ -match 'logic:|PASSED|FAILED|MISMATCH|FAIL |not available|cannot' } | % { Add-Content $L "  $_" }
  if ($r.rc -ne 0) { $testOk = $false; Log 'STOP flag runs: read-path test did not pass' }
}

# ---------------------------------------------------------------- engine runs
$script:res = @()
function Run($name, $t, $aff, $flags) {
  $q = & "$W\quiet.ps1" 3; Add-Content $L $q
  foreach ($k in $flags.Keys) { Set-Item "env:$k" $flags[$k] }
  $a = @('--pack', $P, '--shapes', "$P.shapes.tsv", '--config', "$CK\config.json", '--tokenizer', "$CK\tokenizer.json", '--max-new', '4', '--threads', "$t", '--below-normal', '--cache-mb', "$CacheMb", '--ask', "`"$PROMPT`"")
  $r = GuardedRun2 $EXE $a "$D\$name.out" "$D\$name.err" $aff 2400 "$D\$name.io.csv"
  foreach ($k in $flags.Keys) { Remove-Item "env:$k" -ErrorAction SilentlyContinue }
  $out = if (Test-Path "$D\$name.out") { Get-Content "$D\$name.out" } else { @() }
  $toks = ($out | ? { $_ -match '^TOK ' }) -join "`n"
  $sha = if ($toks) { [BitConverter]::ToString((New-Object Security.Cryptography.SHA256Managed).ComputeHash([Text.Encoding]::UTF8.GetBytes($toks))).Replace('-', '').ToLower() } else { '' }
  $st = $out | ? { $_ -match '^STATS ' } | Select -Last 1
  function F($k) { if ($st -match "\b$k=([0-9.]+)") { [double]$matches[1] } else { $null } }
  $row = [pscustomobject]@{ name = $name; threads = $t; flags = (($flags.Keys | % { "$_=$($flags[$_])" }) -join ' '); tps = (F 'tps'); prompt_tps = (F 'prompt_tps'); gen_tps = (F 'gen_tps'); tokens = (F 'tokens'); prompt_tokens = (F 'prompt_tokens');
                            wall_s = $r.wall_s; peak_ws_mb = $r.peak_ws_mb; min_avail_mb = $r.min_avail_mb; floor_mb = $r.floor_mb; max_pout = $r.max_pout; max_pin = $r.max_pin; read_gb = [math]::Round($r.read_bytes / 1GB, 2); read_ops = $r.read_ops; rc = $r.rc; aborted = $r.aborted; sha = $sha }
  $script:res += $row
  Log ("RUN {0} threads={1} flags=[{2}] decode_tps={3} prefill_tps={4} gen_tps={5} tokens={6} prompt_tokens={7} wall_s={8} peak_ws_MB={9} min_avail_MB={10} floor_MB={11} max_pages_out/s={12} max_pages_in/s={13} read_GB={14} read_ops={15} rc={16} aborted={17}" -f $name, $t, $row.flags, $row.tps, $row.prompt_tps, $row.gen_tps, $row.tokens, $row.prompt_tokens, $r.wall_s, $r.peak_ws_mb, $r.min_avail_mb, $r.floor_mb, $r.max_pout, $r.max_pin, $row.read_gb, $r.read_ops, $r.rc, $r.aborted)
  $out | ? { $_ -match '^(READY|STATS|CACHE|MEM|ERROR)' } | % { Add-Content $L "  $_" }
  Add-Content $L ("  reply: " + (($out | ? { $_ -match '^(TOK|THINK) ' } | % { $_.Substring(4) }) -join ''))
  Add-Content $L "  token_stream_sha256=$sha"
}

Log ("=== r31 start exe=$ExeName cache_mb=$CacheMb runs=$Runs; floor now {0} MB (idle {1} s, game {2}); Available {3} MB" -f (FloorMB), (IdleS), (GameOn), (MemNow).avail)
$tp = $null
if (-not $NoCounters) {
  $cn = '"\Memory\Cache Bytes" "\Memory\System Cache Resident Bytes" "\Memory\Standby Cache Normal Priority Bytes" "\Memory\Standby Cache Reserve Bytes" "\Memory\Standby Cache Core Bytes" "\Memory\Modified Page List Bytes" "\Memory\Free & Zero Page List Bytes" "\Memory\Pool Nonpaged Bytes" "\Memory\Pool Paged Resident Bytes" "\Memory\Committed Bytes" "\Memory\Available MBytes" "\Memory\Pages Output/sec" "\Memory\Pages Input/sec" "\LogicalDisk(D:)\Disk Read Bytes/sec"'
  $csv = "$D\counters-{0:HHmmss}.csv" -f (Get-Date)
  $tp = Start-Process typeperf.exe -ArgumentList "$cn -si 1 -f CSV -o `"$csv`" -y" -WindowStyle Hidden -PassThru
  try { $null = $tp.Handle; $tp.PriorityClass = 'BelowNormal' } catch {}
  Log "COUNTERS typeperf pid=$($tp.Id) -> $csv"; Start-Sleep 3
}
$off = @{}
$FL = @{ off = @{}; seq = @{ SN_XS_SEQSCAN = '1' }; dir = @{ SN_XS_DIRECT = '1' } }
$AF = @{ 1 = 0x1; 4 = 0x55; 8 = 0xFF }
if (-not $SkipBaseline) {
  Run 'base-t8-a' 8 0xFF $off
  Run 'base-t8-b' 8 0xFF $off
  Run 'base-t1'   1 0x1  $off
}
if (-not $SkipFlags -and $testOk) {
  foreach ($rn in ($Runs -split ',' | ? { $_ })) {
    if ($rn -notmatch '^(off|seq|dir)[a-z0-9]*-t(1|4|8)') { Log "SKIP bad run name $rn"; continue }
    Run $rn ([int]$matches[2]) $AF[[int]$matches[2]] $FL[$matches[1]]
    if ($StopOnAbort -and $script:res[-1].aborted) { Log "STOP arm: $rn aborted ($($script:res[-1].aborted))"; break }
  }
}
if ($tp) { Start-Sleep 3; try { Stop-Process -Id $tp.Id -ErrorAction SilentlyContinue } catch {}; Log "COUNTERS stopped" }

# ---------------------------------------------------------------- summary
$ok = $script:res | ? { $_.sha -and -not $_.aborted -and $_.rc -eq 0 }
$ref = ($ok | ? { $_.flags -eq '' } | Select -First 1).sha
$b8 = @($ok | ? { $_.flags -eq '' -and $_.threads -eq 8 -and $_.name -like 'base*' })
$b8tps = if ($b8.Count) { ($b8 | Measure tps -Average).Average } else { $null }
$S = @('# r31 SN_XS_SEQSCAN / SN_XS_DIRECT A/B - TheWorkstation i5-12450H', '', ("{0:yyyy-MM-dd HH:mm} ET. 4 new tokens, --cache-mb $CacheMb, Round-7 prompt, BelowNormal. Round 7 = {1} tok/s. Baseline = mean flags-off 8-thread decode tok/s." -f (Get-Date), $R7), '',
        '| run | thr | flags | decode tok/s | x R7 | x baseline | prefill tok/s | wall s | peak WS MB | min avail MB | floor | max pg out/s | max pg in/s | read GB | aborted | tokens == flags-off |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
foreach ($x in $script:res) {
  $xr = if ($x.tps) { '{0:N2}' -f ($x.tps / $R7) } else { '' }; $xb = if ($x.tps -and $b8tps) { '{0:N2}' -f ($x.tps / $b8tps) } else { '' }
  $same = if (-not $x.sha) { 'no output' } elseif (-not $ref) { 'no ref' } elseif ($x.sha -eq $ref) { 'yes' } else { 'NO' }
  $S += ('| {0} | {1} | {2} | {3} | {4} | {5} | {6} | {7} | {8} | {9} | {10} | {11} | {12} | {13} | {14} | {15} |' -f $x.name, $x.threads, $(if ($x.flags) { $x.flags } else { 'off' }), $x.tps, $xr, $xb, $x.prompt_tps, $x.wall_s, $x.peak_ws_mb, $x.min_avail_mb, $x.floor_mb, $x.max_pout, $x.max_pin, $x.read_gb, $x.aborted, $same)
}
$S += ''; $S += "flags-off reference token SHA-256: $ref"
$shas = @($ok | % { $_.sha } | Select -Unique); $S += ("distinct token hashes across completed runs: {0}" -f $shas.Count)
$S | Set-Content "$D\r31-summary.md"
Log ("=== r31 done; distinct token hashes {0}; summary r31\r31-summary.md" -f $shas.Count)
