# r34cpu-run.ps1 - r34 CPU: PIN forced on (SN_XS_PIN_MARGIN_MB=0) with sn-engine-r33b.exe (commit c5721d5), 32 new tokens, std prompt,
# --cache-mb 512 x2 and 1024 x2, TheWorkstation i5-12450H. Scratch only. CPU only (no --gpu-mb, --no-gpu-experts, lane=cpu checked),
# 8 threads (affinity 0xFF), BelowNormal, hidden, fresh process per run, every other SN_XS_* cleared, SN_XS_IOSTATS=1 (counters only).
# Gate before every run (15-minute idle rule): wait and re-check every 5 min (up to -WaitMin, default 150) while JD had input in the
# last 900 s or a game is running, an sn-engine we did not launch is running, or Available < 1750 MB.
# Guard: kill own run on Pages Output > 500/s for 5 s, or Available < 750 MB (1500 MB if input in the last 900 s or a game); a trip
# stops the chain. Hashes: every run vs the others; vs abbdad97... (r33: std prompt, 32 requested, PIN=1 and flags-off, cache 512).
param([switch]$DryRun, [string]$Runs = '', [switch]$NoCounters, [int]$Threads = 8, [switch]$IgnoreUser, [string]$EngineExe = '', [string]$Tag = '', [int]$WaitMin = 150)
$R = 'D:\scratch\ntse-o2-2026-11-27'; $W = "$R\reports-roadmap-2026-11-30\throughput"; $D = "$W\r34cpu"; $L = "$D\r34cpu.log"
New-Item -ItemType Directory -Force $D | Out-Null
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$P = 'D:\models\nemotron-3.5-super-vl-nanotensor\nemotron-3.5-super-vl'; $CK = 'D:\models\nemotron-3.5-super-vl-120b-a12b-bf16\original'
$EXE = "$W\r33\sn-engine-r33b.exe"; $EXESHA = '97d15915afbfa3cecc06a1bca2a55ad5a7dff71c09d172c809f7d9e1477579bb'
$PSTD = 'List the eight planets of the solar system in order from the Sun, separated by commas.'
$PLONG = 'Read the following notes about a small coastal town and then answer the question at the end. The town sits on a narrow bay where the river meets the sea. Fishing boats leave the harbor before dawn and return in the early afternoon, when the market opens near the old stone pier. The market sells mackerel, cod, crab and mussels, and in late summer it also sells apples and pears from the farms on the hills above the town. A lighthouse stands on the northern headland. It was built of granite more than a century ago and its lamp was converted to electric power after the second world war. A ferry crosses the bay twice a day in winter and five times a day in summer. The town council meets on the first Monday of each month in the hall beside the church, and most meetings discuss the harbor wall, the ferry timetable, parking near the beach and the cost of repairing the coastal path after storms. Tourists arrive mainly in July and August. They walk the coastal path, visit the lighthouse museum, swim at the sandy beach south of the harbor and eat fish and chips on the pier. The weather changes quickly, so locals say that you can see four seasons in a single day. Question: in three short sentences, describe what a visitor could do in this town during a summer day, and mention one thing about the lighthouse.'
$R7 = 0.183
$env:GIT_TERMINAL_PROMPT = '0'
$COMMIT = (& git -C $R -c credential.helper= rev-parse --short HEAD 2>$null); if (-not $COMMIT) { $COMMIT = '?' }
$GCCV = ''
$ALLV = 'SN_XS_BIGREAD','SN_XS_READAHEAD','SN_XS_OVERLAP','SN_XS_DIRECT','SN_XS_DIRECT_QD','SN_XS_SEQSCAN','SN_XS_PREAD','SN_XS_PREAD_QD','SN_PROF','SN_XS_PIN','SN_XS_ROUTER32','SN_XS_PFX_WHOLE','SN_XS_PFX_MAX','SN_XS_DIRECT_PF','SN_XS_IOSTATS','SN_XS_PIN_AVAIL_MB','SN_XS_PIN_MARGIN_MB'
foreach ($v in $ALLV) { Remove-Item "env:$v" -ErrorAction SilentlyContinue }
function Log($s) { Add-Content $L ("[{0:HH:mm:ss}] {1}" -f (Get-Date), $s) }

# ---------------------------------------------------------------- guard2
Add-Type -Name LI -Namespace R34 -MemberDefinition '[StructLayout(LayoutKind.Sequential)] public struct L { public uint cb; public uint t; } [DllImport("user32.dll")] public static extern bool GetLastInputInfo(ref L l);' -ErrorAction SilentlyContinue
$script:GAMES = 'javaw','java','Minecraft*','MinecraftLauncher','steam','EpicGamesLauncher','RobloxPlayerBeta','FortniteClient*','*-Win64-Shipping'
function IdleS { $l = New-Object R34.LI+L; $l.cb = 8; if ([R34.LI]::GetLastInputInfo([ref]$l)) { $now = [int64][BitConverter]::ToUInt32([BitConverter]::GetBytes([Environment]::TickCount), 0); $d = $now - [int64]$l.t; if ($d -lt 0) { $d += 4294967296 }; return [int]($d / 1000) } return 99999 }
function GameOn { [bool](Get-Process -Name $script:GAMES -ErrorAction SilentlyContinue) }
function FloorMB { if ((IdleS) -lt 900 -or (GameOn)) { 1500 } else { 750 } }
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
if ($Tag) { $L = "$D\r34cpu-$Tag.log" }
if ($EngineExe) { $EXE = $EngineExe; $EXESHA = '' }
function ForeignEngine { [bool](Get-Process -ErrorAction SilentlyContinue | ? { $_.Name -like 'sn-engine*' }) }
# JD 00:01 ET: if the gate fails, wait and re-check every 5 minutes, up to -WaitMin (default 150) from script start; then stop.
$script:deadline = (Get-Date).AddMinutes($WaitMin)
function Gate1 {
  if (ForeignEngine) { return 'an sn-engine we did not launch is running' }
  if (-not $IgnoreUser) { $i = IdleS; $g = GameOn; if ($i -lt 900 -or $g) { return "JD active in the last 15 min (idle $i s, game $g)" } }
  $m = (MemNow).avail; if ($m -lt 1750) { return "Available $m MB < 1750" }
  return ''
}
function Gate($what) {
  while ($true) {
    $why = Gate1
    if (-not $why) { return $true }
    if ($DryRun -or (Get-Date).AddMinutes(5) -gt $script:deadline) { Log "STOP before ${what}: $why (wait limit reached)"; return $false }
    Log ("WAIT before ${what}: $why; re-check in 5 min (until {0:HH:mm})" -f $script:deadline)
    Start-Sleep 300
  }
}
$REF = @{ 'std-16' = '83cbb4102fc099ea709f5c4967c2b1c29b4a09e65fa65f5b572a62d3a3e3f1d5'; 'long-16' = '84844ee04012658e3f6dccf8298679ad77b1e27c57dc25dacb162b4aa8b5a18e'; 'std-4' = '06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8'; 'std-32' = 'abbdad974ebe7f07df16ba593f982272d4d0cf9f761ac7527826151b52f6e588'; 'long-4' = '4fd6d788e3bd929798a0187136f79ab66757724b4b8f1d1de80db1e6f0c6ea33' }
$script:res = @()
$FL = @{ off = @{}; pin = @{ SN_XS_PIN = '1' }; pinwhole = @{ SN_XS_PIN = '1'; SN_XS_PFX_WHOLE = '1' }; def = @{}; pin0 = @{ SN_XS_PIN = '0' }; fb = @{ SN_XS_PIN_AVAIL_MB = '1' }; ovr = @{ SN_XS_PIN_MARGIN_MB = '0' } }
$AF = @{ 1 = 0x1; 4 = 0x55; 8 = 0xFF }
function Run($name, $arm, $pk, $n, $t, $cmb) {
  $q = & "$W\quiet.ps1" 3; Add-Content $L $q
  $flags = $FL[$arm]
  foreach ($k in $flags.Keys) { Set-Item "env:$k" $flags[$k] }
  $env:SN_XS_IOSTATS = '1'
  $prompt = if ($pk -eq 'long') { $PLONG } else { $PSTD }
  $a = @('--pack', $P, '--shapes', "$P.shapes.tsv", '--config', "$CK\config.json", '--tokenizer', "$CK\tokenizer.json", '--max-new', "$n", '--threads', "$t", '--below-normal', '--cache-mb', "$cmb", '--no-gpu-experts', '--ask', "`"$prompt`"")
  $r = GuardedRun2 $EXE $a "$D\$name.out" "$D\$name.err" $AF[$t] 3600 "$D\$name.io.csv"
  foreach ($v in $ALLV) { Remove-Item "env:$v" -ErrorAction SilentlyContinue }
  $out = if (Test-Path "$D\$name.out") { Get-Content "$D\$name.out" } else { @() }
  $toks = ($out | ? { $_ -match '^TOK ' }) -join "`n"
  $sha = if ($toks) { [BitConverter]::ToString((New-Object Security.Cryptography.SHA256Managed).ComputeHash([Text.Encoding]::UTF8.GetBytes($toks))).Replace('-', '').ToLower() } else { '' }
  $st = $out | ? { $_ -match '^STATS ' } | Select -Last 1; $io = $out | ? { $_ -match '^IO ' } | Select -Last 1; $ca = $out | ? { $_ -match '^CACHE ' } | Select -Last 1
  function F($line, $k) { if ($line -match "\b$k=([0-9.]+)") { [double]$matches[1] } else { $null } }
  $lane = if ($st -match '\blane=(\w+)') { $matches[1] } else { '' }
  $hits = F $ca 'ram_hits'; $miss = F $ca 'misses'
  $hit = if ($hits -ne $null -and $miss -ne $null -and ($hits + $miss) -gt 0) { [math]::Round(100 * $hits / ($hits + $miss), 1) } else { $null }
  $row = [pscustomobject]@{ name = $name; arm = $arm; prompt = $pk; n = $n; threads = $t; cache_mb = $cmb; flags = (($flags.Keys | Sort | % { "$_=$($flags[$_])" }) -join ' ');
    tps = (F $st 'tps'); prompt_tps = (F $st 'prompt_tps'); prompt_tokens = (F $st 'prompt_tokens'); tokens = (F $st 'tokens');
    pf_gb_tok = $(if ((F $io 'disk_per_prompt_tok') -ne $null) { [math]::Round((F $io 'disk_per_prompt_tok') / 1e9, 3) } else { $null });
    gen_gb_tok = $(if ((F $io 'disk_per_gen_tok') -ne $null) { [math]::Round((F $io 'disk_per_gen_tok') / 1e9, 3) } else { $null });
    pf_calls = (F $io 'prefill_read_calls'); dec_calls = (F $io 'decode_read_calls'); pinned_mb = (F $io 'pinned_mb'); hit = $hit;
    wall_s = $r.wall_s; peak_ws_mb = $r.peak_ws_mb; min_avail_mb = $r.min_avail_mb; floor_mb = $r.floor_mb; max_pout = $r.max_pout; max_pin = $r.max_pin;
    read_gb = [math]::Round($r.read_bytes / 1GB, 2); read_ops = $r.read_ops; rc = $r.rc; aborted = $(if ($r.aborted) { $r.aborted } elseif ($lane -and $lane -ne 'cpu') { "lane=$lane (not CPU)" } else { '' }); lane = $lane; sha = $sha }
  $script:res += $row
  Log ("RUN cache_mb=$cmb lane={23} {0} threads={1} flags=[{2}] prompt={3} new={4} decode_tps={5} prefill_tps={6} prompt_tokens={7} tokens={8} disk_GB/prompt_tok={9} disk_GB/gen_tok={10} prefill_read_calls={11} hit%={12} pinned_MB={13} wall_s={14} peak_ws_MB={15} min_avail_MB={16} floor_MB={17} max_pages_out/s={18} max_pages_in/s={19} read_GB={20} rc={21} aborted={22}" -f $name, $t, $row.flags, $pk, $n, $row.tps, $row.prompt_tps, $row.prompt_tokens, $row.tokens, $row.pf_gb_tok, $row.gen_gb_tok, $row.pf_calls, $hit, $row.pinned_mb, $r.wall_s, $r.peak_ws_mb, $r.min_avail_mb, $r.floor_mb, $r.max_pout, $r.max_pin, $row.read_gb, $r.rc, $row.aborted, $lane)
  $out | ? { $_ -match '^(READY|STATS|CACHE|IO|MEM|ERROR)' } | % { Add-Content $L "  $_" }
  Get-Content "$D\$name.err" -ErrorAction SilentlyContinue | ? { $_ -match 'SN_XS_' } | % { Add-Content $L "  $_" }
  Add-Content $L ("  reply: " + (($out | ? { $_ -match '^(TOK|THINK) ' } | % { $_.Substring(4) }) -join ''))
  Add-Content $L "  token_stream_sha256=$sha"
}

# ---------------------------------------------------------------- checks
$h = (Get-FileHash $EXE).Hash.ToLower()
if ($EXESHA -and $h -ne $EXESHA) { Log "STOP: sn-engine-r32.exe sha256 $h != $EXESHA"; exit 1 }
$GCCV = 'gcc.exe (Rev7, Built by MSYS2 project) 16.2.0'
Log ("=== r34cpu start exe=$(Split-Path -Leaf $EXE) sha256_16={0} commit=$COMMIT threads=$Threads; idle {1} s, game {2}; Available {3} MB" -f $h.Substring(0,16), (IdleS), (GameOn), (MemNow).avail)
$script:res = @()
if ($DryRun) { Log ("DRYRUN gate={0} foreign_engine={1} floor={2} quiet={3}" -f (Gate 'dryrun'), (ForeignEngine), (FloorMB), (Test-Path "$W\quiet.ps1")); exit 0 }
$tp = $null
if (-not $NoCounters) {
  $cn = '"\Memory\Cache Bytes" "\Memory\System Cache Resident Bytes" "\Memory\Standby Cache Normal Priority Bytes" "\Memory\Modified Page List Bytes" "\Memory\Free & Zero Page List Bytes" "\Memory\Committed Bytes" "\Memory\Available MBytes" "\Memory\Pages Output/sec" "\Memory\Pages Input/sec" "\LogicalDisk(D:)\Disk Read Bytes/sec"'
  $csv = "$D\counters-{0:HHmmss}.csv" -f (Get-Date)
  $tp = Start-Process typeperf.exe -ArgumentList "$cn -si 1 -f CSV -o `"$csv`" -y" -WindowStyle Hidden -PassThru
  try { $null = $tp.Handle; $tp.PriorityClass = 'BelowNormal' } catch {}
  Log "COUNTERS typeperf pid=$($tp.Id) -> $csv"; Start-Sleep 3
}
$script:stopped = @{}; $script:halt = $false
function Do1($rn, $cmb, $k) {
  if ($script:halt) { Log "SKIP $rn @$cmb (chain stopped)"; return }
  if ($rn -notmatch '^(off|pin|pinwhole|def|pin0|fb|ovr)-(std|long)-n(4|16|32)$') { Log "SKIP bad run name $rn"; return }
  $arm = $matches[1]; $pk = $matches[2]; $n = [int]$matches[3]
  if ($script:stopped[$arm]) { Log "SKIP $rn @$cmb (arm $arm stopped after a guard trip)"; return }
  if (-not (Gate "$rn@$cmb")) { $script:halt = $true; return }
  Run "$rn-c$cmb-t$Threads-$k" $arm $pk $n $Threads $cmb
  $x = $script:res[-1]
  if ($x.aborted) { Log "STOP arm $arm`: $rn aborted ($($x.aborted))"; $script:stopped[$arm] = $true }
}
if ($Runs) { $k = 0; foreach ($s in ($Runs -split ',' | ? { $_ })) { $k++; $a = $s -split '@'; Do1 $a[0] ([int]$a[1]) $k } }
else { Do1 'ovr-std-n32' 512 1; Do1 'ovr-std-n32' 512 2; Do1 'ovr-std-n32' 1024 1; Do1 'ovr-std-n32' 1024 2 }
if ($tp) { Start-Sleep 3; try { Stop-Process -Id $tp.Id -ErrorAction SilentlyContinue } catch {}; Log "COUNTERS stopped" }

# ---------------------------------------------------------------- summary
$S = @('# r34 CPU - PIN forced on (SN_XS_PIN_MARGIN_MB=0), 32 new tokens - TheWorkstation i5-12450H', '',
  ("TheWorkstation i5-12450H (12 logical CPUs; runs on 8 via affinity 0xFF, BelowNormal, hidden). CPU-only: no --gpu-mb, --no-gpu-experts, lane=cpu checked per run. $(Split-Path -Leaf $EXE) sha256 $h, commit $COMMIT, release build gcc -O2 -std=c99 -ffp-contract=off ($GCCV). OVERLAP and DIRECT off."), '',
  ("{0:yyyy-MM-dd HH:mm} ET. $Threads threads, each run a fresh (cold) process. Round 7 = {1} tok/s. Disk GB (1e9) per token from the engine counters (SN_XS_IOSTATS)." -f (Get-Date), $R7), '',
  '| run | flags | cache MB | prompt tok | new | decode tok/s | x R7 | prefill tok/s | disk GB / prompt tok | disk GB / gen tok | expert hit % | pinned MB | wall s | peak WS (resident) MB | min avail MB | floor | max pg out/s | process read GiB | rc | lane | aborted | token sha256 | = flags-off |',
  '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
$bad = 0
foreach ($x in $script:res) {
  $rf = $REF["$($x.prompt)-$($x.n)"]; $rfn = 'r33 ref'
  if (-not $rf) { $o = $script:res | ? { $_.arm -eq 'off' -and $_.prompt -eq $x.prompt -and $_.n -eq $x.n -and $_.sha -and -not $_.aborted } | Select -First 1; if ($o) { $rf = $o.sha; $rfn = "r34 off @$($o.cache_mb)" } }
  $same = if (-not $x.sha) { 'no output' } elseif (-not $rf) { 'no ref' } elseif ($x.sha -eq $rf) { "yes ($rfn)" } else { $bad++; "NO ($rfn)" }
  $xr = if ($x.tps) { '{0:N2}' -f ($x.tps / $R7) } else { '' }
  $S += ('| {0} | {1} | {2} | {3} | {4} | {5} | {6} | {7} | {8} | {9} | {10} | {11} | {12} | {13} | {14} | {15} | {16} | {17} | {18} | {19} | {20} | {21} | {22} |' -f $x.name, $(if ($x.flags) { $x.flags } else { 'off' }), $x.cache_mb, $x.prompt_tokens, $x.n, $x.tps, $xr, $x.prompt_tps, $x.pf_gb_tok, $x.gen_gb_tok, $x.hit, $x.pinned_mb, $x.wall_s, $x.peak_ws_mb, $x.min_avail_mb, $x.floor_mb, $x.max_pout, $x.read_gb, $x.rc, $x.lane, $x.aborted, $x.sha, $same)
}
$S += ''
$shas = @($script:res | ? { $_.sha } | % { $_.sha } | Select -Unique)
$S += ("distinct token hashes across {0} runs with output: {1} ({2})" -f @($script:res | ? { $_.sha }).Count, $shas.Count, ($shas -join ', '))
$S += ("hash mismatches: {0}; chain stopped early: {1}" -f $bad, $script:halt)
$SF = if ($Tag) { "$D\r34cpu-$Tag-summary.md" } else { "$D\r34cpu-summary.md" }
$S | Set-Content $SF
Log ("=== r34cpu done; hash mismatches {0}; stopped early {1}; summary $SF" -f $bad, $script:halt)
