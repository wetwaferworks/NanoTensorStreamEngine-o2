# r32-run.ps1 - r32 read-path flags, measured one at a time against flags-off on TheWorkstation i5-12450H. Scratch only.
#   SN_XS_PIN=1        non-expert matrices pinned in RAM            (pin-*   vs off-*)
#   SN_XS_PFX_WHOLE=1  whole-prompt expert-major prefill            (whole-* vs off-*; needs the ~300-token prompt to matter)
#   SN_XS_DIRECT_PF=1  windowed dense prefill reads under DIRECT    (dirpf-* = DIRECT + DIRECT_PF vs dir-* = DIRECT alone)
# Each run is a fresh process (cold to cold: the 47 GB pack does not fit the file cache). 4 and 16 new tokens.
# Hash check: every run's full token SHA-256 must equal the flags-off run of the same prompt and token count.
# SN_XS_IOSTATS=1 on every run (counters only, output unchanged): engine-side disk bytes and read calls, prefill vs decode.
# Same guard2 as r31 (kill own job on Pages Output > 500/s for 5 s or Available < floor 750 MB / 1500 MB if a user or game
# is active; Pages Input logged only), same typeperf counters, same per-run process I/O sampling.
# 1) deploy check (sources must carry the r32 flags)  2) build sn-engine-r32.exe + test_sn_r32.exe + test_sn_dread.exe into throughput\r32
# 3) test_sn_r32 on the tiny pack (r32\tiny) and test_sn_dread on the real pack (read-only)  4) engine runs  5) r32-summary.md
param([switch]$SkipBuild, [switch]$SkipTests, [string]$Runs = '', [switch]$NoCounters, [int]$CacheMb = 1024, [int]$Threads = 8, [switch]$NoStopOnAbort)
$ErrorActionPreference = 'Continue'
$R = 'D:\scratch\ntse-o2-2026-11-27'; $W = "$R\reports-roadmap-2026-11-30\throughput"; $D = "$W\r32"; $L = "$D\r32.log"
New-Item -ItemType Directory -Force $D | Out-Null
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$P = 'D:\models\nemotron-3.5-super-vl-nanotensor\nemotron-3.5-super-vl'; $CK = 'D:\models\nemotron-3.5-super-vl-120b-a12b-bf16\original'
$EXE = "$D\sn-engine-r32.exe"; $T32 = "$D\test_sn_r32.exe"; $TDR = "$D\test_sn_dread.exe"; $TINY = "$D\tiny"
$PSTD = 'List the eight planets of the solar system in order from the Sun, separated by commas.'
$PLONG = 'Read the following notes about a small coastal town and then answer the question at the end. The town sits on a narrow bay where the river meets the sea. Fishing boats leave the harbor before dawn and return in the early afternoon, when the market opens near the old stone pier. The market sells mackerel, cod, crab and mussels, and in late summer it also sells apples and pears from the farms on the hills above the town. A lighthouse stands on the northern headland. It was built of granite more than a century ago and its lamp was converted to electric power after the second world war. A ferry crosses the bay twice a day in winter and five times a day in summer. The town council meets on the first Monday of each month in the hall beside the church, and most meetings discuss the harbor wall, the ferry timetable, parking near the beach and the cost of repairing the coastal path after storms. Tourists arrive mainly in July and August. They walk the coastal path, visit the lighthouse museum, swim at the sandy beach south of the harbor and eat fish and chips on the pier. The weather changes quickly, so locals say that you can see four seasons in a single day. Question: in three short sentences, describe what a visitor could do in this town during a summer day, and mention one thing about the lighthouse.'
$R7 = 0.183
$env:GIT_TERMINAL_PROMPT = '0'
$COMMIT = (& git -C $R -c credential.helper= rev-parse --short HEAD 2>$null); if (-not $COMMIT) { $COMMIT = '?' }
$GCCV = ''
$ALLV = 'SN_XS_BIGREAD','SN_XS_READAHEAD','SN_XS_OVERLAP','SN_XS_DIRECT','SN_XS_DIRECT_QD','SN_XS_SEQSCAN','SN_XS_PREAD','SN_XS_PREAD_QD','SN_PROF','SN_XS_PIN','SN_XS_ROUTER32','SN_XS_PFX_WHOLE','SN_XS_PFX_MAX','SN_XS_DIRECT_PF','SN_XS_IOSTATS'
foreach ($v in $ALLV) { Remove-Item "env:$v" -ErrorAction SilentlyContinue }
function Log($s) { Add-Content $L ("[{0:HH:mm:ss}] {1}" -f (Get-Date), $s) }

# ---------------------------------------------------------------- guard2
Add-Type -Name LI -Namespace R32 -MemberDefinition '[StructLayout(LayoutKind.Sequential)] public struct L { public uint cb; public uint t; } [DllImport("user32.dll")] public static extern bool GetLastInputInfo(ref L l);' -ErrorAction SilentlyContinue
$script:GAMES = 'javaw','java','Minecraft*','MinecraftLauncher','steam','EpicGamesLauncher','RobloxPlayerBeta','FortniteClient*','*-Win64-Shipping'
function IdleS { $l = New-Object R32.LI+L; $l.cb = 8; if ([R32.LI]::GetLastInputInfo([ref]$l)) { $now = [int64][BitConverter]::ToUInt32([BitConverter]::GetBytes([Environment]::TickCount), 0); $d = $now - [int64]$l.t; if ($d -lt 0) { $d += 4294967296 }; return [int]($d / 1000) } return 99999 }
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


# ---------------------------------------------------------------- deploy check + build
$src = Get-Content "$R\supernemo\src\sn_model.c" -Raw
if ($src -notmatch 'SN_XS_PFX_WHOLE' -or (Get-Content "$R\supernemo\src\sn_gemm.c" -Raw) -notmatch 'SN_XS_DIRECT_PF') { Log 'STOP: the scratch tree does not carry the r32 sources'; exit 1 }
if (-not $SkipBuild) {
  $env:Path = 'C:\msys64\ucrt64\bin;' + $env:Path
  $GCCV = ((& gcc --version 2>$null) | Select -First 1)
  $F = '-O2 -std=c99 -Wall -Wextra -D_FILE_OFFSET_BITS=64 -D_POSIX_C_SOURCE=200809L -ffp-contract=off' -split ' '
  Push-Location "$R\supernemo"; $Lx = '..\littlenemo\src'
  $o1 = & gcc @F -o $EXE src\sn_engine.c src\sn_model.c src\sn_pack.c src\sn_dread.c src\sn_pqk.c src\sn_moe.c src\sn_vision.c src\sn_image.c src\sn_gemm.c src\sn_cuda.c "$Lx\mamba.c" "$Lx\attn.c" "$Lx\pool.c" "$Lx\tokenizer.c" "$Lx\json.c" -lm -lpsapi 2>&1; $rc1 = $LASTEXITCODE
  $o2 = & gcc @F -o $T32 tests\test_sn_r32.c src\sn_model.c src\sn_pack.c src\sn_dread.c src\sn_pqk.c src\sn_moe.c src\sn_gemm.c src\sn_cuda.c "$Lx\mamba.c" "$Lx\attn.c" "$Lx\pool.c" -lm 2>&1; $rc2 = $LASTEXITCODE
  $o3 = & gcc @F -o $TDR tests\test_sn_dread.c src\sn_dread.c src\sn_pack.c src\sn_pqk.c -lm 2>&1; $rc3 = $LASTEXITCODE
  Pop-Location
  Log "BUILD sn-engine-r32 rc=$rc1 test_sn_r32 rc=$rc2 test_sn_dread rc=$rc3 $(($o1 + $o2 + $o3) -join ' | ')"
  if ($rc1 -ne 0 -or $rc2 -ne 0 -or $rc3 -ne 0) { Log 'STOP: build failed'; exit 1 }
  Log ("BUILD sha256_16 engine={0} test_r32={1} test_dread={2}" -f (Get-FileHash $EXE).Hash.Substring(0,16).ToLower(), (Get-FileHash $T32).Hash.Substring(0,16).ToLower(), (Get-FileHash $TDR).Hash.Substring(0,16).ToLower())
}

# ---------------------------------------------------------------- unit tests (tiny pack; real pack read-only)
$testOk = $true
if (-not $SkipTests) {
  $tr = GuardedRun2 $T32 @("$TINY\tiny", "$TINY\shapes.tsv", "$TINY\config.json") "$D\test_r32.out" "$D\test_r32.err" 0xFF 900 $null
  Log ("TEST test_sn_r32 (tiny pack, 14 flag sets x 1/4/8 lanes) rc={0} wall_s={1} aborted={2}" -f $tr.rc, $tr.wall_s, $tr.aborted)
  Get-Content "$D\test_r32.out" | ? { $_ -match 'FAIL|checks|decode disk|prefill disk|prefill read calls, 4|router' } | % { Add-Content $L "  $_" }
  if ($tr.rc -ne 0) { $testOk = $false }
  $tr = GuardedRun2 $TDR @('--pack', $P, "$P.shapes.tsv", '6') "$D\test_dread.out" "$D\test_dread.err" 0xFF 900 $null
  Log ("TEST test_sn_dread --pack (real pack, read-only) rc={0} wall_s={1} aborted={2}" -f $tr.rc, $tr.wall_s, $tr.aborted)
  Get-Content "$D\test_dread.out", "$D\test_dread.err" | ? { $_ -match 'logic:|PASSED|FAILED|MISMATCH|FAIL ' } | % { Add-Content $L "  $_" }
  if ($tr.rc -ne 0) { $testOk = $false }
  if (-not $testOk) { Log 'STOP engine runs: a unit test did not pass'; exit 1 }
}

# ---------------------------------------------------------------- engine runs
$script:res = @()
$FL = @{ off = @{}; pin = @{ SN_XS_PIN = '1' }; whole = @{ SN_XS_PFX_WHOLE = '1' }; dir = @{ SN_XS_DIRECT = '1' }; dirpf = @{ SN_XS_DIRECT = '1'; SN_XS_DIRECT_PF = '1' } }
$AF = @{ 1 = 0x1; 4 = 0x55; 8 = 0xFF }
function Run($name, $arm, $pk, $n, $t) {
  $q = & "$W\quiet.ps1" 3; Add-Content $L $q
  $flags = $FL[$arm]
  foreach ($k in $flags.Keys) { Set-Item "env:$k" $flags[$k] }
  $env:SN_XS_IOSTATS = '1'
  $prompt = if ($pk -eq 'long') { $PLONG } else { $PSTD }
  $a = @('--pack', $P, '--shapes', "$P.shapes.tsv", '--config', "$CK\config.json", '--tokenizer', "$CK\tokenizer.json", '--max-new', "$n", '--threads', "$t", '--below-normal', '--cache-mb', "$CacheMb", '--no-gpu-experts', '--ask', "`"$prompt`"")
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
  $row = [pscustomobject]@{ name = $name; arm = $arm; prompt = $pk; n = $n; threads = $t; flags = (($flags.Keys | Sort | % { "$_=$($flags[$_])" }) -join ' ');
    tps = (F $st 'tps'); prompt_tps = (F $st 'prompt_tps'); prompt_tokens = (F $st 'prompt_tokens'); tokens = (F $st 'tokens');
    pf_gb_tok = $(if ((F $io 'disk_per_prompt_tok') -ne $null) { [math]::Round((F $io 'disk_per_prompt_tok') / 1e9, 3) } else { $null });
    gen_gb_tok = $(if ((F $io 'disk_per_gen_tok') -ne $null) { [math]::Round((F $io 'disk_per_gen_tok') / 1e9, 3) } else { $null });
    pf_calls = (F $io 'prefill_read_calls'); dec_calls = (F $io 'decode_read_calls'); pinned_mb = (F $io 'pinned_mb'); hit = $hit;
    wall_s = $r.wall_s; peak_ws_mb = $r.peak_ws_mb; min_avail_mb = $r.min_avail_mb; floor_mb = $r.floor_mb; max_pout = $r.max_pout; max_pin = $r.max_pin;
    read_gb = [math]::Round($r.read_bytes / 1GB, 2); read_ops = $r.read_ops; rc = $r.rc; aborted = $(if ($r.aborted) { $r.aborted } elseif ($lane -and $lane -ne 'cpu') { "lane=$lane (not CPU)" } else { '' }); lane = $lane; sha = $sha }
  $script:res += $row
  Log ("RUN lane={23} {0} threads={1} flags=[{2}] prompt={3} new={4} decode_tps={5} prefill_tps={6} prompt_tokens={7} tokens={8} disk_GB/prompt_tok={9} disk_GB/gen_tok={10} prefill_read_calls={11} hit%={12} pinned_MB={13} wall_s={14} peak_ws_MB={15} min_avail_MB={16} floor_MB={17} max_pages_out/s={18} max_pages_in/s={19} read_GB={20} rc={21} aborted={22}" -f $name, $t, $row.flags, $pk, $n, $row.tps, $row.prompt_tps, $row.prompt_tokens, $row.tokens, $row.pf_gb_tok, $row.gen_gb_tok, $row.pf_calls, $hit, $row.pinned_mb, $r.wall_s, $r.peak_ws_mb, $r.min_avail_mb, $r.floor_mb, $r.max_pout, $r.max_pin, $row.read_gb, $r.rc, $row.aborted, $lane)
  $out | ? { $_ -match '^(READY|STATS|CACHE|IO|MEM|ERROR)' } | % { Add-Content $L "  $_" }
  Get-Content "$D\$name.err" -ErrorAction SilentlyContinue | ? { $_ -match 'SN_XS_' } | % { Add-Content $L "  $_" }
  Add-Content $L ("  reply: " + (($out | ? { $_ -match '^(TOK|THINK) ' } | % { $_.Substring(4) }) -join ''))
  Add-Content $L "  token_stream_sha256=$sha"
}

# default plan: each flag next to its own control, 4 and 16 new tokens; control first in each pair
$plan = if ($Runs) { $Runs -split ',' | ? { $_ } } else { @(
  'off-std-n4', 'pin-std-n4', 'off-std-n16', 'pin-std-n16',
  'off-long-n4', 'whole-long-n4', 'off-long-n16', 'whole-long-n16', 'whole-std-n4',
  'dir-std-n4', 'dirpf-std-n4', 'dir-std-n16', 'dirpf-std-n16', 'dir-long-n4', 'dirpf-long-n4') }
Log ("=== r32 start exe=sn-engine-r32.exe cache_mb=$CacheMb threads=$Threads runs={0}; floor now {1} MB (idle {2} s, game {3}); Available {4} MB" -f ($plan -join ','), (FloorMB), (IdleS), (GameOn), (MemNow).avail)
$tp = $null
if (-not $NoCounters) {
  $cn = '"\Memory\Cache Bytes" "\Memory\System Cache Resident Bytes" "\Memory\Standby Cache Normal Priority Bytes" "\Memory\Standby Cache Reserve Bytes" "\Memory\Standby Cache Core Bytes" "\Memory\Modified Page List Bytes" "\Memory\Free & Zero Page List Bytes" "\Memory\Pool Nonpaged Bytes" "\Memory\Pool Paged Resident Bytes" "\Memory\Committed Bytes" "\Memory\Available MBytes" "\Memory\Pages Output/sec" "\Memory\Pages Input/sec" "\LogicalDisk(D:)\Disk Read Bytes/sec"'
  $csv = "$D\counters-{0:HHmmss}.csv" -f (Get-Date)
  $tp = Start-Process typeperf.exe -ArgumentList "$cn -si 1 -f CSV -o `"$csv`" -y" -WindowStyle Hidden -PassThru
  try { $null = $tp.Handle; $tp.PriorityClass = 'BelowNormal' } catch {}
  Log "COUNTERS typeperf pid=$($tp.Id) -> $csv"; Start-Sleep 3
}
$stopped = @{}
foreach ($rn in $plan) {
  if ($rn -notmatch '^(off|pin|whole|dir|dirpf)-(std|long)-n(4|16)$') { Log "SKIP bad run name $rn"; continue }
  $arm = $matches[1]; $pk = $matches[2]; $n = [int]$matches[3]
  if ($stopped[$arm]) { Log "SKIP $rn (arm $arm stopped after an abort)"; continue }
  Run "$rn-t$Threads" $arm $pk $n $Threads
  if (-not $NoStopOnAbort -and $script:res[-1].aborted) { Log "STOP arm $arm`: $rn aborted ($($script:res[-1].aborted))"; $stopped[$arm] = $true }
}
if ($tp) { Start-Sleep 3; try { Stop-Process -Id $tp.Id -ErrorAction SilentlyContinue } catch {}; Log "COUNTERS stopped" }

# ---------------------------------------------------------------- summary
$ok = @($script:res | ? { $_.sha -and -not $_.aborted -and $_.rc -eq 0 })
$S = @('# r32 SN_XS_PIN / SN_XS_PFX_WHOLE / SN_XS_DIRECT_PF - TheWorkstation i5-12450H', '',
  ("TheWorkstation i5-12450H (12 logical CPUs; runs pinned to 8 via affinity 0xFF, BelowNormal, hidden). CPU-only: no --gpu-mb, --no-gpu-experts, lane=cpu checked per run. Build: gcc -O2 -std=c99 -ffp-contract=off ($GCCV), sn-engine-r32.exe = commit $COMMIT + uncommitted r32 tree (Chief's sn_model.c edits kept)."), '',
  ("{0:yyyy-MM-dd HH:mm} ET. $Threads threads, --cache-mb $CacheMb, BelowNormal, one flag at a time, each run a fresh (cold) process. Round 7 = {1} tok/s. Disk GB per token from the engine counters (SN_XS_IOSTATS)." -f (Get-Date), $R7), '',
  '| run | flags | prompt tok | new | decode tok/s | x R7 | prefill tok/s | disk GB (1e9) / prompt tok | disk GB (1e9) / gen tok | prefill read calls | expert hit % | pinned MB | wall s | peak WS MB | min avail MB | floor | max pg out/s | process read GiB | aborted | tokens == flags-off (same prompt, same n) |',
  '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
$bad = 0
foreach ($x in $script:res) {
  $ref = ($ok | ? { $_.arm -eq 'off' -and $_.prompt -eq $x.prompt -and $_.n -eq $x.n } | Select -First 1).sha
  $same = if (-not $x.sha) { 'no output' } elseif (-not $ref) { 'no flags-off ref' } elseif ($x.sha -eq $ref) { 'yes' } else { $bad++; 'NO' }
  $xr = if ($x.tps) { '{0:N2}' -f ($x.tps / $R7) } else { '' }
  $S += ('| {0} | {1} | {2} | {3} | {4} | {5} | {6} | {7} | {8} | {9} | {10} | {11} | {12} | {13} | {14} | {15} | {16} | {17} | {18} | {19} |' -f $x.name, $(if ($x.flags) { $x.flags } else { 'off' }), $x.prompt_tokens, $x.n, $x.tps, $xr, $x.prompt_tps, $x.pf_gb_tok, $x.gen_gb_tok, $x.pf_calls, $x.hit, $x.pinned_mb, $x.wall_s, $x.peak_ws_mb, $x.min_avail_mb, $x.floor_mb, $x.max_pout, $x.read_gb, $x.aborted, $same)
}
$S += ''
foreach ($g in ($ok | ? { $_.arm -eq 'off' })) { $S += ("flags-off reference, prompt {0}, {1} new tokens: {2}" -f $g.prompt, $g.n, $g.sha) }
$S += ("hash mismatches: {0}" -f $bad)
$S | Set-Content "$D\r32-summary.md"
Log ("=== r32 done; hash mismatches {0}; summary r32\r32-summary.md" -f $bad)
