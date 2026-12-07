# common.ps1 - shared helpers for Seven's DTC validation battery. Dot-source it: . "$PSScriptRoot\common.ps1"
# Nothing here touches engine source, gate.ps1, cpucap.ps1, Data's grader or the Keys folder.
# SAFETY MODEL: every item runs as a DRY RUN (prints its plan and the estimated runtime, starts nothing)
# unless -Go is given, and -Go is refused unless -DataConfirmedFree is also given. Pass that only after
# Mr Data has said the machine is free (his correctness work runs to 11:45 PM ET, his timing from midnight).
# Heavy work: BelowNormal priority, GPU-BUSY marker held while running (waits for anyone else's), game check,
# RAM floor watchdog. Packs are only ever opened read-only.
$script:Repo   = 'D:\scratch\ntse-o2-2026-12-05'
$script:Work   = 'D:\scratch\dtc-battery-seven-2026-12-07'      # run output; outside the repo, never committed
$script:Tools  = Join-Path $script:Repo 'main\tools'
$script:Ckpt   = 'D:\models\muse-glimmer-30b-bf16\original'
$script:Pack   = @{ 8 = 'C:\models-fast\glimmer30b-u8.nq2'; 6 = 'D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u6.nq2'; 4 = 'D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u4.nq2' }
$script:Mirror = 'D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u8.nq2'
$script:EvictFile = 'D:\models\nemotron-3.5-super-vl-nanotensor\nemotron-3.5-super-vl.nq2'   # read once (not written) to push the pack out of the file cache for a cold run
# G01 prompt (39 ids): the one every Tensor Pets bit-identity run uses (measure-dtc.ps1, Keyes's run-one.ps1)
$script:Ids = '200000,200022,15651,200023,4662,583,262,3437,24,24649,39770,9686,26,37081,310,1085,4243,17705,26,200008,200022,1556,200023,51,157074,24,103973,26,2403,583,650,6961,43,200008,200022,140680,328,76976,200023'
# Expected hashes and probe identities live in expected-hashes.ps1 (one place to update after the -ffp-contract=off rebuild).
. "$PSScriptRoot\expected-hashes.ps1"
$script:Marker  = 'D:\scratch\GPU-BUSY-seven.txt'
$script:WaitMaxMin = 360
$script:MinAvailMB = 1536   # RAM floor: a job is stopped below this (Available MBytes)   # how long a job waits for other GPU-BUSY markers / engine processes before it is SKIPPED
# Repeating prompt for --spec 4 (drafts get proposed): bitid/rep-spec.txt, 26 ids, 12 generated tokens
$script:RepIds = '200000,3926,517,768,38,1085,1472,2729,3544,5305,24,1085,1472,2729,3544,5305,24,1085,1472,2729,3544,5305,24,1085,1472,2729'
$script:SeqDoc  = Join-Path $script:Repo 'research\speedup-2026-12-06\DTC-LANE1-SEQUENCE.md'   # Cortana publishes the exact Lane 1 sequence here
$script:Gcc     = 'C:\msys64\ucrt64\bin'
$script:DryRun  = $true
$script:CompareDumps = Join-Path $script:Repo 'research\gpustream-2026-12-07\compare-dumps.ps1'   # Seven's, item 6 of the GPU work; reused as is

function Get-ResultsPath { Join-Path $script:Work $(if ($script:DryRun) { 'results-dryrun.csv' } else { 'results.csv' }) }

function Initialize-Battery {
    param([switch]$Go, [switch]$DataConfirmedFree)
    $script:DryRun = -not $Go
    if ($Go -and -not $DataConfirmedFree) {
        throw 'Refusing -Go without -DataConfirmedFree. Pass it only after Mr Data says the machine is free (correctness work to 11:45 PM ET, timing block from midnight ET).'
    }
    foreach ($s in 'runs','bin','ref') { New-Item -ItemType Directory -Force (Join-Path $script:Work $s) | Out-Null }
    if (-not (Test-Path (Get-ResultsPath))) { 'time,item,case,status,detail' | Set-Content (Get-ResultsPath) }
}

function Add-Result {
    param([string]$Item, [string]$Case, [string]$Status, [string]$Detail = '')
    $line = '{0},{1},"{2}",{3},"{4}"' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Item, ($Case -replace '"', "'"), $Status, ($Detail -replace '"', "'")
    Add-Content (Get-ResultsPath) $line
    '[{0}] {1} / {2}: {3}' -f $Item, $Case, $Status, $Detail | Write-Host
}

function Get-Hash16 { param([string]$Path) if (Test-Path $Path) { (Get-FileHash $Path -Algorithm SHA256).Hash.Substring(0, 16) } else { '-' } }

function Test-PostChangeAnchorsReady {
    return [bool]($script:AnchorPrefill -and $script:AnchorPrefill -ne 'TBD' -and $script:AnchorSteps -and $script:AnchorSteps -ne 'TBD')
}
function Test-PostChangeCosineReady {
    if (-not $script:ExpectMeanCos) { return $false }
    $c = $script:ExpectMeanCos[8]
    return [bool]($c -and $c -ne 'TBD')
}

function Test-GameRunning { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(Minecraft.*|javaw)$' }).Count -gt 0 }

# Waits (up to $MaxMin) until no other GPU-BUSY* marker and no other engine process exists. Returns $null when free, else a reason.
function Wait-MachineFree {
    param([int]$MaxMin = $script:WaitMaxMin)
    $t0 = Get-Date
    while ($true) {
        $other = @(Get-ChildItem 'D:\scratch\GPU-BUSY*' -ErrorAction SilentlyContinue | Where-Object { $_.FullName -ne $script:Marker })
        $eng = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(nq2_glimmer|pchie_pet|test_glimmer_stream|test_u8|u_dtc)' })
        if ($other.Count -eq 0 -and $eng.Count -eq 0) { break }
        if (((Get-Date) - $t0).TotalMinutes -gt $MaxMin) { return ('busy {0} min: {1} {2}' -f $MaxMin, (($other | ForEach-Object Name) -join ','), (($eng | ForEach-Object ProcessName) -join ',')) }
        Start-Sleep 15
    }
    if (Test-GameRunning) { return 'a game is running (yielding to JD)' }
    return $null
}

# One child process: BelowNormal, marker held, game + RAM watchdog, timeout. Output goes to $Dir\out.txt and err.txt.
function Invoke-Proc {
    param([string]$Name, [string]$Exe, [string]$ArgString, [string]$Dir, [int]$TimeoutMin = 90, [int64]$Affinity = 0, [string]$Cwd = '')
    $r = [ordered]@{ Name = $Name; Status = 'DRYRUN'; Exit = $null; Wall = 0; Out = (Join-Path $Dir 'out.txt'); Err = (Join-Path $Dir 'err.txt'); Dir = $Dir }
    if ($script:DryRun) { Write-Host ("  DRYRUN {0}: {1} {2}" -f $Name, $Exe, $ArgString); return [pscustomobject]$r }
    New-Item -ItemType Directory -Force $Dir | Out-Null
    $why = Wait-MachineFree
    if ($why) { $r.Status = 'SKIPPED'; $r.Exit = 'busy'; $r.Why = $why; return [pscustomobject]$r }
    Set-Content $script:Marker ("seven DTC battery {0} started {1} ET; deleted when done" -f $Name, (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
    $t0 = Get-Date; $status = 'ok'
    try {
        $sp = @{ FilePath = $Exe; NoNewWindow = $true; PassThru = $true; RedirectStandardOutput = $r.Out; RedirectStandardError = $r.Err }
        # Start-Process rejects a null or empty ArgumentList; omit the key when there are no args.
        if ($ArgString) { $sp.ArgumentList = $ArgString }
        if ($Cwd) { $sp.WorkingDirectory = $Cwd }
        $p = Start-Process @sp
        $null = $p.Handle
        try { $p.PriorityClass = 'BelowNormal'; if ($Affinity) { $p.ProcessorAffinity = [IntPtr]$Affinity } } catch {}
        while (-not $p.HasExited) {
            Start-Sleep 3
            try { $av = [int](Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue } catch { $av = 99999 }
            if ($av -lt $script:MinAvailMB) { $status = "ABORTED_RAM_$av"; Stop-Process -Id $p.Id -Force; break }
            if (Test-GameRunning) { $status = 'ABORTED_GAME'; Stop-Process -Id $p.Id -Force; break }
            if (((Get-Date) - $t0).TotalMinutes -gt $TimeoutMin) { $status = 'TIMEOUT'; Stop-Process -Id $p.Id -Force; break }
        }
        $p.WaitForExit()
        $r.Exit = $p.ExitCode
    } finally { Remove-Item $script:Marker -ErrorAction SilentlyContinue }
    $r.Wall = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    $r.Status = if ($status -eq 'ok') { if ($r.Exit -eq 0) { 'ran' } else { "EXIT_$($r.Exit)" } } else { $status }
    return [pscustomobject]$r
}

# The engine: copies the built exe once per battery (so a rebuild mid-run cannot change it), then runs runids on the G01 prompt.
function Get-EngineExe {
    param([string]$Exe = '')
    if (-not $Exe) { $Exe = Join-Path $script:Repo 'build\glimmer-live\nq2_glimmer_live.exe' }
    if ($script:DryRun -or -not (Test-Path $Exe)) { return $Exe }
    $h = (Get-FileHash $Exe -Algorithm SHA256).Hash.Substring(0, 8)
    $c = Join-Path $script:Work ("bin\nq2_glimmer_live-{0}.exe" -f $h)
    if (-not (Test-Path $c)) { Copy-Item $Exe $c }
    return $c
}

function Test-EngineHasFlag {   # cheap check that the exe was built with a flag: scans its bytes for the ASCII text
    param([string]$Exe, [string]$Flag)
    if (-not (Test-Path $Exe)) { return $false }
    $b = [IO.File]::ReadAllBytes($Exe); $s = [Text.Encoding]::ASCII.GetString($b)
    return $s.Contains($Flag)
}

function Invoke-Engine {
    param([string]$Name, [string[]]$Extra = @(), [string]$Exe, [string]$Dir, [int]$Threads = 8, [int]$Gen = 16, [int]$Width = 8,
          [string]$IdList = '', [switch]$NoDumps, [switch]$NoGpu = $false, [int]$TimeoutMin = 90, [int64]$Affinity = 0)
    if (-not $IdList) { $IdList = $script:Ids }
    $a = @('--ckpt', $script:Ckpt, '--pack', $script:Pack[$Width], '--threads', $Threads, '--gen', $Gen)
    if ($Width -eq 8) { $a += @('--mirror', $script:Mirror) }
    if (-not $NoDumps) { $a += @('--dump-logits', (Join-Path $Dir 'prefill.bin'), '--dump-steps', (Join-Path $Dir 'steps.bin')) }
    $a += $Extra
    $a += @('runids', $IdList)
    $r = Invoke-Proc -Name $Name -Exe $Exe -ArgString ($a -join ' ') -Dir $Dir -TimeoutMin $TimeoutMin -Affinity $Affinity
    if ($r.Status -eq 'DRYRUN') { return $r }
    $r | Add-Member -NotePropertyName PrefillHash -NotePropertyValue (Get-Hash16 (Join-Path $Dir 'prefill.bin')) -Force
    $r | Add-Member -NotePropertyName StepsHash   -NotePropertyValue (Get-Hash16 (Join-Path $Dir 'steps.bin')) -Force
    $o = if (Test-Path $r.Out) { Get-Content $r.Out -Raw } else { '' }; if ($null -eq $o) { $o = '' }
    $m = [regex]::Match($o, 'prefill: ([\d.]+) s for (\d+) positions'); if ($m.Success) { $r | Add-Member PrefillS ([double]$m.Groups[1].Value) -Force; $r | Add-Member PrefillPos ([int]$m.Groups[2].Value) -Force }
    $m = [regex]::Match($o, 'decode: ([\d.]+) s for (\d+) tokens \(([\d.]+) s per token\)'); if ($m.Success) { $r | Add-Member DecodeS ([double]$m.Groups[1].Value) -Force; $r | Add-Member DecodeTok ([int]$m.Groups[2].Value) -Force; $r | Add-Member SPerTok ([double]$m.Groups[3].Value) -Force }
    $m = [regex]::Match($o, 'generated ids:([^\r\n]*)'); if ($m.Success) { $r | Add-Member GenIds ($m.Groups[1].Value.Trim()) -Force }
    $m = [regex]::Match($o, 'fast path: ([^\r\n]*)'); if ($m.Success) { $r | Add-Member FastPath ($m.Groups[1].Value.Trim()) -Force }
    return $r
}

# Pushes the pack out of the Windows file cache by reading an unrelated large file once (read-only). For cold timings.
function Clear-FileCache {
    if ($script:DryRun) { Write-Host '  DRYRUN cold start: read the eviction file once to push the pack out of the file cache'; return }
    if (-not (Test-Path $script:EvictFile)) { Write-Host 'cold start: eviction file missing, cold == warm for this run'; return }
    $fs = [IO.File]::OpenRead($script:EvictFile); $buf = New-Object byte[] (8MB)
    try { while ($fs.Read($buf, 0, $buf.Length) -gt 0) { } } finally { $fs.Close() }
}

function Show-SequencePin {   # records whether Cortana's published sequence doc exists
    if (Test-Path $script:SeqDoc) { 'DTC-LANE1-SEQUENCE.md: present, sha256 {0}' -f (Get-FileHash $script:SeqDoc -Algorithm SHA256).Hash.Substring(0, 16) }
    else { 'DTC-LANE1-SEQUENCE.md: ABSENT (PLACEHOLDER if absent: using the sequence pinned in the u8_dtc.h header comment: 8 lanes, part[j] += TF, acc[j] = fmaf(sd, part[j], acc[j]), tree ((0+4)+(2+6))+((1+5)+(3+7)))' }
}

# Builds a small test exe out of tree with the repo's own flags, only when asked.
function Build-Tool {
    param([string]$Source, [string]$OutName, [string[]]$Flags)
    $o = Join-Path $script:Work ("bin\" + $OutName)
    if ($script:DryRun) { Write-Host ("  DRYRUN gcc {0} {1} -> {2}" -f ($Flags -join ' '), $Source, $o); return $o }
    $env:Path = $script:Gcc + ';' + $env:Path
    Push-Location (Join-Path $script:Repo 'main\tools')
    try { & gcc @Flags -o $o $Source -lm 2>&1 | Out-Host } finally { Pop-Location }
    if ($LASTEXITCODE -ne 0) { throw "build failed: $Source" }
    return $o
}



