# 06-gpu-vs-cpu.ps1 - battery item 6: every backend gives the CPU's bytes (G01, --gen 16, --no-spec), then the SEGA-4 end-to-end check.
#   6a  backends resident (default GPU tail, no --gpu-stream), cuda (--gpu-stream --gpu-stream-backend cuda),
#       vk (--gpu-stream --gpu-stream-backend vk), each x --dtc/--no-dtc x threads 1/4/8, compared with compare-dumps.ps1 against
#       the CPU run at the same mode and thread count (item 4's run when present), against the expected hashes, and same ids.
#       A run only counts if its backend engaged (status lines checked) and did not drop to the CPU or turn DTC off.
#   6b  SEGA-4: --spec 4 on G01 and on the repeating prompt, CPU vs CUDA vs Vulkan --gpu-stream, both modes, 8 threads;
#       also --spec 4 vs --no-spec on the CPU (speculation must not move the bytes).
#   6c  canaries (GPU not used / fallback, and dump hash matches the CPU hash for that mode) and the GPU self-tests / cross test (test_glimmer_stream, test_glimmer_stream_vk, test_gs_cross_vk).
param([int[]]$Threads = @(1, 4, 8), [string[]]$Backends = @('resident', 'cuda', 'vk'), [string[]]$Modes = @('dtc', 'no-dtc'), [int]$Gen = 16,
      [bool]$Spec = $true, [bool]$Canary = $true, [bool]$SelfTest = $true, [string]$Exe = '', [switch]$Go, [switch]$DataConfirmedFree)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$item = '6'
$exe = Get-EngineExe $Exe
$bf = @{ cpu = @('--no-gpu'); resident = @(); cuda = @('--gpu-stream', '--gpu-stream-backend', 'cuda'); vk = @('--gpu-stream', '--gpu-stream-backend', 'vk') }
function Get-Engaged($r, $b, $m) {   # returns '' when the backend engaged as asked, else the reason
    $o = (Get-Content $r.Out -Raw -ErrorAction SilentlyContinue) + (Get-Content $r.Err -Raw -ErrorAction SilentlyContinue)
    if ($o -match 'the rest of this run uses the CPU path') { return 'fell back to the CPU mid-run' }
    if ($m -eq 'dtc' -and $o -match 'dtc: off for this run') { return 'DTC turned off' }
    switch ($b) {
        'cpu'      { if ($o -notmatch 'gpu: off \(--no-gpu\)') { return 'no --no-gpu line' } }
        'resident' { if ($o -notmatch '(?m)^gpu: NVIDIA') { return 'resident tail not loaded' }; if ($m -eq 'dtc' -and $o -notmatch 'dtc: resident GPU tail on Lane 1') { return 'resident Lane 1 line missing' } }
        'cuda'     { if ($o -match 'CUDA not used' -or $o -notmatch '(?m)^gpu-stream: (gpu-stream: )?NVIDIA') { return 'CUDA stream not engaged' }; if ($m -eq 'dtc' -and $o -notmatch 'DTC Lane 1 on the GPU') { return 'CUDA Lane 1 line missing' } }
        'vk'       { if ($o -match 'Vulkan not used' -or $o -notmatch '\(Vulkan \d') { return 'Vulkan stream not engaged' }; if ($m -eq 'dtc' -and $o -notmatch 'DTC Lane 1 on Vulkan') { return 'Vulkan Lane 1 line missing' } }
    }
    return ''
}
function Compare-Run($ref, $x, $case, $ep, $es, $b, $m) {
    if ($x.Status -eq 'DRYRUN') { Add-Result $item $case 'DRYRUN' "compare-dumps vs CPU; expect $ep / $es"; return }
    if ($x.Status -ne 'ran' -or $ref.Status -ne 'ran') { Add-Result $item $case 'SKIPPED' "status $($ref.Status)/$($x.Status) $($ref.Why) $($x.Why)"; return }
    $s = & $script:CompareDumps -A (Join-Path $ref.Dir 'steps.bin') -B (Join-Path $x.Dir 'steps.bin')
    $p = & $script:CompareDumps -A (Join-Path $ref.Dir 'prefill.bin') -B (Join-Path $x.Dir 'prefill.bin') -StepBytes 808192
    $eng = Get-Engaged $x $b $m
    $hashOk = (-not $ep) -or ($x.PrefillHash -eq $ep -and $x.StepsHash -eq $es)
    $ok = ($s -like 'MATCH*' -and $p -like 'MATCH*' -and $x.GenIds -eq $ref.GenIds -and $hashOk -and -not $eng)
    Add-Result $item $case $(if ($ok) { 'PASS' } else { 'FAIL' }) "prefill $($x.PrefillHash) steps $($x.StepsHash) (expect $(if ($ep) { "$ep / $es" } else { 'CPU twin' })); vs CPU steps: $s; prefill: $p; ids same: $($x.GenIds -eq $ref.GenIds) [$($x.GenIds)]; engaged: $(if ($eng) { $eng } else { 'yes' })"
}
function Get-CpuRef($m, $n, $ids, $gen, $tag, $extra) {
    $d4 = Join-Path $script:Work "runs\item4\$m-t$n"
    if (-not $tag -and -not $script:DryRun -and (Test-Path "$d4\steps.bin") -and (Test-Path "$d4\out.txt")) {
        $r = [pscustomobject]@{ Name = "cpu-$m-t$n (item 4)"; Status = 'ran'; Dir = $d4; Out = "$d4\out.txt"; Err = "$d4\err.txt"; PrefillHash = (Get-Hash16 "$d4\prefill.bin"); StepsHash = (Get-Hash16 "$d4\steps.bin") }
        $mm = [regex]::Match((Get-Content "$d4\out.txt" -Raw), 'generated ids:([^\r\n]*)'); $r | Add-Member GenIds $(if ($mm.Success) { $mm.Groups[1].Value.Trim() } else { '' })
        return $r
    }
    return Invoke-Engine -Name "cpu-$m-t$n$tag" -Extra (@('--no-gpu', "--$m") + $extra) -Exe $exe -Dir (Join-Path $script:Work "runs\item6\cpu$tag-$m-t$n") -Threads $n -Gen $gen -IdList $ids -TimeoutMin 150
}
# 6a
foreach ($m in $Modes) {
    $ep = if ($m -eq 'dtc') { $script:Lane1Prefill } else { $script:AnchorPrefill }
    $es = if ($m -eq 'dtc') { $script:Lane1Steps } else { $script:AnchorSteps }
    foreach ($n in $Threads) {
        $ref = Get-CpuRef $m $n $script:Ids $Gen '' @('--no-spec')
        foreach ($b in $Backends) {
            $x = Invoke-Engine -Name "$b-$m-t$n" -Extra ($bf[$b] + @("--$m", '--no-spec')) -Exe $exe -Dir (Join-Path $script:Work "runs\item6\$b-$m-t$n") -Threads $n -Gen $Gen -TimeoutMin 150
            Compare-Run $ref $x "6a $b --$m t$n (G01) vs CPU" $ep $es $b $m
        }
    }
}
# 6b SEGA-4
if ($Spec) {
    foreach ($pr in @(@{ T = 'g01'; Ids = $script:Ids; Gen = $Gen }, @{ T = 'rep'; Ids = $script:RepIds; Gen = 12 })) {
        foreach ($m in $Modes) {
            $ep = $null; $es = $null
            if ($pr.T -eq 'g01') { $ep = if ($m -eq 'dtc') { $script:Lane1Prefill } else { $script:AnchorPrefill }; $es = if ($m -eq 'dtc') { $script:Lane1Steps } else { $script:AnchorSteps } }
            $c = Get-CpuRef $m 8 $pr.Ids $pr.Gen "-$($pr.T)-spec4" @('--spec', '4')
            if ($pr.T -eq 'g01') { $ns = Get-CpuRef $m 8 $pr.Ids $pr.Gen '' @('--no-spec') }
            else { $ns = Get-CpuRef $m 8 $pr.Ids $pr.Gen "-$($pr.T)-nospec" @('--no-spec') }
            Compare-Run $ns $c "6b CPU --spec 4 vs --no-spec --$m ($($pr.T))" $ep $es 'cpu' $m
            if ($c.Status -eq 'ran') { $dl = (Get-Content $c.Out | Select-String 'drafts:' | ForEach-Object { $_.Line.Trim() }) -join ' '; Add-Result $item "6b CPU --spec 4 drafts --$m ($($pr.T))" 'INFO' $dl }
            foreach ($b in @('cuda', 'vk')) {
                $x = Invoke-Engine -Name "$b-$($pr.T)-spec4-$m" -Extra ($bf[$b] + @("--$m", '--spec', '4')) -Exe $exe -Dir (Join-Path $script:Work "runs\item6\$b-$($pr.T)-spec4-$m") -Threads 8 -Gen $pr.Gen -IdList $pr.Ids -TimeoutMin 150
                Compare-Run $c $x "6b SEGA-4 $b --spec 4 --$m ($($pr.T)) vs CPU --spec 4" $ep $es $b $m
            }
        }
    }
}
# 6c canaries and self-tests
if ($Canary) {
    $ref = Get-CpuRef 'no-dtc' 8 $script:Ids $Gen '' @('--no-spec')
    foreach ($b in @('cuda', 'vk')) {
        # Canary must make the stream self-test fail so the engine falls back to CPU. Assert that
        # fallback (GPU not used) and a dump hash that matches the CPU --no-dtc hash. Do not
        # require the dumps to DIFFER: after a correct fallback they match the CPU.
        $x = Invoke-Engine -Name "canary-$b" -Extra ($bf[$b] + @('--gpu-stream-canary', '--no-dtc', '--no-spec')) -Exe $exe -Dir (Join-Path $script:Work "runs\item6\canary-$b") -Threads 8 -Gen $Gen -TimeoutMin 150
        if ($x.Status -eq 'DRYRUN') { Add-Result $item "6c canary $b" 'DRYRUN' 'GPU not used (fallback) and dump hash matches CPU --no-dtc'; continue }
        if ($x.Status -ne 'ran' -or $ref.Status -ne 'ran') { Add-Result $item "6c canary $b" 'SKIPPED' "$($x.Status) $($x.Why)"; continue }
        $s = & $script:CompareDumps -A (Join-Path $ref.Dir 'steps.bin') -B (Join-Path $x.Dir 'steps.bin')
        $o = ((Get-Content $x.Out -Raw -ErrorAction SilentlyContinue) + (Get-Content $x.Err -Raw -ErrorAction SilentlyContinue))
        if ($null -eq $o) { $o = '' }
        $unused = if ($b -eq 'cuda') { $o -match 'CUDA not used' } else { $o -match 'Vulkan not used' }
        $hashOk = ($s -like 'MATCH*') -and ($x.StepsHash -eq $ref.StepsHash)
        $fb = if ($unused) { 'GPU not used (fallback)' } else { 'GPU was used (no fallback line)' }
        $hs = if ($hashOk) { "steps $s CPU hash $($ref.StepsHash)" } else { "steps $s hash $($x.StepsHash) vs CPU $($ref.StepsHash)" }
        Add-Result $item "6c canary $b (fallback + CPU match)" $(if ($unused -and $hashOk) { 'PASS' } else { 'FAIL' }) "$fb; $hs"
    }
    Add-Result $item '6c compare-dumps byte-flip canary' $(if ((& $script:CompareDumps -SelfTest) -like '*PASS*') { 'PASS' } else { 'FAIL' }) ''
}
if ($SelfTest) {
    $u8 = $script:Pack[8]
    $tests = @(
        @{ N = 'cuda-selftest'; E = 'build\gpustream\test_glimmer_stream.exe'; A = "$u8 2600 40"; Env = $true },
        @{ N = 'vk-selftest'; E = 'build\gpustream-vk\test_glimmer_stream_vk.exe'; A = "$u8 2600 1000"; Env = $false },
        @{ N = 'cross-cuda-vk'; E = 'build\gpustream-vk\test_gs_cross_vk.exe'; A = "$u8 900 200"; Env = $false })
    foreach ($t in $tests) {
        $te = Join-Path $script:Repo $t.E
        if (-not (Test-Path $te) -and -not $script:DryRun) { Add-Result $item "6c $($t.N)" 'SKIPPED' 'test exe not built'; continue }
        if ($t.Env) { $env:GS_SLOT_CASES = '0' }
        $r = Invoke-Proc -Name $t.N -Exe $te -ArgString $t.A -Dir (Join-Path $script:Work "runs\item6\$($t.N)") -TimeoutMin 60
        Remove-Item Env:\GS_SLOT_CASES -ErrorAction SilentlyContinue
        if ($r.Status -eq 'DRYRUN') { Add-Result $item "6c $($t.N)" 'DRYRUN' $t.A; continue }
        $o = Get-Content $r.Out -Raw -ErrorAction SilentlyContinue
        $pass = ($r.Status -eq 'ran' -and $o -match 'PASS: 0 failing checks')
        $det = "exe built $((Get-Item $te).LastWriteTime.ToString('yyyy-MM-dd HH:mm')) ET; " + ((($o -split "`n") | Where-Object { $_ -match 'lane 1 sweeps|PASS: |FAIL' } | ForEach-Object { $_.Trim() }) -join ' | ')
        if ($t.N -eq 'cross-cuda-vk') { $pass = $pass -and ($o -match "lane 1 sweeps.*hash cuda $($script:CrossLane1Sweeps) vk $($script:CrossLane1Sweeps)"); $det += "; expect Lane 1 sweeps $($script:CrossLane1Sweeps) both" }
        Add-Result $item "6c $($t.N)" $(if ($pass) { 'PASS' } else { 'FAIL' }) $det
    }
}