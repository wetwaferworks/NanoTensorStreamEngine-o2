# 02-first-token-5of5.ps1 - battery item 2: Dec 5 pack validation of the U6 and U8 Glimmer packs,
# then pack-vs-bf16 first-token agreement 5/5 at U4, U6 and U8, on every engine build.
#
# JD's ruling (1:29 AM ET 2026-12-07, via Cortana): "child-pack probes" are the pack-validation
# and first-token agreement probes that proved the U6 and U8 children, with passing birthmarks
# from December 5. They must still pass after any engine change. See PROBES-AND-ANCHOR.md.
#
# Step 0 (once): PCHIE feedcheck.exe on the workstation U6 and U8 packs + manifests, the same
#           tool and expected stdout as D:\scratch\sync-check-2026-12-05\_logs\pchie-feed-u6.out.txt
#           and pchie-feed-u8.out.txt (2026-12-05 9:57-9:58 PM ET).
# Step 1 (once): bf16 reference logits for the 5 fixed prompts (validate with no pack), dumped
#           with --dump-ref and reused with --ref.
# Step 2: per width, per variant. Default variants: --no-dtc, --dtc, --gpu-stream CUDA,
#           --gpu-stream CUDA --dtc, --gpu-stream Vulkan, --gpu-stream Vulkan --dtc.
#           PASS = "first-token agreement: 5/5". Mean logit cosine is scored against
#           expected-hashes.ps1 (post-change slot) once that is filled in; until then cosine is
#           recorded only (pre-change figures are 0.996912 / 0.999846 / 0.999987). --dtc / GPU
#           variants must stay within 1e-5 of the --no-dtc mean at the same width (Lane 1 is U8
#           only; U6/U4 repeat the fused path).
# Step 3: extras, not substitutes: PCHIE test_feed_pack and test_u8_seat_guard, if the weekly
#           copy and libpchie.a are present.
#
# Dry run unless -Go (and -DataConfirmedFree) is given. Nothing heavy starts without that.
param(
    [int[]]$Widths = @(8, 6, 4),
    [string[]]$Variants = @('no-dtc', 'dtc', 'gpu-stream-cuda', 'gpu-stream-cuda-dtc', 'gpu-stream-vk', 'gpu-stream-vk-dtc'),
    [switch]$IncludeReferenceEngine,
    [switch]$SkipChild,
    [switch]$SkipExtras,
    [string]$Exe = '',
    [switch]$Go,
    [switch]$DataConfirmedFree
)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$item = '2'
Write-Host (Show-SequencePin)
$exe   = Get-EngineExe $Exe
$infer = Join-Path $script:Repo 'build\glimmer\nq2_glimmer_infer.exe'
$ref   = Join-Path $script:Work 'ref\bf16-ref-5prompts.bin'
$pk    = @{ 4 = '--pack4'; 6 = '--pack6'; 8 = '--pack8' }
# Expected identities and post-change slots: expected-hashes.ps1 (via common.ps1).
$feedExe = 'D:\scratch\sync-check-2026-12-05\_build\pchie\feedcheck.exe'
$packRoot = 'D:\models\muse-glimmer-30b-nanotensor'
$cosineReady = Test-PostChangeCosineReady

function Parse-Validate([string]$t, [int]$w) {
    $a = [regex]::Match($t, "== U$w first-token agreement: (\d+)/(\d+) ==")
    $cos = [regex]::Matches($t, 'logit cos ([\d.]+)') | ForEach-Object { [double]$_.Groups[1].Value }
    [pscustomobject]@{
        Ok = $a.Success
        Agree = if ($a.Success) { [int]$a.Groups[1].Value } else { -1 }
        Of = if ($a.Success) { [int]$a.Groups[2].Value } else { 0 }
        MeanCos = if ($cos) { ($cos | Measure-Object -Average).Average } else { -1 }
    }
}

function Get-VariantFlags([string]$v) {
    switch ($v) {
        'no-dtc'              { return '--no-dtc' }
        'dtc'                 { return '--dtc' }
        'gpu-stream-cuda'     { return '--no-dtc --gpu-stream --gpu-stream-backend cuda' }
        'gpu-stream-cuda-dtc' { return '--dtc --gpu-stream --gpu-stream-backend cuda' }
        'gpu-stream-vk'       { return '--no-dtc --gpu-stream --gpu-stream-backend vk' }
        'gpu-stream-vk-dtc'   { return '--dtc --gpu-stream --gpu-stream-backend vk' }
        default               { throw "unknown variant $v" }
    }
}

# Step 0: Dec 5 pack validation (feedcheck) on the U6 and U8 workstation packs.
# Streams the whole pack; no GPU. Run once, not per variant.
if (-not $SkipChild) {
    foreach ($w in @(6, 8)) {
        $ex = $script:FeedExpect[$w]
        $packFile = Join-Path $packRoot ("glimmer30b-u{0}.nq2" -f $w)
        $man  = $packFile + 'manifest'
        $args = "$packFile $man"
        $case = "Dec 5 feedcheck U$w (gen $($ex.Gen))"
        if (-not (Test-Path $feedExe)) {
            Add-Result $item $case 'PENDING' "feedcheck.exe missing at $feedExe (the Dec 5 binary). See PROBES-AND-ANCHOR.md."
            continue
        }
        if ($script:DryRun) { Add-Result $item $case 'DRYRUN' "$feedExe $args"; continue }
        $r = Invoke-Proc -Name "feed-U$w" -Exe $feedExe -ArgString $args -Dir (Join-Path $script:Work "runs\item2\feed-U$w") -TimeoutMin 30
        if ($r.Status -ne 'ran') { Add-Result $item $case 'FAIL' "status $($r.Status), exit $($r.Exit)"; continue }
        $t = if (Test-Path $r.Out) { (Get-Content $r.Out -Raw) } else { '' }
        $ok = $t -match ("bits {0} tensors {1} generation {2}" -f $ex.Bits, $ex.Tensors, $ex.Gen) -and
              $t -match ("streamed {0} bytes, generation_ok=1 manifest_ok=1" -f $ex.Streamed)
        Add-Result $item $case $(if ($ok) { 'PASS' } else { 'FAIL' }) ("exit {0}, out: {1}" -f $r.Exit, ($t -replace '\s+', ' ').Trim())
    }
}

# Step 1: the bf16 reference, once. Uses the live engine's validate with no pack given.
if (-not (Test-Path $ref) -or $script:DryRun) {
    $r = Invoke-Proc -Name 'bf16-ref' -Exe $exe -ArgString "--ckpt $($script:Ckpt) --threads 8 --dump-ref $ref validate" -Dir (Join-Path $script:Work 'runs\item2\ref') -TimeoutMin 120
    if ($r.Status -ne 'DRYRUN') { Add-Result $item 'bf16 reference dump (5 prompts)' $(if ((Test-Path $ref) -and $r.Status -eq 'ran') { 'PASS' } else { 'FAIL' }) "status $($r.Status), wall $($r.Wall) s, $ref" }
    else { Add-Result $item 'bf16 reference dump (5 prompts)' 'DRYRUN' 'one bf16 forward pass over the 5 prompts, then cached' }
}

$cosBy = @{}
foreach ($w in $Widths) {
    if ($IncludeReferenceEngine) {
        $r = Invoke-Proc -Name "infer-U$w" -Exe $infer -ArgString "--ckpt $($script:Ckpt) --threads 8 validate --ref $ref $($pk[$w]) $($script:Pack[$w])" -Dir (Join-Path $script:Work "runs\item2\infer-U$w") -TimeoutMin 120
        if ($r.Status -ne 'DRYRUN') {
            $p = Parse-Validate (Get-Content $r.Out -Raw) $w
            $ok = $p.Ok -and $p.Agree -eq 5 -and $p.Of -eq 5
            $note = ''
            if ($cosineReady) {
                if ([math]::Abs($p.MeanCos - [double]$script:ExpectMeanCos[$w]) -gt 1e-5) { $ok = $false; $note = ' mean cos moved more than 1e-5 from post-change expected-hashes.ps1' }
            } else { $note = " (post-change mean cos TBD; pre-change $($script:ExpectMeanCosPreFpcOff[$w]); 5/5 still required, cosine not scored)" }
            $expectNote = if ($cosineReady) { "expect $($script:ExpectMeanCos[$w])" } else { "pre-change $($script:ExpectMeanCosPreFpcOff[$w]), post-change TBD" }
            Add-Result $item "reference engine nq2_glimmer_infer U$w" $(if ($ok) { 'PASS' } else { 'FAIL' }) "agree $($p.Agree)/$($p.Of), mean cos $($p.MeanCos) ($expectNote)$note"
        } else { Add-Result $item "reference engine nq2_glimmer_infer U$w" 'DRYRUN' 'validate --ref' }
    }
    foreach ($v in $Variants) {
        $flags = Get-VariantFlags $v
        $r = Invoke-Proc -Name "live-U$w-$v" -Exe $exe -ArgString "--ckpt $($script:Ckpt) --threads 8 $flags validate --ref $ref $($pk[$w]) $($script:Pack[$w])" -Dir (Join-Path $script:Work "runs\item2\live-U$w-$v") -TimeoutMin 120
        if ($r.Status -eq 'DRYRUN') { Add-Result $item "live engine U$w $v validate 5/5" 'DRYRUN' "validate --ref $flags"; continue }
        if ($r.Status -eq 'SKIPPED') { Add-Result $item "live engine U$w $v" 'SKIPPED' $r.Why; continue }
        $p = Parse-Validate (Get-Content $r.Out -Raw) $w
        $cosBy["$w-$v"] = $p.MeanCos
        $ok = $p.Ok -and $p.Agree -eq 5 -and $p.Of -eq 5
        $note = ''
        $preCos = $script:ExpectMeanCosPreFpcOff[$w]
        if ($v -eq 'no-dtc') {
            if ($cosineReady) {
                if ([math]::Abs($p.MeanCos - [double]$script:ExpectMeanCos[$w]) -gt 1e-5) { $ok = $false; $note = ' mean cos moved more than 1e-5 from post-change expected-hashes.ps1' }
            } else { $note = " (post-change mean cos TBD; pre-change $preCos; 5/5 still required, cosine not scored)" }
        } elseif ($cosBy.ContainsKey("$w-no-dtc") -and [math]::Abs($p.MeanCos - $cosBy["$w-no-dtc"]) -gt 1e-5) {
            $ok = $false; $note = ' cos moved more than 1e-5 from --no-dtc'
        }
        if ($v -match 'dtc' -and $v -ne 'no-dtc' -and $w -ne 8) { $note += ' (engine Lane 1 is U8 only: U6/U4 take the fused path, so this repeats --no-dtc)' }
        if ($v -match 'gpu-stream' -and $w -ne 8) { $note += ' (--gpu-stream only takes U8 matrices; U6/U4 stay on the CPU path)' }
        if ($v -eq 'gpu-stream-vk-dtc') { $note += ' (live.c may still force --no-dtc on the Vulkan stream driver; see PROBES-AND-ANCHOR.md)' }
        $expectNote = if ($cosineReady) { "expect $($script:ExpectMeanCos[$w])" } else { "pre-change $preCos, post-change TBD" }
        Add-Result $item "live engine U$w $v validate 5/5" $(if ($ok) { 'PASS' } else { 'FAIL' }) "agree $($p.Agree)/$($p.Of), mean cos $($p.MeanCos) ($expectNote)$note"
    }
}

# Step 3: extras (closest PCHIE seat/feed suites; not the Dec 5 Glimmer probes)
if (-not $SkipExtras) {
    $pc  = 'D:\scratch\pchie-2026-12-06'
    $lib = 'D:\scratch\research-magnitude-2026-12-06\core-tests\libpchie.a'
    if (-not ((Test-Path $pc) -and (Test-Path $lib))) { Add-Result $item 'extras test_feed_pack / test_u8_seat_guard' 'PENDING' 'PCHIE copy or prebuilt libpchie.a missing; extras skipped. Dec 5 feedcheck and validate 5/5 are the child-pack probes.' }
    else {
        foreach ($t in 'test_feed_pack', 'test_u8_seat_guard') {
            $o = Join-Path $script:Work "bin\$t.exe"
            $cmd = "gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Iinclude -Isrc/ternary -D__USE_MINGW_ANSI_STDIO=1 tests\$t.c tests\test_util.c $lib -static -lm -lpthread -lshell32 -lbcrypt -o $o"
            if ($script:DryRun) { Add-Result $item "extra suite $t" 'DRYRUN' $cmd; continue }
            $env:Path = $script:Gcc + ';' + $env:Path
            Push-Location $pc
            try { & gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Iinclude -Isrc/ternary -D__USE_MINGW_ANSI_STDIO=1 "tests\$t.c" tests\test_util.c $lib -static -lm -lpthread -lshell32 -lbcrypt -o $o 2>&1 | Out-Null } finally { Pop-Location }
            if ($LASTEXITCODE -ne 0) { Add-Result $item "extra suite $t" 'FAIL' 'build failed'; continue }
            # These suites take no CLI args. Do not pass -ArgString '' : Start-Process rejects a null or empty ArgumentList.
            $r = Invoke-Proc -Name $t -Exe $o -Dir (Join-Path $script:Work "runs\item2\$t") -TimeoutMin 10 -Cwd $pc
            Add-Result $item "extra suite $t" $(if ($r.Status -eq 'ran') { 'PASS' } else { 'FAIL' }) "status $($r.Status), exit $($r.Exit)"
        }
    }
}
