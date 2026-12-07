# 02-first-token-5of5.ps1 - battery item 2: engine level, pack-vs-bf16 first-token agreement 5/5 at U4, U6 and U8
# (the Dec 4 standard: Elfie's `validate` mode, five fixed prompts, mean logit cosine 0.9969 / 0.99985 / 0.99999),
# and the child-pack probes.
#   Reused: `validate` mode of nq2_glimmer_infer (the Dec 4 reference engine, build\glimmer\) and of nq2_glimmer_live
#   (same mode, same prompts, same --ref / --dump-ref switches). Nothing is rewritten.
#   Step 1 (once): the bf16 reference logits for the 5 prompts (validate with no pack), dumped with --dump-ref and
#                  reused by every later run with --ref (the bf16 pass is the slow one).
#   Step 2: per width, per variant: --no-dtc (regression: must equal the Dec 4 numbers) and --dtc (Lane 1).
#           PASS = "first-token agreement: 5/5" and mean logit cosine within 1e-5 of the --no-dtc variant.
#   Step 3: child-pack probes. NOT FOUND AS A NAMED HARNESS in the ntse tree. The closest existing checks are the PCHIE
#           U8-seat suites test_feed_pack and test_u8_seat_guard (child-pack feed + seat policy), built and run here only if
#           the PCHIE weekly copy and its prebuilt libpchie.a are present. Confirm with Elfie/Cortana what "child-pack probes" means.
param([int[]]$Widths = @(8, 6, 4), [string[]]$Variants = @('no-dtc', 'dtc'), [switch]$IncludeReferenceEngine, [switch]$SkipChild,
      [string]$Exe = '', [switch]$Go, [switch]$DataConfirmedFree)
. "$PSScriptRoot\common.ps1"
Initialize-Battery -Go:$Go -DataConfirmedFree:$DataConfirmedFree
$item = '2'
Write-Host (Show-SequencePin)
$exe  = Get-EngineExe $Exe
$infer = Join-Path $script:Repo 'build\glimmer\nq2_glimmer_infer.exe'
$ref  = Join-Path $script:Work 'ref\bf16-ref-5prompts.bin'
$pk   = @{ 4 = '--pack4'; 6 = '--pack6'; 8 = '--pack8' }
$dec4 = @{ 4 = 0.9969; 6 = 0.99985; 8 = 0.99999 }
function Parse-Validate([string]$t, [int]$w) {
    $a = [regex]::Match($t, "== U$w first-token agreement: (\d+)/(\d+) ==")
    $cos = [regex]::Matches($t, 'logit cos ([\d.]+)') | ForEach-Object { [double]$_.Groups[1].Value }
    [pscustomobject]@{ Ok = $a.Success; Agree = if ($a.Success) { [int]$a.Groups[1].Value } else { -1 }; Of = if ($a.Success) { [int]$a.Groups[2].Value } else { 0 }
                       MeanCos = if ($cos) { ($cos | Measure-Object -Average).Average } else { -1 } }
}
# Step 1: the bf16 reference, once. Uses the live engine's validate with no pack given.
if (-not (Test-Path $ref) -or $script:DryRun) {
    $r = Invoke-Proc -Name 'bf16-ref' -Exe $exe -ArgString "--ckpt $($script:Ckpt) --threads 8 --dump-ref $ref validate" -Dir (Join-Path $script:Work 'runs\item2\ref') -TimeoutMin 120
    if ($r.Status -ne 'DRYRUN') { Add-Result $item 'bf16 reference dump (5 prompts)' $(if ((Test-Path $ref) -and $r.Status -eq 'ran') { 'PASS' } else { 'FAIL' }) "status $($r.Status), wall $($r.Wall) s, $ref" }
    else { Add-Result $item 'bf16 reference dump (5 prompts)' 'DRYRUN' 'one bf16 forward pass over the 5 prompts, then cached' }
}
$cosBy = @{}
foreach ($w in $Widths) {
    if ($IncludeReferenceEngine) {   # the Dec 4 engine itself, to show the standard still reproduces on this machine
        $r = Invoke-Proc -Name "infer-U$w" -Exe $infer -ArgString "--ckpt $($script:Ckpt) --threads 8 validate --ref $ref $($pk[$w]) $($script:Pack[$w])" -Dir (Join-Path $script:Work "runs\item2\infer-U$w") -TimeoutMin 120
        if ($r.Status -ne 'DRYRUN') { $p = Parse-Validate (Get-Content $r.Out -Raw) $w; Add-Result $item "reference engine nq2_glimmer_infer U$w" $(if ($p.Ok -and $p.Agree -eq $p.Of -and $p.Of -eq 5) { 'PASS' } else { 'FAIL' }) "agree $($p.Agree)/$($p.Of), mean cos $($p.MeanCos) (Dec 4: $($dec4[$w]))" }
        else { Add-Result $item "reference engine nq2_glimmer_infer U$w" 'DRYRUN' 'validate --ref' }
    }
    foreach ($v in $Variants) {
        $extra = if ($v -eq 'dtc') { '--dtc' } else { '--no-dtc' }
        $r = Invoke-Proc -Name "live-U$w-$v" -Exe $exe -ArgString "--ckpt $($script:Ckpt) --threads 8 $extra validate --ref $ref $($pk[$w]) $($script:Pack[$w])" -Dir (Join-Path $script:Work "runs\item2\live-U$w-$v") -TimeoutMin 120
        if ($r.Status -eq 'DRYRUN') { Add-Result $item "live engine U$w --$v validate 5/5" 'DRYRUN' 'validate --ref'; continue }
        if ($r.Status -eq 'SKIPPED') { Add-Result $item "live engine U$w --$v" 'SKIPPED' $r.Why; continue }
        $p = Parse-Validate (Get-Content $r.Out -Raw) $w
        $cosBy["$w-$v"] = $p.MeanCos
        $ok = $p.Ok -and $p.Agree -eq 5 -and $p.Of -eq 5
        $note = ''
        if ($v -eq 'dtc' -and $cosBy.ContainsKey("$w-no-dtc") -and [math]::Abs($p.MeanCos - $cosBy["$w-no-dtc"]) -gt 1e-5) { $ok = $false; $note = ' cos moved more than 1e-5 from --no-dtc' }
        if ($v -eq 'dtc' -and $w -ne 8) { $note += ' (engine Lane 1 is U8 only: U6/U4 take the unchanged path, so this repeats --no-dtc)' }
        Add-Result $item "live engine U$w --$v validate 5/5" $(if ($ok) { 'PASS' } else { 'FAIL' }) "agree $($p.Agree)/$($p.Of), mean cos $($p.MeanCos) (Dec 4: $($dec4[$w]))$note"
    }
}
# Step 3: child-pack probes (closest existing suites; see header)
if (-not $SkipChild) {
    $pc  = 'D:\scratch\pchie-2026-12-06'
    $lib = 'D:\scratch\research-magnitude-2026-12-06\core-tests\libpchie.a'
    if (-not ((Test-Path $pc) -and (Test-Path $lib))) { Add-Result $item 'child-pack probes' 'PENDING' 'no named harness found; PCHIE copy or prebuilt libpchie.a missing. Ask Elfie/Cortana which probes they mean.' }
    else {
        foreach ($t in 'test_feed_pack', 'test_u8_seat_guard') {
            $o = Join-Path $script:Work "bin\$t.exe"
            $cmd = "gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Iinclude -Isrc/ternary -D__USE_MINGW_ANSI_STDIO=1 tests\$t.c tests\test_util.c $lib -static -lm -lpthread -lshell32 -lbcrypt -o $o"
            if ($script:DryRun) { Add-Result $item "child-pack suite $t" 'DRYRUN' $cmd; continue }
            $env:Path = $script:Gcc + ';' + $env:Path
            Push-Location $pc
            try { & gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Iinclude -Isrc/ternary -D__USE_MINGW_ANSI_STDIO=1 "tests\$t.c" tests\test_util.c $lib -static -lm -lpthread -lshell32 -lbcrypt -o $o 2>&1 | Out-Null } finally { Pop-Location }
            if ($LASTEXITCODE -ne 0) { Add-Result $item "child-pack suite $t" 'FAIL' 'build failed'; continue }
            $r = Invoke-Proc -Name $t -Exe $o -ArgString '' -Dir (Join-Path $script:Work "runs\item2\$t") -TimeoutMin 10 -Cwd $pc
            Add-Result $item "child-pack suite $t" $(if ($r.Status -eq 'ran') { 'PASS' } else { 'FAIL' }) "status $($r.Status), exit $($r.Exit)"
        }
    }
}
