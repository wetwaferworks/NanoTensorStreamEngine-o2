# compare-dumps.ps1 - compare two --dump-steps files (one VOCAB-float distribution
# per step, 202,048 x 4 = 808,192 bytes) and name the first differing step.
#   compare-dumps.ps1 -A cpu.bin -B stream.bin      -> MATCH or DIFFER at step k
#   compare-dumps.ps1 -SelfTest                      -> the byte-flip canary: must report DIFFER at step 1
param([string]$A, [string]$B, [int]$StepBytes = 808192, [switch]$SelfTest)
function Compare-Dumps([string]$a, [string]$b, [int]$sb) {
    $ha = (Get-FileHash $a -Algorithm SHA256).Hash; $hb = (Get-FileHash $b -Algorithm SHA256).Hash
    $la = (Get-Item $a).Length; $lb = (Get-Item $b).Length
    if ($ha -eq $hb) { return "MATCH sha256 $ha ($([math]::Floor($la / $sb)) steps)" }
    $fa = [IO.File]::OpenRead($a); $fb = [IO.File]::OpenRead($b)
    try {
        $ba = New-Object byte[] $sb; $bb = New-Object byte[] $sb; $k = 0
        while ($true) {
            $na = $fa.Read($ba, 0, $sb); $nb = $fb.Read($bb, 0, $sb)
            if ($na -eq 0 -and $nb -eq 0) { break }
            if ($na -ne $nb) { return "DIFFER at step $k (lengths $la vs $lb); sha256 $ha vs $hb" }
            for ($i = 0; $i -lt $na; $i++) { if ($ba[$i] -ne $bb[$i]) { return "DIFFER at step $k (token id $([math]::Floor($i / 4)), byte $i); sha256 $ha vs $hb" } }
            $k++
        }
        return "DIFFER (same steps, hash differs?) sha256 $ha vs $hb"
    } finally { $fa.Close(); $fb.Close() }
}
if ($SelfTest) {
    $t = Join-Path $env:TEMP "gs-dump-canary"; New-Item -ItemType Directory -Force $t | Out-Null
    $x = New-Object byte[] (3 * $StepBytes); (New-Object Random 20261206).NextBytes($x)
    [IO.File]::WriteAllBytes("$t\a.bin", $x); [IO.File]::WriteAllBytes("$t\b.bin", $x)
    $same = Compare-Dumps "$t\a.bin" "$t\b.bin" $StepBytes
    $x[$StepBytes + 4 * 1234 + 2] = $x[$StepBytes + 4 * 1234 + 2] -bxor 1
    [IO.File]::WriteAllBytes("$t\b.bin", $x)
    $diff = Compare-Dumps "$t\a.bin" "$t\b.bin" $StepBytes
    Remove-Item $t -Recurse -Force
    "identical copy: $same"
    "one byte flipped in step 1, token 1234: $diff"
    if ($same -like 'MATCH*' -and $diff -like 'DIFFER at step 1 (token id 1234*') { "CANARY FIRES: PASS" } else { "CANARY: FAIL" }
    return
}
Compare-Dumps $A $B $StepBytes
