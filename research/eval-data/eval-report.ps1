# eval-report.ps1 (scratch, Mr Data, 2026-11-30): grades one eval-pack output folder.
# Flips are named per item against the bf16 row ('ref') of the same run, and against the earlier
# reference rows (tf\PS9A3-detail.tsv, tf\PS9term8-detail.tsv), so the ref row itself is checked too.
# Usage: .\eval-report.ps1 -Dir out\TAG [-Exe reader.exe] [-PackArgs '...']
param([Parameter(Mandatory)][string]$Dir, [string]$Exe = '', [string]$PackArgs = '')
$R = 'D:\scratch\ntse-o2-2026-11-27\build\retention'
function Det($f) { $h = @{}; foreach ($l in Get-Content $f) { $c = $l -split "`t"; if ($c.Count -lt 7) { continue }; $h["$($c[0])|$($c[1])"] = [pscustomobject]@{ cfg=$c[0]; id=$c[1]; set=$c[2]; cat=$c[3]; nll=[double]$c[4]; first=$c[5]; all=$c[6] } }; $h }
function Rows($f) { foreach ($l in Get-Content $f) { $c = $l -split "`t"; $o = [ordered]@{ cfg = $c[0] }; foreach ($kv in $c[1..($c.Count-1)]) { $k,$v = $kv -split '=',2; $o[$k] = $v }; [pscustomobject]$o } }
function Flips($det, $cfg, $refDet, $refCfg) {
  foreach ($k in $det.Keys | ? { $_ -like "$cfg|*" }) { $a = $det[$k]; $b = $refDet["$refCfg|$($a.id)"]; if (-not $b) { continue }
    if ($a.first -ne $b.first -or $a.all -ne $b.all) {
      $dir = if (([int]$a.first + [int]$a.all) -gt ([int]$b.first + [int]$b.all)) { 'gain' } else { 'loss' }
      "{0} ({1}/{2}) first {3}->{4}, all {5}->{6}, NLL {7:N3}->{8:N3}, {9}" -f $a.id, $a.set, $a.cat, $b.first, $a.first, $b.all, $a.all, $b.nll, $a.nll, $dir } } }
$cpu = (Get-CimInstance Win32_Processor | select -First 1).Name.Trim()
$gitc = (git -C D:\scratch\ntse-o2-2026-11-27 log -1 --format='%h' 2>$null)
"# Eval report: $(Split-Path -Leaf $Dir) ($(Get-Date -f 'yyyy-MM-dd HH:mm') ET, TheWorkstation clock)"
"Machine: TheWorkstation, $cpu, CPU only (no GPU). Scratch HEAD $gitc. Reader $Exe (sha256 $((Get-FileHash $Exe).Hash.Substring(0,16).ToLower())), MSYS2 GCC 16.2.0, no debug sections (release-type; exact -O flags not recorded). Packs: $PackArgs"
""
"| Run | Threads (runner) | OS threads max | CPU s / wall s | Wall s | Config | First | All | NLL | Hash |"
"|---|---|---|---|---|---|---|---|---|---|"
$runs = Get-ChildItem $Dir -Filter *.tsv | ? { $_.Name -notmatch '-(detail|mon)\.tsv$' } | sort Name
$hashes = @{}
foreach ($run in $runs) { $n = $run.BaseName; $err = Get-Content "$Dir\$n.err" -EA SilentlyContinue
  $thr = ($err | Select-String '(\d+) threads' | select -First 1).Matches.Groups[1].Value
  $mon = Import-Csv "$Dir\$n-mon.tsv" -Delimiter "`t" -EA SilentlyContinue
  $mx = ($mon | % { [int]$_.os_threads } | measure -Maximum).Maximum; $last = $mon | select -Last 1
  $ratio = if ($last -and [double]($last.wall_s -replace ',','') -gt 0) { '{0:N2}' -f ([double]($last.cpu_s -replace ',','') / [double]($last.wall_s -replace ',','')) } else { '-' }
  foreach ($x in Rows $run.FullName) { $hashes["$($x.cfg)|$n"] = $x.hash; $set = if ($n -like 'a3*') { 'A3' } else { 'term' }
    "| $n | $thr | $mx | $ratio | $($x.sec) | $($x.cfg) | $($x.tune_first) | $($x.tune_all) | $($x.tune_nll) | $($x.hash) |" } }
""
"## Hash identity across thread counts (term set)"
$cfgs = $hashes.Keys | % { ($_ -split '\|')[0] } | select -Unique
foreach ($c in $cfgs) { $hs = $hashes.Keys | ? { $_ -like "$c|term*" } | sort | % { "$(($_ -split '\|')[1])=$($hashes[$_])" }; $u = ($hashes.Keys | ? { $_ -like "$c|term*" } | % { $hashes[$_] } | select -Unique).Count
  "- $c : $($hs -join ', ') -> $(if ($u -eq 1) { 'IDENTICAL' } else { 'DIFFERENT (issue)' })" }
""
"## Flips vs bf16 (ref row of the same run), and ref row vs the earlier reference"
foreach ($pair in @(@('a3t8','PS9A3'), @('term8','PS9term8'))) { $f = "$Dir\$($pair[0])-detail.tsv"; if (-not (Test-Path $f)) { continue }
  $d = Det $f; $old = Det "$R\tf\$($pair[1])-detail.tsv"
  $rf = @(Flips $d 'ref' $old 'ref'); "- $($pair[0]) ref vs earlier ref ($($pair[1])): $($rf.Count) flips $(if ($rf) { '; ' + ($rf -join '; ') })"
  foreach ($c in ($d.Values | % cfg | select -Unique | ? { $_ -notin 'base','ref' })) { $fl = @(Flips $d $c $d 'ref')
    "- $($pair[0]) $c vs bf16: $($fl.Count) flips$(if ($fl) { ': ' + ($fl -join '; ') })" } }



