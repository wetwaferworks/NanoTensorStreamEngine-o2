# common.ps1 - shared helpers for tonight's runs (Dec 7, 2026). Dot-source it.
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$root = 'D:\scratch\ntse-o2-2026-12-05'; $bld = "$root\build\glimmer-live"; $run = "$root\research\speedup-2026-12-06\runs-2026-12-07"
New-Item -ItemType Directory -Force $run | Out-Null
$ids = '200000,200022,15651,200023,4662,583,262,3437,24,24649,39770,9686,26,37081,310,1085,4243,17705,26,200008,200022,1556,200023,51,157074,24,103973,26,2403,583,650,6961,43,200008,200022,140680,328,76976,200023'
$pk = @('--ckpt','D:\models\muse-glimmer-30b-bf16\original','--pack','C:\models-fast\glimmer30b-u8.nq2')
$mir = @('--mirror','D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u8.nq2')
function Busy {   # Data, Keyes or Seven timing: their processes or GPU-BUSY markers (mine excluded)
  $p = Get-CimInstance Win32_Process | ? { $_.Name -match 'nq2|pchie|ssd_sustain' -and $_.ExecutablePath -notlike "$root*" }
  $m = Get-ChildItem D:\scratch -Filter 'GPU-BUSY*' -ea 0 | ? { $_.Name -ne 'GPU-BUSY-cortana.txt' }
  [bool]($p -or $m)
}
function WaitClear([int]$quietSec = 60) { $q = 0; while ($q -lt $quietSec) { if (Busy) { $q = 0 } else { $q += 10 }; Start-Sleep 10 } }
function Mark($t) { "cortana: $t, started $(Get-Date)" | Set-Content D:\scratch\GPU-BUSY-cortana.txt }
function Unmark { Remove-Item D:\scratch\GPU-BUSY-cortana.txt -ea 0 }
function RunEngine([string]$name, [string]$outdir, [string[]]$flags, [string]$exe = "$bld\nq2_glimmer_live.exe", [int]$timeoutSec = 900) {
  New-Item -ItemType Directory -Force $outdir | Out-Null
  WaitClear 30; Mark "$name"
  $a = $pk + $mir + $flags + @('--dump-logits',"$outdir\$name.prefill.bin",'--dump-steps',"$outdir\$name.steps.bin",'runids',$ids)
  $t = Get-Date
  $p = Start-Process -FilePath $exe -ArgumentList $a -NoNewWindow -PassThru -RedirectStandardOutput "$outdir\$name.txt" -RedirectStandardError "$outdir\$name.err"; $null = $p.Handle
  try { $p.PriorityClass = 'BelowNormal' } catch {}
  if (-not $p.WaitForExit($timeoutSec * 1000)) { Stop-Process -Id $p.Id -Force; "$name stopped after $timeoutSec s" | Add-Content "$outdir\summary.txt" }
  Unmark
  $w = [int]((Get-Date) - $t).TotalSeconds
  $pre = (Get-FileHash "$outdir\$name.prefill.bin" -Algorithm SHA256 -ea 0).Hash; $stp = (Get-FileHash "$outdir\$name.steps.bin" -Algorithm SHA256 -ea 0).Hash
  $txt = Get-Content "$outdir\$name.txt" -Raw -ea 0
  $pf = if ($txt -match 'prefill: ([\d.]+) s') { $Matches[1] } else { '?' }
  $dc = if ($txt -match 'decode: ([\d.]+) s for (\d+) tokens \(([\d.]+) s per token\)') { "$($Matches[1]) s / $($Matches[2]) tok = $($Matches[3]) s per token" } else { '?' }
  $ids2 = if ($txt -match 'generated ids: ([\d ]+)') { $Matches[1].Trim() } else { '?' }
  "$name exit $($p.ExitCode) wall $w s | prefill $pf s | decode $dc | prefill hash $($pre.Substring(0,16)) steps hash $($stp.Substring(0,16)) | ids $ids2" | Add-Content "$outdir\summary.txt"
}