# tonight-3-probes.ps1 - the Dec 5 child-pack probes (Seven's PROBES-AND-ANCHOR.md): PCHIE feedcheck on the U6 and U8 packs,
# then Elfie's validate mode (first-token agreement, 5 fixed prompts) at U4, U6 and U8 on the final engine build.
param([string]$Exe = 'D:\scratch\ntse-o2-2026-12-05\build\glimmer-live\nq2_glimmer_live.exe', [string]$Tag = 'final')
. D:\scratch\ntse-o2-2026-12-05\research\speedup-2026-12-06\tonight-common.ps1
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
$o = "$run\probes-$Tag"; New-Item -ItemType Directory -Force $o | Out-Null
$fc = 'D:\scratch\sync-check-2026-12-05\_build\pchie\feedcheck.exe'; $nm = 'D:\models\muse-glimmer-30b-nanotensor'
foreach ($w in 'u6','u8') {
  WaitClear 30; Mark "feedcheck $w"
  & $fc "$nm\glimmer30b-$w.nq2" "$nm\glimmer30b-$w.nq2manifest" *> "$o\feedcheck-$w.txt"; Unmark
  "feedcheck $w : " + ((Get-Content "$o\feedcheck-$w.txt") -join ' | ') | Add-Content "$o\summary.txt"
}
$ck = @('--ckpt','D:\models\muse-glimmer-30b-bf16\original','--threads','8')
$packs = @('--pack4',"$nm\glimmer30b-u4.nq2",'--pack6',"$nm\glimmer30b-u6.nq2",'--pack8',"$nm\glimmer30b-u8.nq2")
function Val([string]$name, [string[]]$flags, [string[]]$tail) {
  WaitClear 30; Mark "validate $name"; $t = Get-Date
  $p = Start-Process -FilePath $Exe -ArgumentList ($ck + $flags + $tail) -NoNewWindow -PassThru -RedirectStandardOutput "$o\$name.txt" -RedirectStandardError "$o\$name.err"; $null = $p.Handle
  try { $p.PriorityClass = 'BelowNormal' } catch {}
  if (-not $p.WaitForExit(3600000)) { Stop-Process -Id $p.Id -Force; "$name stopped after 60 min" | Add-Content "$o\summary.txt" }
  Unmark
  $txt = Get-Content "$o\$name.txt" -ea 0
  "$name exit $($p.ExitCode) $([int]((Get-Date)-$t).TotalSeconds) s : " + (($txt | Select-String 'first-token agreement|mean|gpu-stream|dtc' | % Line) -join ' | ') | Add-Content "$o\summary.txt"
}
Val 'dump-ref' @() @('--dump-ref',"$o\ref.bin",'validate')
Val 'validate-nodtc' @('--no-dtc','--ref',"$o\ref.bin") (@('validate') + $packs)
Val 'validate-dtc' @('--dtc','--ref',"$o\ref.bin") (@('validate') + $packs)
Val 'validate-cuda-dtc' @('--dtc','--ref',"$o\ref.bin",'--gpu-stream','--gpu-stream-backend','cuda') (@('validate') + $packs)
"probes done $(Get-Date)" | Add-Content "$o\summary.txt"