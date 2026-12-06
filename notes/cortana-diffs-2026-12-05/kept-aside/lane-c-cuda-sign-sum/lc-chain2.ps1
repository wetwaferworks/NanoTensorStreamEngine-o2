# lc-chain.ps1 - Lane C engine speed pass: sign-sum U8 lane vs the current U8 kernel, same build (ln_spec3.exe), same session.
Set-Location D:\scratch\ntse-o2-2026-11-27\build\retention\proto\lnu
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
# replanned 9:53 AM: sign-sum B>1 passes take 4.6-13.5 s, so its plain and spec runs use max_new 32 with a matched default-lane run
$runs = @(@('base','lc-base-a',0,1,0,128), @('base','lc-base-b',1,2,1,128), @('sgn','lc-sgn-c',0,1,1,32), @('base','lc-base-c',0,1,1,32), @('sgn','lc-sgn-d',1,2,1,32), @('base','lc-base-d',1,2,1,32))
foreach ($r in $runs) {
  $lane,$tag,$ad,$mn,$skip,$mx = $r
  "ln_spec3 $tag $(Get-Date -f s)" | Set-Content ..\..\GPU-BUSY
  $env:NEMO_GPU_UBITS = '8'; $env:NEMO_GPU_HEAD = 'int8'; $env:NEMO_GPU_PREFILL_CHUNK = '64'
  $env:NEMO_GPU_UPACK = 'D:\scratch\ntse-o2-2026-11-27\build\retention\upacks\nemo9b-u8.nq2'
  $env:SPEC_ADAPT = "$ad"; $env:SPEC_MINNG = "$mn"
  if ($lane -eq 'sgn') { $env:NEMO_GPU_U_LANE = 'sgn' } else { Remove-Item Env:NEMO_GPU_U_LANE -ErrorAction SilentlyContinue }
  "start $tag lane=$lane adapt=$ad minng=$mn skipA=$skip max_new=$mx $(Get-Date -f s)" | Add-Content lc-chain.log
  $p = Start-Process .\ln_spec3.exe -ArgumentList "D:\models\nemotron-nano-9b-v2\original D:\models\nemotron-nano-9b-v2\original\tokenizer.json conv1.txt res-$tag.txt $mx 7 $skip" -NoNewWindow -PassThru -RedirectStandardOutput "out-$tag.txt" -RedirectStandardError "err-$tag.txt"
  $p.PriorityClass = 'BelowNormal'; $p.WaitForExit()
  "end $tag rc=$($p.ExitCode) $(Get-Date -f s)" | Add-Content lc-chain.log
}
Remove-Item ..\..\GPU-BUSY -ErrorAction SilentlyContinue
"chain done $(Get-Date -f s)" | Add-Content lc-chain.log

