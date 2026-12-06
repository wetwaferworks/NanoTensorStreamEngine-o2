# lc-chain4.ps1 (11:13 AM): the dtc_usgn repeat run for cross-run hash stability, then lc-sgn-d2 = lc-sgn-d at prefill chunk 8.
# lc-sgn-d failed its verify passes at chunk 1, which the engine clamps to 0 and so has no batched pass buffers. Verify passes take up to 8 tokens.
Set-Location D:\scratch\ntse-o2-2026-11-27\build\retention\proto\lnu
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
"dtc_usgn repeat $(Get-Date -f s)" | Set-Content ..\..\GPU-BUSY
"start dtc_usgn repeat $(Get-Date -f s)" | Add-Content lc-chain.log
$p = Start-Process .\dtc_usgn.exe -ArgumentList '--pack D:\scratch\ntse-o2-2026-11-27\build\retention\upacks\nemo9b-u8.nq2' -NoNewWindow -PassThru -RedirectStandardOutput ..\..\plusone\lc-u8-all-r2.txt -RedirectStandardError ..\..\plusone\lc-u8-all-r2.err
$p.PriorityClass = 'BelowNormal'; $p.WaitForExit()
"end dtc_usgn repeat $(Get-Date -f s)" | Add-Content lc-chain.log
"ln_spec3 lc-sgn-d2 $(Get-Date -f s)" | Set-Content ..\..\GPU-BUSY
$env:NEMO_GPU_UBITS = '8'; $env:NEMO_GPU_HEAD = 'int8'; $env:NEMO_GPU_PREFILL_CHUNK = '8'
$env:NEMO_GPU_UPACK = 'D:\scratch\ntse-o2-2026-11-27\build\retention\upacks\nemo9b-u8.nq2'
$env:SPEC_ADAPT = '1'; $env:SPEC_MINNG = '2'; $env:NEMO_GPU_U_LANE = 'sgn'
"start lc-sgn-d2 lane=sgn adapt=1 minng=2 skipA=1 max_new=32 chunk=8 $(Get-Date -f s)" | Add-Content lc-chain.log
$p = Start-Process .\ln_spec3.exe -ArgumentList "D:\models\nemotron-nano-9b-v2\original D:\models\nemotron-nano-9b-v2\original\tokenizer.json conv1.txt res-lc-sgn-d2.txt 32 7 1" -NoNewWindow -PassThru -RedirectStandardOutput "out-lc-sgn-d2.txt" -RedirectStandardError "err-lc-sgn-d2.txt"
$p.PriorityClass = 'BelowNormal'; $p.WaitForExit()
"end lc-sgn-d2 $(Get-Date -f s)" | Add-Content lc-chain.log
Remove-Item ..\..\GPU-BUSY -ErrorAction SilentlyContinue
"chain4 done $(Get-Date -f s)" | Add-Content lc-chain.log
