. D:\scratch\ntse-o2-2026-12-05\research\speedup-2026-12-06\tonight-common.ps1
"chain2 waiting $(Get-Date)" | Add-Content "$run\chain.txt"
WaitClear 60
"chain2 build start $(Get-Date)" | Add-Content "$run\chain.txt"
& "$root\research\speedup-2026-12-06\build-live.ps1" *> "$run\build-final.txt"
"build exit $LASTEXITCODE $(Get-Date)" | Add-Content "$run\chain.txt"
& "$root\research\speedup-2026-12-06\tonight-3-probes.ps1"
"probes end $(Get-Date)" | Add-Content "$run\chain.txt"
