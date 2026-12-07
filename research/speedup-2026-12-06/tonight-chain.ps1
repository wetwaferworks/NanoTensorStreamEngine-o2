. D:\scratch\ntse-o2-2026-12-05\research\speedup-2026-12-06\tonight-common.ps1
"chain waiting $(Get-Date)" | Add-Content "$run\chain.txt"
WaitClear 120
"stage1 start $(Get-Date)" | Add-Content "$run\chain.txt"
& "$root\research\speedup-2026-12-06\tonight-1-build.ps1"
"stage1 end $(Get-Date)" | Add-Content "$run\chain.txt"
& "$root\research\speedup-2026-12-06\tonight-2-matrix.ps1"
"stage2 end $(Get-Date)" | Add-Content "$run\chain.txt"