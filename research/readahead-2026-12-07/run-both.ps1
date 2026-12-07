$d = "D:\scratch\ntse-o2-2026-12-05\research\readahead-2026-12-07"
& "$d\run-ra-gpu.ps1" -Deadline (Get-Date).AddMinutes(8).ToString('yyyy-MM-dd HH:mm:ss')
& "$d\run-engine-gpu.ps1"
"both done $(Get-Date -Format 'HH:mm:ss') ET" | Add-Content "$d\run-status.txt"
