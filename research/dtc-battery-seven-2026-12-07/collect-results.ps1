# collect-results.ps1 - copies the battery's small text results (results.csv, driver logs, every run's out.txt / non-empty err.txt)
# from the work dir into results-2026-12-07\ in this folder for the local commit. No .bin dumps, no source.
$w = 'D:\scratch\dtc-battery-seven-2026-12-07'; $dst = Join-Path $PSScriptRoot 'results-2026-12-07'
New-Item -ItemType Directory -Force $dst | Out-Null
foreach ($f in 'results.csv', 'battery-log.txt', 'item6-rerun-log.txt') { if (Test-Path "$w\$f") { Copy-Item "$w\$f" $dst -Force } }
Get-ChildItem "$w\runs" -Recurse -Include out.txt, err.txt | Where-Object { $_.Length -gt 0 } | ForEach-Object {
    $rel = $_.FullName.Substring(("$w\runs\").Length); $t = Join-Path "$dst\runs" $rel
    New-Item -ItemType Directory -Force (Split-Path $t) | Out-Null; Copy-Item $_.FullName $t -Force }
$bad = Get-ChildItem $dst -Recurse -File | Select-String -Pattern 'jdwetwork|JDWETW' -List
if ($bad) { "username found in: " + (($bad | ForEach-Object Path) -join ', ') } else { 'no usernames in collected files' }