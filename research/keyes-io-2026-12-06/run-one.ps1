# run-one.ps1 NAME "extra args" : one engine run of Keyes's measurement copy, G01 prompt ids, 8 threads.
# BelowNormal, affinity 0xFF (P-core logical processors 0-7; Mr Data's runs hold 0xF00), RAM floor watchdog,
# game check, GPU-BUSY marker of its own (waits up to 20 min for anyone else's, then skips).
param([string]$Name, [string]$Extra = '', [string]$Exe = 'D:\scratch\keyes-residency-2026-12-06\nq2_glimmer_keyes.exe', [string]$Ids = '')
$K = 'D:\scratch\keyes-residency-2026-12-06'; $d = "$K\runs\$Name"; New-Item -ItemType Directory -Force $d | Out-Null
if (-not $Ids) { $Ids = '200000,200022,15651,200023,4662,583,262,3437,24,24649,39770,9686,26,37081,310,1085,4243,17705,26,200008,200022,1556,200023,51,157074,24,103973,26,2403,583,650,6961,43,200008,200022,140680,328,76976,200023' }
$mine = 'D:\scratch\GPU-BUSY-keyes-residency.txt'
$t0 = Get-Date
while ($true) {
  $other = @(Get-ChildItem D:\scratch\GPU-BUSY* -ErrorAction SilentlyContinue | Where-Object { $_.FullName -ne $mine })
  $eng = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^nq2_glimmer_live' })
  if (-not $other.Count -and -not $eng.Count) { break }
  if (((Get-Date) - $t0).TotalMinutes -gt 20) { "$Name SKIPPED: busy 20 min ($(($other | % Name) -join ',') $(($eng | % Id) -join ','))"; exit 3 }
  Start-Sleep 15
}
if (@(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(Minecraft.*|javaw)$' }).Count) { "$Name SKIPPED: game running"; exit 4 }
Set-Content $mine "Keyes residency/I-O run $Name started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ET; engine copy in $K; deleted when done"
$a = "--ckpt D:\models\muse-glimmer-30b-bf16\original --pack C:\models-fast\glimmer30b-u8.nq2 --threads 8 --no-spec --gen 16 --dump-logits $d\prefill.bin --dump-steps $d\steps.bin $Extra runids $Ids"
$ts = Get-Date
$p = Start-Process -FilePath $Exe -ArgumentList $a -NoNewWindow -PassThru -RedirectStandardOutput "$d\out.txt" -RedirectStandardError "$d\err.txt"
try { $p.PriorityClass = 'BelowNormal'; $p.ProcessorAffinity = [IntPtr]0xFF } catch {}
$status = 'ok'
while (-not $p.HasExited) {
  Start-Sleep 3
  $av = [int](Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue
  if ($av -lt 1536) { $status = "ABORTED_RAM $av"; Stop-Process -Id $p.Id -Force; break }
  if (@(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(Minecraft.*|javaw)$' }).Count) { $status = 'ABORTED_GAME'; Stop-Process -Id $p.Id -Force; break }
}
$p.WaitForExit(); $secs = [math]::Round(((Get-Date) - $ts).TotalSeconds, 1)
Remove-Item $mine -ErrorAction SilentlyContinue
$ph = if (Test-Path "$d\prefill.bin") { (Get-FileHash "$d\prefill.bin" -Algorithm SHA256).Hash.Substring(0,16) } else { '-' }
$sh = if (Test-Path "$d\steps.bin") { (Get-FileHash "$d\steps.bin" -Algorithm SHA256).Hash.Substring(0,16) } else { '-' }
$co = (@(Get-CimInstance Win32_Process -Filter "Name like 'pchie%' or Name like 'nq2%'" | ? { $_.Name -notmatch 'keyes' } | % { "$($_.Name)/$($_.ProcessId)" }) -join ' ')
$line = "{0} {1} status={2} exit={3} wall={4}s prefill={5} steps={6} args=[{7}] alongside=[{8}]" -f (Get-Date -Format 'HH:mm:ss'), $Name, $status, $p.ExitCode, $secs, $ph, $sh, $Extra, $co
Add-Content "$K\runs\summary.txt" $line
$line
Get-Content "$d\out.txt" | Select-String -Pattern 'gpu:|ram tier|mirror|prefill:|decode:|io-prof|generated' | % { $_.Line }
Get-Content "$d\err.txt" -ErrorAction SilentlyContinue | Select -First 5