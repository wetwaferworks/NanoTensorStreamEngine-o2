param([int]$Sec=5)
$a=@{}; Get-Process | % { $a[$_.Id]=$_.CPU }
$c=(Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval $Sec -MaxSamples 1).CounterSamples[0].CookedValue
$top=Get-Process | % { $d=$_.CPU - $a[$_.Id]; if($d -gt 0.2){ [pscustomobject]@{N=$_.Name;Id=$_.Id;Cores=[math]::Round($d/$Sec,2);WS=[int]($_.WorkingSet64/1MB)} } } | Sort Cores -desc | Select -First 6
$av=(Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue
$sn=@(Get-Process sn-engine -ErrorAction SilentlyContinue | % { "sn-engine $($_.Id) ws=$([int]($_.WorkingSet64/1MB))MB" }) -join '; '
"QUIET {0:HH:mm:ss} total_cpu={1:N1}% avail_MB={2:N0} top=[{3}] {4}" -f (Get-Date),$c,$av,(($top | % { "$($_.N):$($_.Cores)c" }) -join ', '),$sn
