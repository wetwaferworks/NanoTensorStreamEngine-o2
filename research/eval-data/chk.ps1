# chk.ps1 (scratch, Mr Data): print every finished row and its flips vs the G1 ref row of the same battery.
$E='D:\scratch\ntse-o2-2026-11-27\eval-data\out'; "now $(Get-Date -f T)"
$refs=@{}; foreach($b in 'a3t8','term8'){ $refs[$b]=@{}; if(Test-Path "$E\G1\$b-detail.tsv"){ gc "$E\G1\$b-detail.tsv" | % { $c=$_ -split "`t"; if($c[0] -eq 'ref'){ $refs[$b][$c[1]]=$c } } } }
foreach($t in 'G1','G2','G0'){ if(-not (Test-Path $E\$t)){ continue }; "[$t] $(gc $E\$t\chain.log -Tail 1)"
  Get-ChildItem $E\$t -Filter *.err | % { $n=$_.BaseName; gc $_.FullName | ? { $_ -match ' hash ' } | % { "$t/$n  $($_ -replace '\s+',' ')" } }
  foreach($b in 'a3t8','term8'){ $f="$E\$t\$b-detail.tsv"; if(-not (Test-Path $f)){ continue }; $rf=$refs[$b]
    gc $f | % { $c=$_ -split "`t"; if($c[0] -in 'base','ref'){ return }; $r=$rf[$c[1]]; if($r -and ($r[5] -ne $c[5] -or $r[6] -ne $c[6])){ "  flip $t/$b $($c[0]) $($c[1]) ($($c[2])/$($c[3])) first $($r[5])->$($c[5]) all $($r[6])->$($c[6]) nll $([math]::Round([double]$r[4],3))->$([math]::Round([double]$c[4],3))" } } } }
