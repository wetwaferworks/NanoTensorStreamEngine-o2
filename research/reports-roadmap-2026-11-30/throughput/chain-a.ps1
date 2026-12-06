$W='D:\scratch\ntse-o2-2026-11-27\reports-roadmap-2026-11-30\throughput'; $L="$W\logs\chain-a.log"; $X="$W\u_cpubench.exe"
(Get-Process -Id $PID).PriorityClass='BelowNormal'
$U='D:\scratch\ntse-o2-2026-11-27\build\retention\upacks'; $SN='D:\models\nemotron-3.5-super-vl-nanotensor\nemotron-3.5-super-vl.nq2'
$C=@{1='0';4='0,2,4,6';8='0,1,2,3,4,5,6,7'}
function Q { $q = & "$W\quiet.ps1" 3; Add-Content $L $q }
function B($tag,$a){ Q; Add-Content $L ("[{0:HH:mm:ss}] RUN {1}: {2}" -f (Get-Date),$tag,($a -join ' ')); $sw=[Diagnostics.Stopwatch]::StartNew(); $o = & $X @a 2>&1; $o | % { Add-Content $L "  $_" }; Add-Content $L ("  wall_s={0:N1}" -f $sw.Elapsed.TotalSeconds) }
Add-Content $L ("=== chain-a start {0}" -f (Get-Date))
foreach($t in 1,4,8){ B "membw-t$t" @('--mode','membw','--cpus',$C[$t],'--mb','2048','--reps','5') }
# disk: unbuffered = device rate, nothing flushed (cold-equivalent); 4 GiB sequential region, 2 GiB random 2 MiB reads
foreach($t in 1,4){ B "disk-seq-unbuf-t$t" @('--mode','disk','--file',$SN,'--off',[string](20GB + $t*5GB),'--len',[string](4GB),'--chunk',[string](8MB),'--unbuffered','--cpus',$C[$t]) }
foreach($t in 1,4,8){ B "disk-rand2M-unbuf-t$t" @('--mode','disk','--file',$SN,'--off','0','--len',[string](34GB),'--chunk',[string](2MB),'--unbuffered','--random','--cpus',$C[$t]) }
foreach($w in 4,6,8){
  $p="$U\nemo9b-u$w.nq2"
  B "u$w-resident-t1" @('--mode','resident','--pack',$p,'--cpus','0')
  foreach($t in 8,4,1){
    $r= if($t -eq 1){'2'}else{'3'}
    B "u$w-unpack-t$t" @('--mode','unpack','--pack',$p,'--cpus',$C[$t],'--reps',$r)
    B "u$w-compute-t$t" @('--mode','compute','--pack',$p,'--cpus',$C[$t],'--reps',$r)
    B "u$w-gemv-t$t" @('--mode','gemv','--pack',$p,'--cpus',$C[$t],'--reps',$r)
    B "u$w-prefill16-t$t" @('--mode','prefill','--B','16','--pack',$p,'--cpus',$C[$t],'--reps','2')
    if($t -ne 1){ B "u$w-prefill64-t$t" @('--mode','prefill','--B','64','--pack',$p,'--cpus',$C[$t],'--reps','2') }
  }
  B "u$w-gemvref-t8" @('--mode','gemvref','--pack',$p,'--cpus',$C[8],'--reps','2')
}
Add-Content $L ("=== chain-a done {0}" -f (Get-Date))
