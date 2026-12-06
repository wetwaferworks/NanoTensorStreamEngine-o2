# chain-c.ps1 - U8 at 1/4 threads, U8 B=64 prefill at 8, disk sequential 4-thread rerun (scratch). Runs after chain-b.
# Usage: chain-c.ps1 [-After <chain-b PID>]. Same 1500 MB free-RAM guard as chain-b.
param([string]$After='')
$W='D:\scratch\ntse-o2-2026-11-27\reports-roadmap-2026-11-30\throughput'; $L="$W\logs\chain-c.log"; $X="$W\u_cpubench.exe"; $O="$W\logs"
(Get-Process -Id $PID).PriorityClass='BelowNormal'
. "$W\guard.ps1"
if($After){ try { Wait-Process -Id ([int]$After) -ErrorAction Stop } catch {} }
$U='D:\scratch\ntse-o2-2026-11-27\build\retention\upacks'; $SN='D:\models\nemotron-3.5-super-vl-nanotensor\nemotron-3.5-super-vl.nq2'
$C=@{1='0';4='0,2,4,6';8='0,1,2,3,4,5,6,7'}
# U8 maps 7.8 GB: require pack size + guard before it starts
function B($tag,$a,$needMB){
  $q = & "$W\quiet.ps1" 3; Add-Content $L $q
  $av = AvailMB; if($av -lt ($needMB + $script:GuardMB)){ Add-Content $L ("[{0:HH:mm:ss}] SKIP {1}: available {2} MB < need {3} + guard {4} MB" -f (Get-Date),$tag,$av,$needMB,$script:GuardMB); return }
  Add-Content $L ("[{0:HH:mm:ss}] RUN {1}: {2}" -f (Get-Date),$tag,($a -join ' '))
  $r = GuardedRun $X $a "$O\$tag.out" "$O\$tag.err" 0 3600
  Get-Content "$O\$tag.out" | % { Add-Content $L "  $_" }
  Add-Content $L ("  wall_s={0} peak_ws_MB={1} min_avail_MB={2} rc={3} aborted={4}" -f $r.wall_s,$r.peak_ws_mb,$r.min_avail_mb,$r.rc,$r.aborted)
}
Add-Content $L ("=== chain-c start {0}" -f (Get-Date))
# disk sequential rerun, offset fixed: 4 GiB region from 24 GiB (file is 35.47 GB, so it ends at 28 GiB, inside the file)
B 'disk-seq-unbuf-t4' @('--mode','disk','--file',$SN,'--off',[string](24GB),'--len',[string](4GB),'--chunk',[string](8MB),'--unbuffered','--cpus',$C[4]) 0
B 'disk-seq-unbuf-t1-b' @('--mode','disk','--file',$SN,'--off',[string](24GB),'--len',[string](4GB),'--chunk',[string](8MB),'--unbuffered','--cpus',$C[1]) 0
$p="$U\nemo9b-u8.nq2"; $need=7500
B 'u8-prefill64-t8' @('--mode','prefill','--B','64','--pack',$p,'--cpus',$C[8],'--reps','2') $need
foreach($t in 4,1){
  $r= if($t -eq 1){'2'}else{'3'}
  B "u8-unpack-t$t" @('--mode','unpack','--pack',$p,'--cpus',$C[$t],'--reps',$r) $need
  B "u8-compute-t$t" @('--mode','compute','--pack',$p,'--cpus',$C[$t],'--reps',$r) $need
  B "u8-gemv-t$t" @('--mode','gemv','--pack',$p,'--cpus',$C[$t],'--reps',$r) $need
  B "u8-prefill16-t$t" @('--mode','prefill','--B','16','--pack',$p,'--cpus',$C[$t],'--reps','2') $need
  if($t -ne 1){ B "u8-prefill64-t$t" @('--mode','prefill','--B','64','--pack',$p,'--cpus',$C[$t],'--reps','2') $need }
}
B 'u8-gemvref-t8' @('--mode','gemvref','--pack',$p,'--cpus',$C[8],'--reps','2') $need
Add-Content $L ("=== chain-c done {0}" -f (Get-Date))
