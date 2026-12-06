# chain-b.ps1 - SuperNemo CPU lane, Round-7 prompt, SN_PROF=1 (scratch). Launch manually only after Chief is done.
# Expert RAM cache 1536 MB (not the 4096 default): Chief measured 4096/3072/2048 drop Available below 1.5 GB within ~40 s here; 1536 kept min 1.8 GB.
# Guard: a job starts only with >= 1500 MB available; it is killed (own process only) if available drops below 1500 MB.
$W='D:\scratch\ntse-o2-2026-11-27\reports-roadmap-2026-11-30\throughput'; $L="$W\logs\chain-b.log"; $O="$W\logs"
(Get-Process -Id $PID).PriorityClass='BelowNormal'
. "$W\guard.ps1"
$R='D:\scratch\ntse-o2-2026-11-27'; $P='D:\models\nemotron-3.5-super-vl-nanotensor\nemotron-3.5-super-vl'; $CK='D:\models\nemotron-3.5-super-vl-120b-a12b-bf16\original'
$EXE="$R\supernemo\sn-engine.exe"
function Run($name,$t,$aff,$extra,$maxnew){
  $q = & "$W\quiet.ps1" 3; Add-Content $L $q
  $av = AvailMB; if($av -lt $script:GuardMB){ Add-Content $L ("[{0:HH:mm:ss}] SKIP {1}: available {2} MB < {3} MB" -f (Get-Date),$name,$av,$script:GuardMB); return }
  $env:SN_PROF='1'
  $a=@('--pack',$P,'--shapes',"$P.shapes.tsv",'--config',"$CK\config.json",'--tokenizer',"$CK\tokenizer.json",'--max-new',"$maxnew",'--threads',"$t",'--below-normal','--cache-mb','1536') + ($extra -split ' ' | ? {$_}) + @('--ask','"List the eight planets of the solar system in order from the Sun, separated by commas."')
  $r = GuardedRun $EXE $a "$O\$name.out" "$O\$name.err" $aff 1800
  Remove-Item env:SN_PROF
  Add-Content $L ("[{0:HH:mm:ss}] RUN {1} threads={2} affinity=0x{3:X} extra=[{4}] max_new={5} wall_s={6} peak_ws_MB={7} min_avail_MB={8} proc_read_bytes={9} read_ops={10} rc={11} aborted={12}" -f (Get-Date),$name,$t,$aff,$extra,$maxnew,$r.wall_s,$r.peak_ws_mb,$r.min_avail_mb,$r.read_bytes,$r.read_ops,$r.rc,$r.aborted)
  Get-Content "$O\$name.out" | ? { $_ -match '^(READY|STATS|SPEC|CACHE|MEM|ERROR)' } | % { Add-Content $L "  $_" }
  Get-Content "$O\$name.err" | ? { $_ -match '^PROF (decode|prefill)|^PROF route all|^PROF spec by|failed|error' } | % { Add-Content $L "  $_" }
  Add-Content $L ("  reply: " + ((Get-Content "$O\$name.out" | ? { $_ -match '^(TOK|THINK) ' } | % { $_.Substring(4) }) -join ''))
  $toks=(Get-Content "$O\$name.out" | ? { $_ -match '^TOK ' }) -join "`n"; $sha=[BitConverter]::ToString((New-Object Security.Cryptography.SHA256Managed).ComputeHash([Text.Encoding]::UTF8.GetBytes($toks))).Replace('-','').Substring(0,16).ToLower()
  Add-Content $L "  token_stream_sha256_16=$sha"
}
Add-Content $L ("=== chain-b start {0}" -f (Get-Date))
Run 'sn-cpu-t8' 8 0xFF '' 32
Run 'sn-cpu-t4' 4 0x55 '' 32
Run 'sn-cpu-t8-nospec' 8 0xFF '--no-spec' 32
Run 'sn-cpu-t8-b' 8 0xFF '' 32
Run 'sn-cpu-t1' 1 0x1 '' 32
Add-Content $L ("=== chain-b done {0}" -f (Get-Date))
