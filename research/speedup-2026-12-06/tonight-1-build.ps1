# tonight-1-build.ps1 - build the engine and the tests (BelowNormal), then the table-free CPU proofs.
. D:\scratch\ntse-o2-2026-12-05\research\speedup-2026-12-06\tonight-common.ps1
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
WaitClear 30
$log = "$run\stage1.txt"; "stage 1 start $(Get-Date)" | Set-Content $log
& "$root\research\speedup-2026-12-06\build-live.ps1" *>> $log
Set-Location "$root\main\tools"
& gcc -O3 -march=native -std=gnu11 -I . -I plusone -o "$bld\test_u8_dtc_fast.exe" test_u8_dtc.c -lm -lpthread *>> $log; "test_u8_dtc_fast build exit $LASTEXITCODE" | Add-Content $log
& gcc -O3 -march=native -std=gnu11 -ffp-contract=off -I . -I plusone -o "$bld\test_u8_dtc.exe" test_u8_dtc.c -lm -lpthread *>> $log; "test_u8_dtc (contract off) build exit $LASTEXITCODE" | Add-Content $log
Set-Location "$root\main\accel"
& gcc -O3 -march=native -ffp-contract=off -std=gnu11 -I ..\tools -I src -o "$bld\test_glimmer_resident.exe" tests\test_glimmer_resident.c src\glimmer_resident.c -lm *>> $log; "test_glimmer_resident build exit $LASTEXITCODE" | Add-Content $log
foreach ($t in 'test_u8_dtc_fast','test_u8_dtc') {
  "== $t --fuzz 300" | Add-Content $log; & "$bld\$t.exe" --fuzz 300 *>> $log
  "== $t --synthetic" | Add-Content $log; & "$bld\$t.exe" --synthetic *>> $log
  "== $t --pack (24 tensors)" | Add-Content $log; & "$bld\$t.exe" --pack C:\models-fast\glimmer30b-u8.nq2 --max-tensors 24 *>> "$run\gate-$t-pack.txt"; Get-Content "$run\gate-$t-pack.txt" -Tail 2 | Add-Content $log
}
"stage 1 end $(Get-Date)" | Add-Content $log