# Core and guard suites (Makefile CORE_TESTS) for the PCHIE weekly copy, Windows ucrt64 gcc, CUDA=0.
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
$root = 'D:\scratch\pchie-2026-12-06'; Set-Location $root
$out = 'D:\scratch\research-magnitude-2026-12-06\core-tests'; New-Item -ItemType Directory -Force "$out\obj" | Out-Null
$flags = @('-std=c11','-Wall','-Wextra','-Werror','-O2','-ffp-contract=off','-fno-fast-math','-fno-builtin','-mfpmath=sse','-msse2','-Wno-unknown-pragmas','-Iinclude','-Isrc/ternary','-D__USE_MINGW_ANSI_STDIO=1')
$dirs = 'src','src/ternary','src/runtime','src/ternary_core','src/core','src/harness','src/research','src/rl','src/auth','src/anchor','src/neml','src/maze','src/trace','src/vision'
$src = foreach ($d in $dirs) { Get-ChildItem "$d/*.c" -ErrorAction SilentlyContinue | % { "$d/" + $_.Name } }
$objs = @()
foreach ($f in $src) { $o = "$out\obj\" + ($f -replace '[/\\]','_') + '.o'; $objs += $o; & gcc @flags -c $f -o $o 2>> "$out\build.txt"; if ($LASTEXITCODE) { "compile failed: $f" } }
Remove-Item "$out\libpchie.a" -ErrorAction SilentlyContinue; & ar rcs "$out\libpchie.a" @objs
$core = 'test_ternary test_ternary_research test_det_math test_kernels test_crypto_util test_ratchet_chain test_hash_chain test_threadpool test_cuda_limits test_search_rules test_strict_standin_gate test_pch_gate test_join_order test_htn_domain test_htn_planner test_rl_flags test_minijson_limits test_spine test_harness_eval test_research test_trace_grader test_stageb_door test_rl_contract test_rl_run_compare test_neml test_visnav_pure test_rl_l1l2 test_interleave_vision test_metacognate test_interleave_text test_pillars test_nq2_stream test_feed_pack test_state_table test_u8_seat_guard' -split ' '
$pass = 0; $fail = @()
foreach ($t in $core) {
  & gcc @flags "tests/$t.c" tests/test_util.c "$out\libpchie.a" -static -lm -lpthread -lshell32 -lbcrypt -o "$out\$t.exe" 2>> "$out\build.txt"
  if ($LASTEXITCODE) { $fail += "$t (build)"; continue }
  $p = Start-Process "$out\$t.exe" -NoNewWindow -PassThru -RedirectStandardOutput "$out\$t.log" -RedirectStandardError "$out\$t.err"; $null = $p.Handle
  if (-not $p.WaitForExit(600000)) { $p.Kill(); $fail += "$t (timeout)"; continue }
  if ($p.ExitCode -eq 0) { $pass++ } else { $fail += "$t (exit $($p.ExitCode))" }
}
"core suites: $pass passed of $($core.Count)"; if ($fail) { "failed: " + ($fail -join ', ') }

