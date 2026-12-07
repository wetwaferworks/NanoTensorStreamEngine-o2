@echo off
rem NanoQuatTwo build, Windows with MinGW gcc. Run from the repo root.
rem Builds everything: all 24 tools in main\tools\, the tool tests
rem test-handshake and test-merge-refine, and the Little Nemo engine
rem with its test suites (main\littlenemo\bin\), and the plus-one pack tools
rem with their test (build\plusone\), and the live Glimmer engine (build\glimmer-live\), statically linked so no
rem MinGW runtime DLLs are needed.
rem Note: the threaded tools (nq2-infer, nq2-infer-lab,
rem nq2-infer-triforce, nq2-infer-triforce-dbg, nq2-streamtest) need
rem a POSIX-thread MinGW (winpthreads); the rest build with either
rem thread model. Little Nemo uses native Win32 threads and builds
rem with any MinGW.
setlocal
cd /d "%~dp0"
set FLAGS=-O2 -std=c99 -ffp-contract=off -Wall -Wextra -static -D_FILE_OFFSET_BITS=64
for %%T in (quantize run audit frameprobe errprobe tensorstat entries hadamard pq additive framed fused correct rpq dc dc-adv logitcmp merge-refine) do (
    gcc %FLAGS% -o nq2-%%T.exe main\tools\nq2-%%T.c -lm
    if errorlevel 1 (echo build failed: nq2-%%T - is MinGW gcc on your PATH? & exit /b 1)
)
rem rsqrtbench is a benchmark: its AVX2/AVX-512 sections are
rem guarded by __AVX2__/__AVX512F__ and silently vanish without
rem the flags (Archie P2-3). Build it like build-experiments.bat.
gcc %FLAGS% -O3 -march=native -o nq2-rsqrtbench.exe main\tools\nq2-rsqrtbench.c -lm
if errorlevel 1 (echo build failed: nq2-rsqrtbench & exit /b 1)
for %%T in (infer infer-lab infer-triforce infer-triforce-dbg streamtest) do (
    gcc %FLAGS% -pthread -o nq2-%%T.exe main\tools\nq2-%%T.c -lm
    if errorlevel 1 (echo build failed: nq2-%%T - the threaded tools need a POSIX-thread MinGW & exit /b 1)
)
rem tool tests: the zero-mutex handshake pool, and merge-refine's
rem no-overwrite publish (run test-merge-refine.exe from the repo root)
gcc %FLAGS% -pthread -I tools -o test-handshake.exe main\tools\test-handshake.c
if errorlevel 1 (echo build failed: test-handshake & exit /b 1)
gcc %FLAGS% -o test-merge-refine.exe main\tools\test-merge-refine.c
if errorlevel 1 (echo build failed: test-merge-refine & exit /b 1)
cd main\littlenemo
call build.bat
if errorlevel 1 (echo build failed: main\littlenemo & exit /b 1)
cd ..\..
rem the plus-one pack tools and their test (build\plusone\)
call main\tools\plusone\build-plusone.bat
if errorlevel 1 (echo build failed: plus-one tools & exit /b 1)
rem the live Glimmer engine Tensor Pets and Bolt PCHIE drive (build\glimmer-live\)
powershell -NoProfile -ExecutionPolicy Bypass -File main\tools\build-glimmer-live.ps1
if errorlevel 1 (echo build failed: nq2_glimmer_live & exit /b 1)
echo built all 24 nq2 tools, test-handshake, test-merge-refine, Little Nemo (main\littlenemo\bin\), the plus-one tools (build\plusone\) and the live Glimmer engine (build\glimmer-live\)
