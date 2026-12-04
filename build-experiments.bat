@echo off
rem NanoQuantTwo experimental tools, Windows with MinGW gcc.
rem Run from the repo root. Statically linked. The inference
rem engines (nq2-infer-lab, nq2-infer-triforce) need a
rem POSIX-thread MinGW (winpthreads); the probes build with
rem either thread model. build.bat builds the six production
rem tools; build-all.bat builds everything in one go.
setlocal
set CFLAGS=-O2 -std=c99 -Wall -Wextra -static -D_FILE_OFFSET_BITS=64
gcc %CFLAGS% -o nq2-tensorstat.exe main\tools\nq2-tensorstat.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -pthread -o nq2-streamtest.exe main\tools\nq2-streamtest.c -lm
if %errorlevel% neq 0 goto fail
gcc -O3 -march=native -std=c99 -Wall -Wextra -static -D_FILE_OFFSET_BITS=64 -o nq2-rsqrtbench.exe main\tools\nq2-rsqrtbench.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -o nq2-hadamard.exe main\tools\nq2-hadamard.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -o nq2-pq.exe main\tools\nq2-pq.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -o nq2-additive.exe main\tools\nq2-additive.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -o nq2-framed.exe main\tools\nq2-framed.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -o nq2-fused.exe main\tools\nq2-fused.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -o nq2-entries.exe main\tools\nq2-entries.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -o nq2-correct.exe main\tools\nq2-correct.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -o nq2-rpq.exe main\tools\nq2-rpq.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -o nq2-logitcmp.exe main\tools\nq2-logitcmp.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -pthread -o nq2-infer-lab.exe main\tools\nq2-infer-lab.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -pthread -o nq2-infer-triforce.exe main\tools\nq2-infer-triforce.c -lm
if %errorlevel% neq 0 goto fail
gcc %CFLAGS% -pthread -o nq2-infer-triforce-dbg.exe main\tools\nq2-infer-triforce-dbg.c -lm
if %errorlevel% neq 0 goto fail
echo built the fifteen experimental tools (see research/EXPERIMENTS-2026-11-24.md and research/PIPELINE-2026-11-24.md)
exit /b 0
:fail
echo build failed: is MinGW gcc on your PATH? (the engines need a POSIX-thread MinGW)
exit /b %errorlevel%
