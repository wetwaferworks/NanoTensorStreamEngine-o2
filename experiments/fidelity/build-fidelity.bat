@echo off
rem Fidelity lab build (Windows, MinGW gcc with POSIX threads). Run from
rem the repository root. Outputs go to build\fidelity, which git ignores.
rem The lab tools build with AVX2/FMA codegen for speed; results do not
rem depend on the thread count. nq2-infer-lab-std.exe is the patched lab
rem engine built with the repository's standard experimental flags, for
rem checking the pinned anchors.
setlocal
if not exist build\fidelity mkdir build\fidelity
set FAST=-O3 -std=c99 -Wall -Wextra -static -mavx2 -mfma -ffp-contract=fast -pthread -D_FILE_OFFSET_BITS=64
set STD=-O2 -std=c99 -Wall -Wextra -static -pthread -D_FILE_OFFSET_BITS=64
gcc %FAST% -o build\fidelity\fid-quant.exe experiments\fidelity\fid-quant.c -lm
if errorlevel 1 goto fail
gcc %FAST% -o build\fidelity\fid-sigma.exe experiments\fidelity\fid-sigma.c -lm
if errorlevel 1 goto fail
gcc %FAST% -o build\fidelity\fid-distill.exe experiments\fidelity\fid-distill.c -lm
if errorlevel 1 goto fail
gcc %FAST% -o build\fidelity\fid-hess.exe experiments\fidelity\fid-hess.c -lm
if errorlevel 1 goto fail
gcc -O2 -std=c99 -Wall -Wextra -static -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -o build\fidelity\fid-tok.exe experiments\fidelity\fid-tok.c main\littlenemo\src\tokenizer.c main\littlenemo\src\json.c
if errorlevel 1 goto fail
gcc %FAST% -o build\fidelity\nq2-infer-lab-fid.exe main\tools\nq2-infer-lab.c -lm
if errorlevel 1 goto fail
gcc %STD% -o build\fidelity\nq2-infer-lab-std.exe main\tools\nq2-infer-lab.c -lm
if errorlevel 1 goto fail
echo built the fidelity lab tools into build\fidelity
exit /b 0
:fail
echo fidelity build failed
exit /b 1
