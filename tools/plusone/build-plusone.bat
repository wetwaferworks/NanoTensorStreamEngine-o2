@echo off
rem Build the plus-one pack tools (pure C, MinGW gcc). Run from any folder; the root build.bat calls it.
rem Output goes to build\plusone\ (ignored by git).
rem
rem Always built: nq2_plusone, pk_dtc, pk_check, pk_mk, pk_diag and the test pk_test.
rem
rem Optional: the U-series pack header u_pack.h is not in this repository yet. Give the folder that holds it
rem as the first argument, or set NTSE_UPACK_DIR, and this also builds u_dtc_sgn and mk_u and adds the
rem U4/U6/U8 cross-check to pk_test. Without it those are skipped with a note.
setlocal
set ROOT=%~dp0..\..
set OUT=%ROOT%\build\plusone
set SRC=%~dp0
set LN=%ROOT%\littlenemo\src
set UP=%~1
if "%UP%"=="" set UP=%NTSE_UPACK_DIR%
if not "%UP%"=="" if not exist "%UP%\u_pack.h" (echo build-plusone: no u_pack.h in "%UP%" & exit /b 1)
if not exist "%OUT%\obj" mkdir "%OUT%\obj"
set FLAGS=-O2 -std=gnu11 -Wall -Wextra -Wno-misleading-indentation -Wno-format-truncation -D_FILE_OFFSET_BITS=64 -static
for %%F in (forward attn mamba loader json pool tokenizer nn) do (
    gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\%%F.o" "%LN%\%%F.c" || (echo build failed: %%F & exit /b 1)
)
gcc -O2 -std=c99 -mavx2 -D_POSIX_C_SOURCE=200809L -c -o "%OUT%\obj\nn_simd.o" "%LN%\nn_simd.c" || (echo build failed: nn_simd & exit /b 1)
set LIB="%OUT%\obj\forward.o" "%OUT%\obj\attn.o" "%OUT%\obj\mamba.o" "%OUT%\obj\nn.o" "%OUT%\obj\nn_simd.o" "%OUT%\obj\loader.o" "%OUT%\obj\json.o" "%OUT%\obj\pool.o" "%OUT%\obj\tokenizer.o"
gcc %FLAGS% -I"%LN%" -o "%OUT%\nq2_plusone.exe" "%SRC%nq2_plusone.c" %LIB% -lm || (echo build failed: nq2_plusone & exit /b 1)
gcc %FLAGS% -I"%LN%" -o "%OUT%\pk_diag.exe" "%SRC%pk_diag.c" %LIB% -lm || (echo build failed: pk_diag & exit /b 1)
gcc %FLAGS% -o "%OUT%\pk_dtc.exe" "%SRC%pk_dtc.c" -lm || (echo build failed: pk_dtc & exit /b 1)
gcc %FLAGS% -o "%OUT%\pk_mk.exe" "%SRC%pk_mk.c" -lm || (echo build failed: pk_mk & exit /b 1)
gcc %FLAGS% -o "%OUT%\pk_check.exe" "%SRC%pk_check.c" -lm || (echo build failed: pk_check & exit /b 1)
if "%UP%"=="" (
    gcc %FLAGS% -o "%OUT%\pk_test.exe" "%SRC%pk_test.c" -lm || (echo build failed: pk_test & exit /b 1)
    echo build-plusone: u_pack.h not given, skipped u_dtc_sgn, mk_u and the U cross-check in pk_test
) else (
    gcc %FLAGS% -DPK_WITH_UPACK -I"%UP%" -o "%OUT%\pk_test.exe" "%SRC%pk_test.c" -lm || (echo build failed: pk_test & exit /b 1)
    gcc %FLAGS% -I"%UP%" -o "%OUT%\u_dtc_sgn.exe" "%SRC%u_dtc_sgn.c" -lm || (echo build failed: u_dtc_sgn & exit /b 1)
    gcc %FLAGS% -I"%UP%" -o "%OUT%\mk_u.exe" "%SRC%mk_u.c" -lm || (echo build failed: mk_u & exit /b 1)
)
echo built the plus-one tools and tests in %OUT%