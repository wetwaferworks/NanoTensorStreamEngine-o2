@echo off
rem Lane 2 and lane 6 tools (Douglas, 2026-11-30): pure C, MinGW gcc, output in build\plusone-d26\ (ignored by git).
rem Builds nq2_plusone, pk_dtc, pk_check, pk_test (with the U4/U6/U8 cross-check), pk_ztest, pk_mixstat and the lane tools pk_lane3, pk_lane3_cap and pk_lane4. Leaves build\plusone\ alone.
rem Paths updated Dec 5, 2026 for the main\ layout; u_pack.h now comes from this folder.
setlocal
set ROOT=%~dp0..\..\..
set OUT=%ROOT%\build\plusone-d26
set SRC=%~dp0
set LN=%ROOT%\main\littlenemo\src
set UP=%~dp0.
if not exist "%OUT%\obj" mkdir "%OUT%\obj"
set FLAGS=-O2 -std=gnu11 -ffp-contract=off -Wall -Wextra -Wno-misleading-indentation -Wno-format-truncation -D_FILE_OFFSET_BITS=64 -static
for %%F in (forward attn mamba loader json pool tokenizer nn nn_u8) do (
    gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\%%F.o" "%LN%\%%F.c" || (echo build failed: %%F & exit /b 1)
)
gcc -O2 -std=c99 -mavx2 -ffp-contract=off -D_POSIX_C_SOURCE=200809L -c -o "%OUT%\obj\nn_simd.o" "%LN%\nn_simd.c" || (echo build failed: nn_simd & exit /b 1)
set LIB="%OUT%\obj\forward.o" "%OUT%\obj\attn.o" "%OUT%\obj\mamba.o" "%OUT%\obj\nn.o" "%OUT%\obj\nn_simd.o" "%OUT%\obj\loader.o" "%OUT%\obj\json.o" "%OUT%\obj\pool.o" "%OUT%\obj\tokenizer.o" "%OUT%\obj\nn_u8.o"
gcc %FLAGS% -I"%LN%" -o "%OUT%\nq2_plusone.exe" "%SRC%nq2_plusone.c" %LIB% -lm || (echo build failed: nq2_plusone & exit /b 1)
gcc %FLAGS% -I"%LN%" -I"%UP%" -o "%OUT%\pk_mixstat.exe" "%SRC%pk_mixstat.c" %LIB% -lm || (echo build failed: pk_mixstat & exit /b 1)
gcc %FLAGS% -I"%LN%" -o "%OUT%\pk_lane3.exe" "%SRC%pk_lane3.c" %LIB% -lm || (echo build failed: pk_lane3 & exit /b 1)
gcc %FLAGS% -I"%LN%" -o "%OUT%\pk_lane3_cap.exe" "%SRC%pk_lane3_cap.c" %LIB% -lm || (echo build failed: pk_lane3_cap & exit /b 1)
gcc %FLAGS% -I"%LN%" -o "%OUT%\pk_lane4.exe" "%SRC%pk_lane4.c" %LIB% -lm || (echo build failed: pk_lane4 & exit /b 1)
gcc %FLAGS% -o "%OUT%\pk_dtc.exe" "%SRC%pk_dtc.c" -lm || (echo build failed: pk_dtc & exit /b 1)
gcc %FLAGS% -o "%OUT%\pk_check.exe" "%SRC%pk_check.c" -lm || (echo build failed: pk_check & exit /b 1)
gcc %FLAGS% -DPK_WITH_UPACK -I"%UP%" -o "%OUT%\pk_test.exe" "%SRC%pk_test.c" -lm || (echo build failed: pk_test & exit /b 1)
gcc %FLAGS% -o "%OUT%\pk_ztest.exe" "%SRC%pk_ztest.c" -lm || (echo build failed: pk_ztest & exit /b 1)
echo built nq2_plusone, pk_mixstat, pk_lane3, pk_lane3_cap, pk_lane4, pk_dtc, pk_check, pk_test and pk_ztest in %OUT%