@echo off
rem Build the plus-one pack tools (pure C, MinGW gcc). Run from any folder; the root build.bat calls it.
rem Output goes to build\plusone\ (ignored by git).
rem
rem This file is a plain list of compiler commands, one per line, with no loops.
rem The Linux build is the Makefile in this folder; see BUILDING.md for what the
rem build does and does not do.
rem
rem Builds nq2_plusone, pk_dtc, pk_check, pk_mk, pk_diag, the U-series sign-sum lane u_dtc_sgn and its test pack
rem writer mk_u, and the test pk_test with the U4/U6/U8 cross-check against u_pack.h (the U-series header, in this folder).
rem Also the Ozaki II conversion tools (docs\OZAKI-II-CONVERSION.md): nq2_uconv (U-pack converter with the candidate
rem pool), pk_mconv (U4M / U6M and S5 / S7 / S9c), u_conv_test (its unit tests), u_crt_audit (exact residue reference, audit only) and u_kmax (accumulator certificates).
setlocal
set ROOT=%~dp0..\..\..
set OUT=%ROOT%\build\plusone
set SRC=%~dp0
set LN=%ROOT%\main\littlenemo\src
if not exist "%SRC%u_pack.h" (echo build-plusone: u_pack.h missing from %SRC% & exit /b 1)
if not exist "%OUT%\obj" mkdir "%OUT%\obj"
set FLAGS=-O2 -std=gnu11 -ffp-contract=off -Wall -Wextra -Wno-misleading-indentation -Wno-format-truncation -D_FILE_OFFSET_BITS=64 -static
gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\forward.o" "%LN%\forward.c" || (echo build failed: forward & exit /b 1)
gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\nn_u8.o" "%LN%\nn_u8.c" || (echo build failed: nn_u8 & exit /b 1)
gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\attn.o" "%LN%\attn.c" || (echo build failed: attn & exit /b 1)
gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\mamba.o" "%LN%\mamba.c" || (echo build failed: mamba & exit /b 1)
gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\loader.o" "%LN%\loader.c" || (echo build failed: loader & exit /b 1)
gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\json.o" "%LN%\json.c" || (echo build failed: json & exit /b 1)
gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\pool.o" "%LN%\pool.c" || (echo build failed: pool & exit /b 1)
gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\tokenizer.o" "%LN%\tokenizer.c" || (echo build failed: tokenizer & exit /b 1)
gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\nn.o" "%LN%\nn.c" || (echo build failed: nn & exit /b 1)
gcc -O2 -std=c99 -mavx2 -ffp-contract=off -D_POSIX_C_SOURCE=200809L -c -o "%OUT%\obj\nn_simd.o" "%LN%\nn_simd.c" || (echo build failed: nn_simd & exit /b 1)
set LIB="%OUT%\obj\forward.o" "%OUT%\obj\attn.o" "%OUT%\obj\mamba.o" "%OUT%\obj\nn.o" "%OUT%\obj\nn_simd.o" "%OUT%\obj\loader.o" "%OUT%\obj\json.o" "%OUT%\obj\pool.o" "%OUT%\obj\tokenizer.o" "%OUT%\obj\nn_u8.o"
gcc %FLAGS% -I"%LN%" -o "%OUT%\nq2_plusone.exe" "%SRC%nq2_plusone.c" %LIB% -lm || (echo build failed: nq2_plusone & exit /b 1)
gcc %FLAGS% -I"%LN%" -o "%OUT%\pk_diag.exe" "%SRC%pk_diag.c" %LIB% -lm || (echo build failed: pk_diag & exit /b 1)
gcc %FLAGS% -I"%LN%" -o "%OUT%\nq2_uconv.exe" "%SRC%nq2_uconv.c" %LIB% -lm || (echo build failed: nq2_uconv & exit /b 1)
gcc %FLAGS% -I"%SRC%." -I"%LN%" -o "%OUT%\pk_mconv.exe" "%SRC%o2mid\pk_mconv.c" %LIB% -lm || (echo build failed: pk_mconv & exit /b 1)
gcc %FLAGS% -o "%OUT%\pk_dtc.exe" "%SRC%pk_dtc.c" -lm || (echo build failed: pk_dtc & exit /b 1)
gcc %FLAGS% -o "%OUT%\pk_mk.exe" "%SRC%pk_mk.c" -lm || (echo build failed: pk_mk & exit /b 1)
gcc %FLAGS% -o "%OUT%\pk_check.exe" "%SRC%pk_check.c" -lm || (echo build failed: pk_check & exit /b 1)
gcc %FLAGS% -DPK_WITH_UPACK -o "%OUT%\pk_test.exe" "%SRC%pk_test.c" -lm || (echo build failed: pk_test & exit /b 1)
gcc %FLAGS% -o "%OUT%\u_dtc_sgn.exe" "%SRC%u_dtc_sgn.c" -lm || (echo build failed: u_dtc_sgn & exit /b 1)
gcc %FLAGS% -o "%OUT%\mk_u.exe" "%SRC%mk_u.c" -lm || (echo build failed: mk_u & exit /b 1)
gcc %FLAGS% -o "%OUT%\u_conv_test.exe" "%SRC%u_conv_test.c" -lm || (echo build failed: u_conv_test & exit /b 1)
gcc %FLAGS% -o "%OUT%\u_crt_audit.exe" "%SRC%u_crt_audit.c" -lm || (echo build failed: u_crt_audit & exit /b 1)
gcc %FLAGS% -o "%OUT%\u_kmax.exe" "%SRC%u_kmax.c" -lm || (echo build failed: u_kmax & exit /b 1)
gcc %FLAGS% -o "%OUT%\u_io_test.exe" "%SRC%u_io_test.c" -lm || (echo build failed: u_io_test & exit /b 1)
echo built the plus-one tools, u_dtc_sgn, mk_u, pk_test, pk_mconv and the Ozaki II conversion tools in %OUT%
