@echo off
rem The CUDA lane of the Ozaki II converters - Windows, MinGW gcc. Run from the REPO ROOT:
rem     main\accel\build-gpuconv.bat
rem Builds ONLY into build\gpuconv (git-ignored). No CUDA SDK is needed to build: the CUDA driver and NVRTC
rem are loaded at run time (main\accel\src\gc_cuda.c); without them the converters say so and run on the CPU.
rem   nq2_uconv.exe       U4/U6/U8 converter, CUDA lane on by default (--no-gpu turns it off)
rem   nq2_uconv-cpu.exe   the same source without the lane (the CPU reference)
rem   pk_mconv.exe        plus-one family converter (U4M/U6M, S5/S7/S9c), CUDA lane on by default
rem   pk_mconv-cpu.exe    the same source without the lane
rem   test_gc_pick.exe    the lane against the CPU search, group by group and byte by byte
rem Headers live in main\tools\plusone (u_pack.h, pk1.h with the U4M / U6M kind).
setlocal
set OUT=build\gpuconv
set LN=main\littlenemo\src
set FLAGS=-O2 -std=gnu11 -ffp-contract=off -Wall -Wextra -Wno-misleading-indentation -Wno-format-truncation -D_FILE_OFFSET_BITS=64 -static
if not exist build mkdir build
if not exist %OUT%\obj mkdir %OUT%\obj
if not exist %OUT%\gen mkdir %OUT%\gen
gcc -O2 -std=c99 -Wall -o %OUT%\cu2h.exe main\accel\tools\cu2h.c || (echo build failed: cu2h & exit /b 1)
%OUT%\cu2h.exe main\accel\src\gc_kernels.cu %OUT%\gen\gc_kernels_cuda.h gc_cuda_src || (echo cu2h failed & exit /b 1)
for %%F in (forward attn mamba loader json pool tokenizer nn nn_u8) do (
    gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -c -o "%OUT%\obj\%%F.o" "%LN%\%%F.c" || (echo build failed: %%F & exit /b 1)
)
gcc -O2 -std=c99 -mavx2 -ffp-contract=off -D_POSIX_C_SOURCE=200809L -c -o "%OUT%\obj\nn_simd.o" "%LN%\nn_simd.c" || (echo build failed: nn_simd & exit /b 1)
set LIB=%OUT%\obj\forward.o %OUT%\obj\attn.o %OUT%\obj\mamba.o %OUT%\obj\nn.o %OUT%\obj\nn_simd.o %OUT%\obj\loader.o %OUT%\obj\json.o %OUT%\obj\pool.o %OUT%\obj\tokenizer.o %OUT%\obj\nn_u8.o
set UI=-Imain\tools\plusone -I%LN% -Imain\accel\src -I%OUT%\gen
set PI=-Imain\tools\plusone -I%LN% -Imain\accel\src -I%OUT%\gen
gcc %FLAGS% %UI% -o %OUT%\nq2_uconv-cpu.exe main\tools\plusone\nq2_uconv.c %LIB% -lm || (echo build failed: nq2_uconv-cpu & exit /b 1)
gcc %FLAGS% -DNQ2_GPU %UI% -o %OUT%\nq2_uconv.exe main\tools\plusone\nq2_uconv.c main\accel\src\gc_cuda.c %LIB% -lm || (echo build failed: nq2_uconv & exit /b 1)
gcc %FLAGS% %PI% -o %OUT%\pk_mconv-cpu.exe main\tools\plusone\o2mid\pk_mconv.c %LIB% -lm || (echo build failed: pk_mconv-cpu & exit /b 1)
gcc %FLAGS% -DNQ2_GPU %PI% -o %OUT%\pk_mconv.exe main\tools\plusone\o2mid\pk_mconv.c main\accel\src\gc_cuda.c %LIB% -lm || (echo build failed: pk_mconv & exit /b 1)
gcc %FLAGS% -Wno-unused-function -Wno-old-style-declaration -DNQ2_GPU -Imain\tools\plusone -Imain\tools\plusone\o2mid -I%LN% -Imain\accel\src -I%OUT%\gen -o %OUT%\test_gc_pick.exe main\accel\tests\test_gc_pick.c main\accel\src\gc_cuda.c -lm || (echo build failed: test_gc_pick & exit /b 1)
echo built %OUT%: nq2_uconv (CUDA lane), nq2_uconv-cpu, pk_mconv (CUDA lane), pk_mconv-cpu, test_gc_pick
