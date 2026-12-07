@echo off
rem NTSE-o2 accel lanes (research, scratch) - Windows, MinGW gcc.
rem Run from the REPO ROOT:  main\accel\build-accel.bat
rem Builds ONLY under main\accel\ (main\accel\bin, main\accel\obj). It never touches
rem the pure C build (build.bat, main\tools\, main\littlenemo\bin, main\littlenemo\obj).
rem No CUDA, OpenCL or Vulkan SDK is needed: the vendor runtimes are
rem loaded at run time, and the binaries run (on the CPU reference)
rem on machines with no GPU at all.
setlocal
set FLAGS=-O2 -std=c99 -ffp-contract=off -Wall -Wextra -static -D_FILE_OFFSET_BITS=64
set SRC=main\accel\src\accel_core.c main\accel\src\accel_cuda.c main\accel\src\accel_opencl.c
if not exist main\accel\bin mkdir main\accel\bin
if not exist main\accel\obj mkdir main\accel\obj
for %%T in (guard kernels stream real linear plan) do (
    gcc %FLAGS% -o main\accel\bin\test_accel_%%T.exe main\accel\tests\test_accel_%%T.c %SRC% -lm
    if errorlevel 1 (echo build failed: test_accel_%%T & exit /b 1)
)
gcc %FLAGS% -o main\accel\bin\ntse-accel-bench.exe main\accel\main\tools\ntse-accel-bench.c %SRC% -lm
if errorlevel 1 (echo build failed: ntse-accel-bench & exit /b 1)
rem Little Nemo with its projections on an accel lane. Elfie's sources
rem are compiled unmodified into main\accel\obj; nn.c is compiled with its
rem two public dispatch names renamed so main\accel\main\littlenemo\nn_accel.c
rem can route full projections and keep nn.c's scalar kernel as the
rem golden fallback.
set NFLAGS=%FLAGS% -D_POSIX_C_SOURCE=200809L
gcc %NFLAGS% -mavx2 -c -o main\accel\obj\nn_simd.o main\littlenemo\src\nn_simd.c
if errorlevel 1 (echo build failed: nn_simd & exit /b 1)
for %%F in (forward attn mamba loader json pool tokenizer nn_u8) do (
    gcc %NFLAGS% -c -o main\accel\obj\%%F.o main\littlenemo\src\%%F.c
    if errorlevel 1 (echo build failed: %%F & exit /b 1)
)
gcc %NFLAGS% -Dnemo_linear_bf16=nemo_cpu_linear_bf16 -Dnemo_linear_bf16_rows_auto=nemo_cpu_linear_bf16_rows_auto -c -o main\accel\obj\nn_cpu.o main\littlenemo\src\nn.c
if errorlevel 1 (echo build failed: nn_cpu & exit /b 1)
set NOBJ=main\accel\obj\forward.o main\accel\obj\attn.o main\accel\obj\mamba.o main\accel\obj\nn_cpu.o main\accel\obj\nn_simd.o main\accel\obj\loader.o main\accel\obj\json.o main\accel\obj\pool.o main\accel\obj\tokenizer.o main\accel\obj\nn_u8.o
gcc %NFLAGS% -o main\accel\bin\test_nemo_forward_accel.exe main\accel\main\littlenemo\test_nemo_forward_accel.c main\accel\main\littlenemo\nn_accel.c %NOBJ% %SRC% -lm
if errorlevel 1 (echo build failed: test_nemo_forward_accel & exit /b 1)
echo built main\accel\bin: 6 accel suites, ntse-accel-bench, test_nemo_forward_accel
