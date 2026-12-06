@echo off
rem NTSE int8 lanes (research, scratch) - Windows, MinGW-w64 gcc (msys64 ucrt64).
rem Run from accel\int8. Builds only into accel\int8\bin. No CUDA or Vulkan
rem SDK is needed: nvcuda.dll, NVRTC and vulkan-1.dll load at run time.
setlocal
set FLAGS=-O2 -std=c99 -Wall -Wextra -static -D_FILE_OFFSET_BITS=64
set SRC=src\i8_core.c src\i8_sha256.c src\i8_cuda.c src\i8_vulkan.c
if not exist bin mkdir bin
gcc %FLAGS% -DNTSE_I8_TESTING -o bin\test_i8.exe tests\test_i8.c %SRC%
if errorlevel 1 (echo build failed: test_i8 & exit /b 1)
gcc %FLAGS% -o bin\i8-bench.exe tools\i8-bench.c %SRC%
if errorlevel 1 (echo build failed: i8-bench & exit /b 1)
gcc %FLAGS% -o bin\test_i8_cudasrc.exe tests\test_i8_cudasrc.c %SRC%
if errorlevel 1 (echo build failed: test_i8_cudasrc & exit /b 1)
echo built bin\: test_i8.exe i8-bench.exe test_i8_cudasrc.exe
