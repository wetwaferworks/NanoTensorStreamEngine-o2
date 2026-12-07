# Builds pchie_pet.exe from the PCHIE weekly copy with the ucrt64 gcc (the same flags as the Makefile, CUDA=0; this gcc has no libgomp, so OpenMP pragmas compile serial).
$ErrorActionPreference = 'Continue'
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
$root = 'D:\scratch\pchie-2026-12-06'
Set-Location $root
$dirs = 'src','src/ternary','src/runtime','src/ternary_core','src/core','src/harness','src/research','src/rl','src/auth','src/anchor','src/neml','src/maze','src/trace','src/vision'
$src = foreach ($d in $dirs) { Get-ChildItem "$d/*.c" -ErrorAction SilentlyContinue | % { "$d/" + $_.Name } }
$src = $src | ? { $_ -notmatch 'g4_cuda_stub_unused' }
$out = 'build-win/pchie_pet.exe'
$log = 'D:\scratch\research-magnitude-2026-12-06\pet-build.txt'
$args = @('-std=c11','-Wall','-Wextra','-Werror','-O2','-ffp-contract=off','-fno-fast-math','-fno-builtin','-mfpmath=sse','-msse2','-Wno-unknown-pragmas','-Iinclude','-Isrc/ternary','-D__USE_MINGW_ANSI_STDIO=1','tools/pchie_pet.c') + $src + @('-static','-lm','-lpthread','-lshell32','-lbcrypt','-o',$out)
& gcc @args > $log 2>&1
"gcc exit $LASTEXITCODE"

