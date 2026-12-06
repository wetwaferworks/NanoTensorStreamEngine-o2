# Building nq2_glimmer_infer on Windows (December 5, 2026)

`main/tools/nq2_glimmer_infer.c` builds as written on Linux. With MinGW gcc
on Windows it needs three small things. Elfie's file in the tree is
unchanged. These were applied only to a build copy for the smoke test.

1. `sys/mman.h` does not exist on MinGW. The engine includes it but never
   calls mmap, so an empty `sys/mman.h` is enough.
2. MinGW has no `pread()`, and `open()` defaults to text mode.
   `win_posix_shim.h` is force-included. It adds a positional `pread`
   (ReadFile with an offset) and makes `O_RDONLY` binary.
3. `long` is 32 bits on Windows. `js_long()` reads safetensors byte offsets
   with `strtol`, which tops out at 2 GiB, so every tensor past 2 GiB in a
   shard was dropped. The run failed with "norm ... missing or wrong size".
   `nq2_glimmer_infer.windows-long.diff` changes three lines to
   `long long` and `strtoll`. This is worth taking upstream, because it is
   correct on Linux too.

Build command used, from `main/tools`:

    gcc -O3 -march=native -std=gnu11 -D_FILE_OFFSET_BITS=64 -I . -I <this folder> -include <this folder>/win_posix_shim.h -o nq2_glimmer_infer.exe <patched copy of nq2_glimmer_infer.c> -lm -lpthread