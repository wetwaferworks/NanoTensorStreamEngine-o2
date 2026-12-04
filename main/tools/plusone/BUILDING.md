# Building the plus-one pack tools

The tools in this folder are pure C. They build with the system C
compiler and `make`. There is nothing else to install and nothing is
downloaded at build time.

## Commands

Run from this folder (`main/tools/plusone/`):

```sh
make          # compile the tools into ../../../build/plusone/
make check    # build, then run the u_conv_test and pk_test suites
make clean    # remove ../../../build/plusone/
make -n       # print every command the build would run, running none
```

`build-plusone.sh` is a thin wrapper that forwards to this Makefile
(`sh main/tools/plusone/build-plusone.sh check` works too). On Windows,
`build-plusone.bat` runs the same compiler commands directly under
MinGW gcc; it is a plain list of commands with no loops.

## What the build does, and does not do

The build runs the C compiler on the sources listed in the Makefile
and links fourteen tools. That is the whole of it. In particular:

- No network access, no downloads, no package manager, no install step.
- No writes outside `../../../build/plusone/` (which `.gitignore` covers).
- Building never executes the programs it produces. The test suites
  run only under the separate, explicit `make check` target.
- Every command is echoed as it runs; `make -n` shows the full list
  before anything is executed.

The only platform probe is `uname -m`, used to add `-mavx2` for the
SIMD engine file on x86_64. Set `CC` to pick a different compiler.

## Verifying a build

`make check` runs two suites:

- `u_conv_test`: the Ozaki II converter unit tests. A healthy run
  reports 72,108 checks with 0 failures, and identical result hashes
  at 1, 2, 4, 8 and 12 threads (counts as of the 0.2.0 sources).
- `pk_test`: writes small synthetic U4/U6/U8 packs into a scratch
  folder, cross-checks them against `u_pack.h`, and removes them.

## Notes

- `nq2_uconv_glimmer` is the Glimmer port of the U-converter: it converts a Muse Glimmer checkpoint's text stack (embeddings, attention and MLP matrices, lm_head) to U4/U6/U8 packs in the same flags-8 format as `nq2_uconv`, streaming tensors in row blocks so the 30B checkpoint converts in bounded memory.
- The Windows batch build adds `-static` and omits `-pthread`
  (MinGW). It also builds `u_io_test`, as does this Makefile; the
  retired shell script did not, which was drift between the two.
- The root `build.sh` still calls `build-plusone.sh`, so the
  whole-repo build is unchanged.
