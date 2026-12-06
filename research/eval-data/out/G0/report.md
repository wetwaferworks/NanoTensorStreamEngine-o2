# Eval report: G0 (2026-11-30 14:46 ET, TheWorkstation clock)
Machine: TheWorkstation, 12th Gen Intel(R) Core(TM) i5-12450H, CPU only (no GPU). Scratch HEAD 9f913c6. Reader D:\scratch\ntse-o2-2026-11-27\build\plusone-mid\ln_retain_p.exe (sha256 7d32dce3148ff191), MSYS2 GCC 16.2.0, no debug sections (release-type; exact -O flags not recorded). Packs: 

| Run | Threads (runner) | OS threads max | CPU s / wall s | Wall s | Config | First | All | NLL | Hash |
|---|---|---|---|---|---|---|---|---|---|
| term12 | 12 | 15 | 7.10 | 307.4 | base | 17/50 | 16/50 | 163.605913 | 2dbb65ab1fdc090b |
| term12 | 12 | 15 | 7.10 | 270.3 | ref | 47/50 | 45/50 | 24.290164 | 6d76c8f8052da1a5 |

## Hash identity across thread counts (term set)
- ref : term12=6d76c8f8052da1a5 -> IDENTICAL
- base : term12=2dbb65ab1fdc090b -> IDENTICAL

## Flips vs bf16 (ref row of the same run), and ref row vs the earlier reference
