# Eval report: G2 (2026-11-30 14:52 ET, TheWorkstation clock)
Machine: TheWorkstation, 12th Gen Intel(R) Core(TM) i5-12450H, CPU only (no GPU). Scratch HEAD 9f913c6. Reader D:\scratch\ntse-o2-2026-11-27\build\plusone-mid\ln_retain_p.exe (sha256 7d32dce3148ff191), MSYS2 GCC 16.2.0, no debug sections (release-type; exact -O flags not recorded). Packs: --ppack D:\scratch\ntse-o2-2026-11-27\build\retention\plusone-mid\nemo9b-u4m.nq2 --ppack D:\scratch\ntse-o2-2026-11-27\build\retention\plusone-mid\nemo9b-u6m.nq2 --ppack D:\scratch\ntse-o2-2026-11-27\build\retention\plusone\nemo9b-s5-r14.nq2

| Run | Threads (runner) | OS threads max | CPU s / wall s | Wall s | Config | First | All | NLL | Hash |
|---|---|---|---|---|---|---|---|---|---|
| a3t8 | 8 | 11 | 5.80 | 943.1 | base | 49/139 | 44/139 | 456.691305 | 8db9f55f7ff5f1ed |
| a3t8 | 8 | 11 | 5.80 | 1051.9 | mm4_s5in | 116/139 | 110/139 | 212.614185 | eb5470cb8325c353 |
| term1 | 1 | 3 | 0.78 | 919.6 | base | 17/50 | 16/50 | 163.605913 | 2dbb65ab1fdc090b |
| term1 | 1 | 3 | 0.78 | 1217.2 | mm4_s5in | 47/50 | 46/50 | 25.389536 | c91c6be783521290 |
| term4 | 4 | 7 | 2.42 | 662.4 | base | 17/50 | 16/50 | 163.605913 | 2dbb65ab1fdc090b |
| term4 | 4 | 7 | 2.42 | 436.6 | mm4_s5in | 47/50 | 46/50 | 25.389536 | c91c6be783521290 |
| term8 | 8 | 11 | 5.89 | 421.8 | base | 17/50 | 16/50 | 163.605913 | 2dbb65ab1fdc090b |
| term8 | 8 | 11 | 5.89 | 421.7 | mm4_s5in | 47/50 | 46/50 | 25.389536 | c91c6be783521290 |

## Hash identity across thread counts (term set)
- mm4_s5in : term1=c91c6be783521290, term4=c91c6be783521290, term8=c91c6be783521290 -> IDENTICAL
- base : term1=2dbb65ab1fdc090b, term4=2dbb65ab1fdc090b, term8=2dbb65ab1fdc090b -> IDENTICAL

## Flips vs bf16 (ref row of the same run), and ref row vs the earlier reference
- a3t8 ref vs earlier ref (PS9A3): 0 flips 
- a3t8 mm4_s5in vs bf16: 0 flips
- term8 ref vs earlier ref (PS9term8): 0 flips 
- term8 mm4_s5in vs bf16: 0 flips

## CORRECTION (Mr Data, 2:58 PM ET): plan G2 has no ref row, so the "0 flips" lines above are empty comparisons, not results.
Flips against the bf16 ref rows of G1 (out\G1\a3t8-detail.tsv, term8-detail.tsv), from chk.ps1:
- a3t8 mm4_s5in: 6 flips. Gains: q46 (all 0->1), p_insect_2 (first and all 0->1), p_water_1 (all 0->1). Losses: r04 (all 1->0, NLL 0.855->1.103), r09 (first and all 1->0, NLL 1.180->2.408), k07 (calib/answerable, first and all 1->0, NLL 0.139->0.954).
- term8 mm4_s5in: 1 flip, t46 (all 0->1, NLL 1.207->0.501), a gain.
