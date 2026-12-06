# Eval report: G1 (2026-11-30 14:35 ET, TheWorkstation clock)
Machine: TheWorkstation, 12th Gen Intel(R) Core(TM) i5-12450H, CPU only (no GPU). Scratch HEAD 9f913c6. Reader D:\scratch\ntse-o2-2026-11-27\build\plusone-mid\ln_retain_p.exe (sha256 7d32dce3148ff191), MSYS2 GCC 16.2.0, no debug sections (release-type; exact -O flags not recorded). Packs: P0 U4M, P1 U6M, P2 S5:1/4, U4

| Run | Threads (runner) | OS threads max | CPU s / wall s | Wall s | Config | First | All | NLL | Hash |
|---|---|---|---|---|---|---|---|---|---|
| a3t8 | 8 | 11 | 6.47 | 1178.1 | base | 49/139 | 44/139 | 456.691305 | 8db9f55f7ff5f1ed |
| a3t8 | 8 | 11 | 6.47 | 1225.4 | ref | 117/139 | 110/139 | 211.877925 | c5745d4ad8cb7f91 |
| a3t8 | 8 | 11 | 6.47 | 1517.2 | p_u4m | 118/139 | 113/139 | 215.969246 | ddb0ba096ee14c30 |
| a3t8 | 8 | 11 | 6.47 | 1570.7 | p_u6m | 117/139 | 112/139 | 207.581194 | ae396d6deb2c91d5 |
| a3t8 | 8 | 11 | 6.47 | 1436.9 | m4_s5in | 120/139 | 115/139 | 188.383462 | 082e5888a5d2487e |
| term1 | 1 | 3 | 0.86 | 2085.0 | base | 17/50 | 16/50 | 163.605913 | 2dbb65ab1fdc090b |
| term1 | 1 | 3 | 0.86 | 1387.5 | ref | 47/50 | 45/50 | 24.290164 | 6d76c8f8052da1a5 |
| term1 | 1 | 3 | 0.86 | 1516.0 | p_u4m | 48/50 | 47/50 | 26.692948 | 0fc3692373c6af8f |
| term1 | 1 | 3 | 0.86 | 1439.7 | p_u6m | 47/50 | 46/50 | 23.423472 | 9665a7589e0453a9 |
| term1 | 1 | 3 | 0.86 | 1496.1 | m4_s5in | 48/50 | 47/50 | 18.976607 | cc3d1a3490a7d598 |
| term4 | 4 | 7 | 2.10 | 1094.1 | base | 17/50 | 16/50 | 163.605913 | 2dbb65ab1fdc090b |
| term4 | 4 | 7 | 2.10 | 897.7 | ref | 47/50 | 45/50 | 24.290164 | 6d76c8f8052da1a5 |
| term4 | 4 | 7 | 2.10 | 667.6 | p_u4m | 48/50 | 47/50 | 26.692948 | 0fc3692373c6af8f |
| term4 | 4 | 7 | 2.10 | 502.7 | p_u6m | 47/50 | 46/50 | 23.423472 | 9665a7589e0453a9 |
| term4 | 4 | 7 | 2.10 | 435.9 | m4_s5in | 48/50 | 47/50 | 18.976607 | cc3d1a3490a7d598 |
| term8 | 8 | 11 | 5.55 | 330.9 | base | 17/50 | 16/50 | 163.605913 | 2dbb65ab1fdc090b |
| term8 | 8 | 11 | 5.55 | 330.9 | ref | 47/50 | 45/50 | 24.290164 | 6d76c8f8052da1a5 |
| term8 | 8 | 11 | 5.55 | 383.7 | p_u4m | 48/50 | 47/50 | 26.692948 | 0fc3692373c6af8f |
| term8 | 8 | 11 | 5.55 | 401.5 | p_u6m | 47/50 | 46/50 | 23.423472 | 9665a7589e0453a9 |
| term8 | 8 | 11 | 5.55 | 310.8 | m4_s5in | 48/50 | 47/50 | 18.976607 | cc3d1a3490a7d598 |

## Hash identity across thread counts (term set)
- ref : term1=6d76c8f8052da1a5, term4=6d76c8f8052da1a5, term8=6d76c8f8052da1a5 -> IDENTICAL
- m4_s5in : term1=cc3d1a3490a7d598, term4=cc3d1a3490a7d598, term8=cc3d1a3490a7d598 -> IDENTICAL
- p_u6m : term1=9665a7589e0453a9, term4=9665a7589e0453a9, term8=9665a7589e0453a9 -> IDENTICAL
- base : term1=2dbb65ab1fdc090b, term4=2dbb65ab1fdc090b, term8=2dbb65ab1fdc090b -> IDENTICAL
- p_u4m : term1=0fc3692373c6af8f, term4=0fc3692373c6af8f, term8=0fc3692373c6af8f -> IDENTICAL

## Flips vs bf16 (ref row of the same run), and ref row vs the earlier reference
- a3t8 ref vs earlier ref (PS9A3): 0 flips 
- a3t8 m4_s5in vs bf16: 9 flips: q46 (quiz/science) first 1->1, all 0->1, NLL 1.206->0.311, gain; q48 (quiz/science) first 0->1, all 0->1, NLL 0.875->0.460, gain; r01 (pass/passage) first 0->1, all 0->1, NLL 1.343->0.866, gain; p_insect_1 (para/paraphrase) first 0->1, all 0->1, NLL 0.875->0.460, gain; m08 (multi/multistep) first 1->1, all 1->0, NLL 0.533->1.456, loss; p_water_1 (para/paraphrase) first 1->1, all 0->1, NLL 1.206->0.311, gain; p_insect_2 (para/paraphrase) first 0->1, all 0->1, NLL 0.839->0.561, gain; p_water_2 (para/paraphrase) first 1->1, all 0->1, NLL 1.637->0.599, gain; r04 (pass/passage) first 1->0, all 1->0, NLL 0.855->0.975, loss
- a3t8 p_u4m vs bf16: 7 flips: q46 (quiz/science) first 1->1, all 0->1, NLL 1.206->0.306, gain; p_insect_1 (para/paraphrase) first 0->1, all 0->1, NLL 0.875->0.599, gain; q48 (quiz/science) first 0->1, all 0->1, NLL 0.875->0.599, gain; m10 (multi/multistep) first 1->0, all 1->0, NLL 0.244->1.070, loss; r09 (pass/passage) first 1->0, all 1->0, NLL 1.180->3.132, loss; p_insect_2 (para/paraphrase) first 0->1, all 0->1, NLL 0.839->0.600, gain; p_water_1 (para/paraphrase) first 1->1, all 0->1, NLL 1.206->0.306, gain
- a3t8 p_u6m vs bf16: 2 flips: q46 (quiz/science) first 1->1, all 0->1, NLL 1.206->0.655, gain; p_water_1 (para/paraphrase) first 1->1, all 0->1, NLL 1.206->0.655, gain
- term8 ref vs earlier ref (PS9term8): 0 flips 
- term8 p_u4m vs bf16: 2 flips: t48 (term/turn-end) first 0->1, all 0->1, NLL 0.880->0.616, gain; t46 (term/turn-end) first 1->1, all 0->1, NLL 1.207->0.306, gain
- term8 m4_s5in vs bf16: 2 flips: t46 (term/turn-end) first 1->1, all 0->1, NLL 1.207->0.311, gain; t48 (term/turn-end) first 0->1, all 0->1, NLL 0.880->0.464, gain
- term8 p_u6m vs bf16: 1 flips: t46 (term/turn-end) first 1->1, all 0->1, NLL 1.207->0.655, gain
