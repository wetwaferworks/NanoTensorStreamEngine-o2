# r31 SN_XS_SEQSCAN / SN_XS_DIRECT A/B - TheWorkstation i5-12450H

2026-11-30 21:28 ET. 4 new tokens, --cache-mb 1024, Round-7 prompt, BelowNormal. Round 7 = 0.183 tok/s. Baseline = mean flags-off 8-thread decode tok/s.

| run | thr | flags | decode tok/s | x R7 | x baseline | prefill tok/s | wall s | peak WS MB | min avail MB | floor | max pg out/s | max pg in/s | read GB | aborted | tokens == flags-off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| off-t8 | 8 | off | 0.176 | 0.96 |  | 0.819 | 68 | 2094 | 3300 | 1500 | 0 | 222745 | 34.76 |  | yes |
| seq-t8 | 8 | SN_XS_SEQSCAN=1 | 0.1754 | 0.96 |  | 0.838 | 66.6 | 2091 | 3325 | 1500 | 0 | 458282 | 34.6 |  | yes |
| seq-t4 | 4 | SN_XS_SEQSCAN=1 | 0.1248 | 0.68 |  | 0.637 | 89.3 | 2010 | 3677 | 1500 | 0 | 358538 | 34.38 |  | yes |
| seq-t1 | 1 | SN_XS_SEQSCAN=1 | 0.035 | 0.19 |  | 0.197 | 294.7 | 1964 | 3957 | 1500 | 0 | 118310 | 34.42 |  | yes |
| dir-t8 | 8 | SN_XS_DIRECT=1 | 0.0413 | 0.23 |  | 0.366 | 195.3 | 2114 | 5202 | 1500 | 0 | 7956 | 37.87 |  | yes |
| dir-t4 | 4 | SN_XS_DIRECT=1 | 0.0419 | 0.23 |  | 0.364 | 194 | 2024 | 5026 | 750 | 0 | 4221 | 36.84 |  | yes |
| dir-t1 | 1 | SN_XS_DIRECT=1 | 0.0307 | 0.17 |  | 0.18 | 326.3 | 1973 | 5190 | 750 | 0 | 39376 | 36.49 |  | yes |

flags-off reference token SHA-256: 06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8
distinct token hashes across completed runs: 1
