# r31 SN_XS_SEQSCAN / SN_XS_DIRECT A/B - TheWorkstation i5-12450H

2026-11-30 21:51 ET. 4 new tokens, --cache-mb 3072, Round-7 prompt, BelowNormal. Round 7 = 0.183 tok/s. Baseline = mean flags-off 8-thread decode tok/s.

| run | thr | flags | decode tok/s | x R7 | x baseline | prefill tok/s | wall s | peak WS MB | min avail MB | floor | max pg out/s | max pg in/s | read GB | aborted | tokens == flags-off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dirc3072a-t8 | 8 | SN_XS_DIRECT=1 | 0.1322 | 0.72 |  | 0.37 | 127.8 | 4176 | 3011 | 750 | 0 | 4469 | 36.33 |  | no ref |
| dirc3072b-t8 | 8 | SN_XS_DIRECT=1 | 0.1334 | 0.73 |  | 0.37 | 127.1 | 4173 | 3012 | 750 | 0 | 4316 | 35.65 |  | no ref |

flags-off reference token SHA-256: 
distinct token hashes across completed runs: 1
