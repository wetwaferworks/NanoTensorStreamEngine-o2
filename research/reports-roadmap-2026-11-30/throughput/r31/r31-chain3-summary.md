# r31 SN_XS_SEQSCAN / SN_XS_DIRECT A/B - TheWorkstation i5-12450H

2026-11-30 21:37 ET. 4 new tokens, --cache-mb 1024, Round-7 prompt, BelowNormal. Round 7 = 0.183 tok/s. Baseline = mean flags-off 8-thread decode tok/s.

| run | thr | flags | decode tok/s | x R7 | x baseline | prefill tok/s | wall s | peak WS MB | min avail MB | floor | max pg out/s | max pg in/s | read GB | aborted | tokens == flags-off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dir2-t8 | 8 | SN_XS_DIRECT=1 | 0.1297 | 0.71 |  | 0.368 | 128.6 | 2115 | 5148 | 750 | 0 | 4345 | 36.52 |  | no ref |
| dir2-t4 | 4 | SN_XS_DIRECT=1 | 0.1342 | 0.73 |  | 0.364 | 127.7 | 2024 | 5205 | 750 | 0 | 11900 | 36.61 |  | no ref |
| dir2-t1 | 1 | SN_XS_DIRECT=1 | 0.0688 | 0.38 |  | 0.184 | 250.9 | 1972 | 5008 | 750 | 0 | 4160 | 35.94 |  | no ref |

flags-off reference token SHA-256: 
distinct token hashes across completed runs: 1
