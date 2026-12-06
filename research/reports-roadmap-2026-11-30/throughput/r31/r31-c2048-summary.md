# r31 SN_XS_SEQSCAN / SN_XS_DIRECT A/B - TheWorkstation i5-12450H

2026-11-30 21:47 ET. 4 new tokens, --cache-mb 2048, Round-7 prompt, BelowNormal. Round 7 = 0.183 tok/s. Baseline = mean flags-off 8-thread decode tok/s.

| run | thr | flags | decode tok/s | x R7 | x baseline | prefill tok/s | wall s | peak WS MB | min avail MB | floor | max pg out/s | max pg in/s | read GB | aborted | tokens == flags-off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dirc2048a-t8 | 8 | SN_XS_DIRECT=1 | 0.1322 | 0.72 |  | 0.368 | 127.5 | 3154 | 4011 | 750 | 0 | 4458 | 36.71 |  | no ref |
| dirc2048b-t8 | 8 | SN_XS_DIRECT=1 | 0.1325 | 0.72 |  | 0.37 | 127.2 | 3151 | 4054 | 750 | 0 | 4503 | 35.75 |  | no ref |

flags-off reference token SHA-256: 
distinct token hashes across completed runs: 1
