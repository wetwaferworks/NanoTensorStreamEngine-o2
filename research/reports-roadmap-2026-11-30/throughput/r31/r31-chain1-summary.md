# r31 SN_XS_DIRECT + SN_XS_PREAD - TheWorkstation i5-12450H

2026-11-30 21:05 ET. 4 new tokens, --cache-mb 1024, Round-7 prompt, BelowNormal. Round 7 = 0.183 tok/s. Baseline = mean flags-off 8-thread decode tok/s.

| run | thr | flags | decode tok/s | x R7 | x baseline | prefill tok/s | wall s | peak WS MB | min avail MB | floor | max pg out/s | max pg in/s | read GB | aborted | tokens == flags-off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base-t8-a | 8 | off | 0.1803 | 0.99 | 0.99 | 0.867 | 65.2 | 2090 | 1528 | 750 | 0 | 408920 | 34.84 |  | yes |
| base-t8-b | 8 | off | 0.1833 | 1.00 | 1.01 | 0.871 | 63.9 | 2094 | 1628 | 750 | 0 | 218361 | 35.94 |  | yes |
| base-t1 | 1 | off | 0.0346 | 0.19 | 0.19 | 0.195 | 297.6 | 1966 | 2188 | 750 | 0 | 331221 | 34.63 |  | yes |
| off-t4 | 4 | off | 0.1277 | 0.70 | 0.70 | 0.637 | 88 | 2010 | 1950 | 750 | 0 | 130530 | 35.68 |  | yes |
| dp-t1 | 1 | SN_XS_DIRECT=1 SN_XS_PREAD=1 | 0.0319 | 0.17 | 0.18 | 0.186 | 316.6 | 1972 | 3518 | 750 | 0 | 718 | 37.4 |  | yes |
| dp-t4 | 4 | SN_XS_DIRECT=1 SN_XS_PREAD=1 | 0.0407 | 0.22 | 0.22 | 0.353 | 200.5 | 2027 | 3395 | 1500 | 0 | 64386 | 37.22 |  | yes |
| dp-t8 | 8 | SN_XS_DIRECT=1 SN_XS_PREAD=1 | 0.0411 | 0.22 | 0.23 | 0.367 | 195.6 | 2112 | 4807 | 1500 | 0 | 7896 | 37.44 |  | yes |

flags-off reference token SHA-256: 06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8
distinct token hashes across completed runs: 1
