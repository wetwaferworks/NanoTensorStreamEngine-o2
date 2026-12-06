# r32 SN_XS_PIN / SN_XS_PFX_WHOLE / SN_XS_DIRECT_PF - TheWorkstation i5-12450H

TheWorkstation i5-12450H (12 logical CPUs; runs pinned to 8 via affinity 0xFF, BelowNormal, hidden). CPU-only: no --gpu-mb, --no-gpu-experts, lane=cpu checked per run. Build: gcc -O2 -std=c99 -ffp-contract=off (), sn-engine-r32.exe = commit 6b45689 + uncommitted r32 tree (Chief's sn_model.c edits kept).

2026-11-30 23:03 ET. 8 threads, --cache-mb 1024, BelowNormal, one flag at a time, each run a fresh (cold) process. Round 7 = 0.183 tok/s. Disk GB per token from the engine counters (SN_XS_IOSTATS).

| run | flags | prompt tok | new | decode tok/s | x R7 | prefill tok/s | disk GB (1e9) / prompt tok | disk GB (1e9) / gen tok | prefill read calls | expert hit % | pinned MB | wall s | peak WS MB | min avail MB | floor | max pg out/s | process read GiB | aborted | tokens == flags-off (same prompt, same n) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| off-std-n4-t8 | off | 35 | 4 | 0.1884 | 1.03 | 0.826 | 0.658 | 3.878 | 69131 | 8.3 | 0 | 65.9 | 2093 | 4013 | 750 | 0 | 34.22 |  | yes |
| pin-std-n4-t8 | SN_XS_PIN=1 | 35 | 4 | 0.2579 | 1.41 | 0.9 | 0.646 | 1.548 | 20576 | 8.3 | 2865.6 | 58.7 | 4968 | 1278 | 750 | 0 | 26.72 |  | yes |
| off-std-n16-t8 | off | 35 | 16 | 0.2403 | 1.31 | 0.823 | 0.658 | 2.889 | 69131 | 13.1 | 0 | 110.9 | 2094 | 3788 | 750 | 0 | 64.43 |  | yes |
| pin-std-n16-t8 | SN_XS_PIN=1 | 35 | 16 | 0.3166 | 1.73 | 0.885 | 0.646 | 1.118 | 20576 | 13.1 | 2865.6 | 94 | 4968 | 1153 | 750 | 0 | 37.44 |  | yes |
| off-long-n4-t8 | off | 295 | 4 | 0.1345 | 0.73 | 1.386 | 0.307 | 5.071 | 229929 | 7.7 | 0 | 244.5 | 2110 | 4173 | 750 | 0 | 103.37 |  | yes |
| whole-long-n4-t8 | SN_XS_PFX_WHOLE=1 | 295 | 4 | 0.1322 | 0.72 | 2.117 | 0.136 | 5.071 | 86655 | 7.7 | 0 | 171.7 | 2126 | 4235 | 750 | 0 | 56.35 |  | yes |
| off-long-n16-t8 | off | 295 | 16 | 0.1528 | 0.83 | 1.371 | 0.307 | 4.442 | 229929 | 12.9 | 0 | 322.8 | 2110 | 4003 | 750 | 39177 | 149.64 |  | yes |
| whole-long-n16-t8 | SN_XS_PFX_WHOLE=1 | 295 | 16 | 0.1517 | 0.83 | 2.13 | 0.136 | 4.442 | 86655 | 12.9 | 0 | 246.3 | 2127 | 3841 | 750 | 0 | 102.09 |  | yes |
| whole-std-n4-t8 | SN_XS_PFX_WHOLE=1 | 35 | 4 | 0.1931 | 1.06 | 0.818 | 0.658 | 3.878 | 69131 | 8.3 | 0 | 65.8 | 2090 | 4412 | 750 | 0 | 33.98 |  | yes |
| dir-std-n4-t8 | SN_XS_DIRECT=1 | 35 | 4 | 0.1303 | 0.71 | 0.37 | 0.658 | 3.878 | 69131 | 8.3 | 0 | 128.5 | 2112 | 6180 | 750 | 0 | 36.98 |  | yes |
| dirpf-std-n4-t8 | SN_XS_DIRECT=1 SN_XS_DIRECT_PF=1 | 35 | 4 | 0.133 | 0.73 | 0.714 | 0.658 | 3.878 | 22891 | 8.3 | 0 | 81.8 | 2146 | 6211 | 750 | 0 | 35.88 |  | yes |
| dir-std-n16-t8 | SN_XS_DIRECT=1 | 35 | 16 | 0.1831 | 1.00 | 0.371 | 0.658 | 2.889 | 69131 | 13.1 | 0 | 183.7 | 2117 | 6191 | 750 | 0 | 65.88 |  | yes |
| dirpf-std-n16-t8 | SN_XS_DIRECT=1 SN_XS_DIRECT_PF=1 | 35 | 16 | 0.1846 | 1.01 | 0.708 | 0.658 | 2.889 | 22891 | 13.1 | 0 | 138.9 | 2148 | 6140 | 750 | 0 | 64.85 |  | yes |
| dir-long-n4-t8 | SN_XS_DIRECT=1 | 295 | 4 | 0.0858 | 0.47 | 0.805 | 0.307 | 5.071 | 229929 | 7.7 | 0 | 416.1 | 2131 | 2150 | 1500 | 0 | 106.46 |  | yes |
| dirpf-long-n4-t8 | SN_XS_DIRECT=1 SN_XS_DIRECT_PF=1 | 295 | 4 | 0.088 | 0.48 | 1.039 | 0.307 | 5.071 | 91209 | 7.7 | 0 | 332.5 | 2163 | 1597 | 1500 | 6750 | 104.55 |  | yes |

flags-off reference, prompt std, 4 new tokens: 06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8
flags-off reference, prompt std, 16 new tokens: 83cbb4102fc099ea709f5c4967c2b1c29b4a09e65fa65f5b572a62d3a3e3f1d5
flags-off reference, prompt long, 4 new tokens: 4fd6d788e3bd929798a0187136f79ab66757724b4b8f1d1de80db1e6f0c6ea33
flags-off reference, prompt long, 16 new tokens: 84844ee04012658e3f6dccf8298679ad77b1e27c57dc25dacb162b4aa8b5a18e
hash mismatches: 0
