# r33 PIN verification - TheWorkstation i5-12450H

TheWorkstation i5-12450H (12 logical CPUs; runs on 8 via affinity 0xFF, BelowNormal, hidden). CPU-only: no --gpu-mb, --no-gpu-experts, lane=cpu checked per run. sn-engine-r33b.exe sha256 97d15915afbfa3cecc06a1bca2a55ad5a7dff71c09d172c809f7d9e1477579bb, commit 880c7c1, release build gcc -O2 -std=c99 -ffp-contract=off (gcc.exe (Rev7, Built by MSYS2 project) 16.2.0). OVERLAP and DIRECT off.

2026-12-01 01:02 ET. 8 threads, each run a fresh (cold) process. Round 7 = 0.183 tok/s. Disk GB (1e9) per token from the engine counters (SN_XS_IOSTATS).

| run | flags | cache MB | prompt tok | new | decode tok/s | x R7 | prefill tok/s | disk GB / prompt tok | disk GB / gen tok | expert hit % | pinned MB | wall s | peak WS (resident) MB | min avail MB | floor | max pg out/s | process read GiB | rc | lane | aborted | token sha256 | = flags-off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| def-std-n4-c512-t8 | off | 512 | 35 | 4 | 0.189 | 1.03 | 0.827 | 0.658 | 3.929 | 5 | 0 | 66 | 1574 | 4609 | 750 | 0 | 34.24 | 0 | cpu |  | 06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8 | yes (r32 off @1024) |
| fb-std-n4-c512-t8 | SN_XS_PIN_AVAIL_MB=1 | 512 | 35 | 4 | 0.1908 | 1.04 | 0.833 | 0.658 | 3.929 | 5 | 0 | 66 | 1573 | 4649 | 750 | 0 | 34.81 | 0 | cpu |  | 06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8 | yes (r32 off @1024) |
| pin0-std-n4-c512-t8 | SN_XS_PIN=0 | 512 | 35 | 4 | 0.1911 | 1.04 | 0.833 | 0.658 | 3.929 | 5 | 0 | 65.7 | 1572 | 4662 | 750 | 0 | 34.95 | 0 | cpu |  | 06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8 | yes (r32 off @1024) |
| ovr-std-n4-c512-t8 | SN_XS_PIN_MARGIN_MB=0 | 512 | 35 | 4 | 0.2486 | 1.36 | 0.888 | 0.646 | 1.599 | 5 | 2865.6 | 59 | 4442 | 2075 | 750 | 10888 | 27.04 | 0 | cpu |  | 06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8 | yes (r32 off @1024) |

hash mismatches: 0; chain stopped early: False
