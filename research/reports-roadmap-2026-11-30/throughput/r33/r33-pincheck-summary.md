# r33 PIN verification - TheWorkstation i5-12450H

TheWorkstation i5-12450H (12 logical CPUs; runs on 8 via affinity 0xFF, BelowNormal, hidden). CPU-only: no --gpu-mb, --no-gpu-experts, lane=cpu checked per run. sn-engine-r33.exe sha256 97b8dab7f2a2979d6d8195a85e9876937c2e9e42d64cf32b737d31e2fd705e54, commit 82d53a3, release build gcc -O2 -std=c99 -ffp-contract=off (gcc.exe (Rev7, Built by MSYS2 project) 16.2.0). OVERLAP and DIRECT off.

2026-12-01 00:43 ET. 8 threads, each run a fresh (cold) process. Round 7 = 0.183 tok/s. Disk GB (1e9) per token from the engine counters (SN_XS_IOSTATS).

| run | flags | cache MB | prompt tok | new | decode tok/s | x R7 | prefill tok/s | disk GB / prompt tok | disk GB / gen tok | expert hit % | pinned MB | wall s | peak WS (resident) MB | min avail MB | floor | max pg out/s | process read GiB | rc | lane | aborted | token sha256 | = flags-off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| def-std-n4-c512-t8 | off | 512 | 35 | 4 | 0.2515 | 1.37 | 0.9 | 0.646 | 1.599 | 5 | 2865.6 | 61.6 | 4441 | 2087 | 750 | 0 | 26.67 | 0 | cpu |  | 06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8 | yes (r32 off @1024) |
| fb-std-n4-c512-t8 | SN_XS_PIN_AVAIL_MB=1 | 512 | 35 | 4 | 0.1924 | 1.05 | 0.82 | 0.658 | 3.929 | 5 | 0 | 65.4 | 1573 | 4868 | 750 | 0 | 35.56 | 0 | cpu |  | 06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8 | yes (r32 off @1024) |
| pin0-std-n4-c512-t8 | SN_XS_PIN=0 | 512 | 35 | 4 | 0.1951 | 1.07 | 0.838 | 0.658 | 3.929 | 5 | 0 | 64.5 | 1573 | 4829 | 750 | 0 | 34.26 | 0 | cpu |  | 06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8 | yes (r32 off @1024) |

hash mismatches: 0; chain stopped early: False
