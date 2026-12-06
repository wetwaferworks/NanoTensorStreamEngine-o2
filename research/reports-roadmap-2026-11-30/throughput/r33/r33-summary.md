# r33 PIN verification - TheWorkstation i5-12450H

TheWorkstation i5-12450H (12 logical CPUs; runs on 8 via affinity 0xFF, BelowNormal, hidden). CPU-only: no --gpu-mb, --no-gpu-experts, lane=cpu checked per run. sn-engine-r32.exe sha256 f532cf256cbb6c83c64b5e7db137e7e0a35731b42795d73959c41963ae8221fd, commit 82d53a3, release build gcc -O2 -std=c99 -ffp-contract=off (gcc.exe (Rev7, Built by MSYS2 project) 16.2.0). OVERLAP and DIRECT off.

2026-12-01 00:37 ET. 8 threads, each run a fresh (cold) process. Round 7 = 0.183 tok/s. Disk GB (1e9) per token from the engine counters (SN_XS_IOSTATS).

| run | flags | cache MB | prompt tok | new | decode tok/s | x R7 | prefill tok/s | disk GB / prompt tok | disk GB / gen tok | expert hit % | pinned MB | wall s | peak WS (resident) MB | min avail MB | floor | max pg out/s | process read GiB | rc | lane | aborted | token sha256 | = flags-off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| off-std-n16-c512-t8 | off | 512 | 35 | 16 | 0.2304 | 1.26 | 0.815 | 0.658 | 2.962 | 7.2 | 0 | 115 | 1575 | 3436 | 750 | 30296 | 64.47 | 0 | cpu |  | 83cbb4102fc099ea709f5c4967c2b1c29b4a09e65fa65f5b572a62d3a3e3f1d5 | yes (r32 off @1024) |
| pin-std-n16-c512-t8 | SN_XS_PIN=1 | 512 | 35 | 16 | 0.2999 | 1.64 | 0.901 | 0.646 | 1.191 | 7.2 | 2865.6 | 98 | 4443 | 997 | 750 | 18047 | 38.58 | 0 | cpu |  | 83cbb4102fc099ea709f5c4967c2b1c29b4a09e65fa65f5b572a62d3a3e3f1d5 | yes (r32 off @1024) |
| pin-std-n16-c512-t8 | SN_XS_PIN=1 | 512 | 35 | 16 | 0.3013 | 1.65 | 0.901 | 0.646 | 1.191 | 7.2 | 2865.6 | 99.2 | 4444 | 1121 | 750 | 33934 | 38.75 | 0 | cpu |  | 83cbb4102fc099ea709f5c4967c2b1c29b4a09e65fa65f5b572a62d3a3e3f1d5 | yes (r32 off @1024) |
| pinwhole-long-n16-c1024-t8 | SN_XS_PFX_WHOLE=1 SN_XS_PIN=1 | 1024 | 295 | 16 | 0.1954 | 1.07 | 2.165 | 0.135 | 1.874 | 12.9 | 2865.6 | 224.9 | 4998 | 1111 | 750 | 50794 | 64.69 | 0 | cpu |  | 84844ee04012658e3f6dccf8298679ad77b1e27c57dc25dacb162b4aa8b5a18e | yes (r32 off @1024) |
| pinwhole-long-n16-c1024-t8 | SN_XS_PFX_WHOLE=1 SN_XS_PIN=1 | 1024 | 295 | 16 | 0.1939 | 1.06 | 2.166 | 0.135 | 1.874 | 12.9 | 2865.6 | 226.2 | 5000 | 1275 | 750 | 0 | 64.99 | 0 | cpu |  | 84844ee04012658e3f6dccf8298679ad77b1e27c57dc25dacb162b4aa8b5a18e | yes (r32 off @1024) |
| off-std-n32-c512-t8 | off | 512 | 35 | 32 | 0.213 | 1.16 | 0.823 | 0.658 | 3.402 | 6.6 | 0 | 130.9 | 1574 | 4583 | 750 | 0 | 75.17 | 0 | cpu |  | abbdad974ebe7f07df16ba593f982272d4d0cf9f761ac7527826151b52f6e588 | yes (r33 off @512) |
| pin-std-n32-c512-t8 | SN_XS_PIN=1 | 512 | 35 | 32 | 0.2695 | 1.47 | 0.896 | 0.646 | 1.425 | 6.6 | 2865.6 | 109.4 | 4442 | 1832 | 750 | 0 | 43.28 | 0 | cpu |  | abbdad974ebe7f07df16ba593f982272d4d0cf9f761ac7527826151b52f6e588 | yes (r33 off @512) |

hash mismatches: 0; chain stopped early: False
Note: the "= flags-off" column was corrected by hand after the run (a $ref/$REF name clash in the summary loop of r33-run.ps1, fixed since; the 1.1 decision used the correct table). The hashes themselves are as printed.
