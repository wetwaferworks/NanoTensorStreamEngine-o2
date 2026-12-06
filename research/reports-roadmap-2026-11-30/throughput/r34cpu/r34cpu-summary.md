# r34 CPU - PIN forced on (SN_XS_PIN_MARGIN_MB=0), 32 new tokens - TheWorkstation i5-12450H

TheWorkstation i5-12450H (12 logical CPUs; runs on 8 via affinity 0xFF, BelowNormal, hidden). CPU-only: no --gpu-mb, --no-gpu-experts, lane=cpu checked per run. sn-engine-r33b.exe sha256 97d15915afbfa3cecc06a1bca2a55ad5a7dff71c09d172c809f7d9e1477579bb, commit c5721d5, release build gcc -O2 -std=c99 -ffp-contract=off (gcc.exe (Rev7, Built by MSYS2 project) 16.2.0). OVERLAP and DIRECT off.

2026-12-01 06:56 ET. 8 threads, each run a fresh (cold) process. Round 7 = 0.183 tok/s. Disk GB (1e9) per token from the engine counters (SN_XS_IOSTATS).

| run | flags | cache MB | prompt tok | new | decode tok/s | x R7 | prefill tok/s | disk GB / prompt tok | disk GB / gen tok | expert hit % | pinned MB | wall s | peak WS (resident) MB | min avail MB | floor | max pg out/s | process read GiB | rc | lane | aborted | token sha256 | = flags-off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ovr-std-n32-c512-t8-1 | SN_XS_PIN_MARGIN_MB=0 | 512 | 35 | 32 | 0.2693 | 1.47 | 0.883 | 0.646 | 1.425 | 6.6 | 2865.6 | 114 | 4443 | 1114 | 750 | 15697 | 43.43 | 0 | cpu |  | abbdad974ebe7f07df16ba593f982272d4d0cf9f761ac7527826151b52f6e588 | yes (r33 ref) |
| ovr-std-n32-c512-t8-2 | SN_XS_PIN_MARGIN_MB=0 | 512 | 35 | 32 | 0.272 | 1.49 | 0.891 | 0.646 | 1.425 | 6.6 | 2865.6 | 112.3 | 4441 | 1300 | 750 | 0 | 43.35 | 0 | cpu |  | abbdad974ebe7f07df16ba593f982272d4d0cf9f761ac7527826151b52f6e588 | yes (r33 ref) |
| ovr-std-n32-c1024-t8-1 | SN_XS_PIN_MARGIN_MB=0 | 1024 | 35 | 32 | 0.2815 | 1.54 | 0.9 | 0.646 | 1.343 | 12.2 | 2865.6 | 109.3 | 4968 | 1078 | 750 | 0 | 41.91 | 0 | cpu |  | abbdad974ebe7f07df16ba593f982272d4d0cf9f761ac7527826151b52f6e588 | yes (r33 ref) |
| ovr-std-n32-c1024-t8-2 | SN_XS_PIN_MARGIN_MB=0 | 1024 | 35 | 32 | 0.2829 | 1.55 | 0.886 | 0.646 | 1.343 | 12.2 | 2865.6 | 109.7 | 4967 | 1207 | 750 | 33998 | 41.99 | 0 | cpu |  | abbdad974ebe7f07df16ba593f982272d4d0cf9f761ac7527826151b52f6e588 | yes (r33 ref) |

distinct token hashes across 4 runs with output: 1 (abbdad974ebe7f07df16ba593f982272d4d0cf9f761ac7527826151b52f6e588)
hash mismatches: 0; chain stopped early: False
