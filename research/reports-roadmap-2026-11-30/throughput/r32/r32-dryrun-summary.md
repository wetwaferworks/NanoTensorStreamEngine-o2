# r32 SN_XS_PIN / SN_XS_PFX_WHOLE / SN_XS_DIRECT_PF - TheWorkstation i5-12450H

TheWorkstation i5-12450H (12 logical CPUs; runs pinned to 8 via affinity 0xFF, BelowNormal, hidden). CPU-only: no --gpu-mb, --no-gpu-experts, lane=cpu checked per run. Build: gcc -O2 -std=c99 -ffp-contract=off (gcc.exe (Rev7, Built by MSYS2 project) 16.2.0), sn-engine-r32.exe = commit 6b45689 + uncommitted r32 tree (Chief's sn_model.c edits kept).

2026-11-30 22:17 ET. 8 threads, --cache-mb 1024, BelowNormal, one flag at a time, each run a fresh (cold) process. Round 7 = 0.183 tok/s. Disk GB per token from the engine counters (SN_XS_IOSTATS).

| run | flags | prompt tok | new | decode tok/s | x R7 | prefill tok/s | disk GB / prompt tok | disk GB / gen tok | prefill read calls | expert hit % | pinned MB | wall s | peak WS MB | min avail MB | floor | max pg out/s | process read GB | aborted | tokens == flags-off (same prompt, same n) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| off-std-n4-t8 | off | 35 | 4 | 0.1886 | 1.03 | 0.82 | 0.613 | 3.612 | 69131 | 8.3 | 0 | 65.9 | 2094 | 4125 | 750 | 0 | 34.05 |  | yes |

flags-off reference, prompt std, 4 new tokens: 06c81aed58f5ade20a65e930e0e85ab1a084f0e2caabfe2156f457048a0a29b8
hash mismatches: 0
