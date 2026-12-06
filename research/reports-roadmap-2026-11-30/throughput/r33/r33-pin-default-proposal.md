# Proposal: SN_XS_PIN on by default for lane=cpu, with automatic fallbacks (r33b)

**Decision (Cortana, Dec 1 2026 12:47 AM ET): option 1.** PIN on by default for lane=cpu with a floor-safe default margin of
4,800 MB; auto-off on the GPU lane; SN_XS_PIN=0 is the off flag; SN_XS_PIN_MARGIN_MB stays as the deliberate override for
unattended runs. Built and tested on the box and on TheWorkstation (r33b, commit on scratch/ntse-2026-11-27, local only).

For Cortana to take to JD. Co-worked with Master Chief (his read-only GPU-lane check shaped the GPU rule below; his r30
SN_XS_BIGREAD read path is underneath all of this). Scratch only: branch scratch/ntse-2026-11-27, committed locally, not pushed.
All numbers: TheWorkstation i5-12450H, 8 threads, CPU only (lane=cpu), BelowNormal, release gcc -O2 -std=c99 -ffp-contract=off
(MSYS2 gcc 16.2.0), Dec 1 2026 ET.

## What changes (code)
- **PIN on by default** (=1: the 282 non-expert tensors, 2,865.6 MB on the real pack, held in RAM).
  SN_XS_PIN=0 turns it off; SN_XS_PIN=2 also pins the embedding table.
- **GPU lane: off by default.** When the CUDA lane is planned (--gpu-mb > 0 or --gpu-experts), the non-expert tensors are
  already CUDA-resident (Chief: 273 tensors, 2,830 MB), so PIN would only cost ~2.9 GB of host RAM. The engine logs one line
  (`sn_model: SN_XS_PIN default off: the CUDA lane is planned ... SN_XS_PIN=1 forces pinning`) and runs unpinned.
  An explicit SN_XS_PIN=1 or 2 still pins there.
- **Memory fallback.** At load the engine adds up the exact bytes it would pin and reads Available physical memory
  (GlobalMemoryStatusEx, the same figure as the "Available MBytes" counter). If
  `Available < pin size + RAM expert cache (--cache-mb) + SN_XS_PIN_MARGIN_MB (default 4,800)`
  it runs unpinned and logs one line. 4,800 MB = the 1.5 GB floor + ~1.1 GB engine buffers + up to ~2.2 GB of system file
  cache from buffered pack reads (measured in r33). On the real pack at --cache-mb 512 that means PIN only with about
  8,178 MB Available at load. The memory check also applies to an explicit SN_XS_PIN=1.
- **SN_XS_PIN_MARGIN_MB is the deliberate override, for unattended runs** (nobody on the machine, no game): e.g. 1536 pins
  with ~4.9 GB Available at cache 512, but Available can then dip to about 1.0 GB during a run (seen in r33). 0 removes the check.
- API: `sn_model_pin_plan(reserve_bytes, gpu_lane)` (called by sn-engine before sn_model_open), `sn_pack_pin_size`, `sn_avail_phys`.
  SN_XS_PIN_AVAIL_MB overrides the measured Available (tests only).
- Output is bit-identical in every case (pinned bytes are the same bytes read from disk).
- Files: sn_engine.c, sn_model.c/h, sn_pack.c/h, tests/test_sn_r32.c. Diff against r32 (82d53a3): r33-pin-default.diff (+143 / -17 lines).

## Tests
- r33b, box (Linux): test_sn_r32 **249 checks, 0 failed** with gcc -O2 and with ASan + UBSan + leak checks. 22 r33 cases at
  1/4/8 threads, all hashing the same as flags-off (tiny pack 264f139fc75e08b4): default pins with ample Available; falls back
  at 1 MB; SN_XS_PIN=0/1/2; margin edges at the 4,800 default (pin+4798 falls back, pin+4800 pins, pin+1536 falls back);
  cache counted (cache 100 MB: pin+4900 pins, pin+4898 and pin+4800 fall back); override SN_XS_PIN_MARGIN_MB=1536 (pin+1536
  pins, pin+1534 falls back) and 0; explicit PIN=1 still falls back below the margin; GPU lane planned: default off, PIN=1/2
  pin, PIN=0 off (a flag only; no GPU code runs). test_sn_model 43/0, test_sn_cache 12/0 (also clean under ASan/UBSan);
  test_sn_spec / test_sn_xstream fail exactly as on the r32 base (tiny pack has no MTP head, box has no GPU). MinGW: 0 warnings.
- TheWorkstation (r33b, Dec 1 00:57-01:02 ET, after Chief handed the machine over at 00:53:56): r33\pkgb\r33b-check.ps1.
  test_sn_r33b.exe on the tiny pack **249 checks, 0 failed** (fddb9b00a60168e5 everywhere). Real pack, sn-engine-r33b.exe
  (sha256 97d15915afbfa3cecc06a1bca2a55ad5a7dff71c09d172c809f7d9e1477579bb, MSYS2 gcc 16.2.0 -O2 release), 8 threads, lane=cpu,
  standard prompt, 4 new tokens, --cache-mb 512, every run hash 06c81aed58f5ade2... (= flags-off):

| run | decision logged | decode tok/s | prefill tok/s | disk GB / gen tok | pinned MB | resident MB | Available before -> min MB |
|---|---|---|---|---|---|---|---|
| default (no flags) | fell back: "Available 7681 MB < pin 2865.6 MB + cache 512 MB + margin 4800 MB at load; running unpinned" | 0.1890 | 0.827 | 3.929 | 0 | 1,574 | 7,919 -> 4,609 |
| forced fallback (SN_XS_PIN_AVAIL_MB=1) | fell back: "Available 1 MB < ..." | 0.1908 | 0.833 | 3.929 | 0 | 1,573 | 7,937 -> 4,649 |
| SN_XS_PIN=0 | off (no PIN line) | 0.1911 | 0.833 | 3.929 | 0 | 1,572 | 8,061 -> 4,662 |
| override SN_XS_PIN_MARGIN_MB=0 | pinned: "282 non-expert tensors pinned in RAM, 2865.6 MB (Available at load 7834 MB >= pin + cache 512 MB + margin 0 MB)" | 0.2486 | 0.888 | 1.599 | 2,865.6 | 4,442 | 8,050 -> 2,075 |

  As designed: on a quiet machine with ~7.7-7.9 GB Available the 4,800 MB default falls back (it needs ~8,178 MB at cache 512),
  and the override pins and is 30% faster; all four outputs identical.
- Earlier r33 (margin 1,536, commit 880c7c1) on TheWorkstation: test 204/0; real pack, sn-engine-r33.exe
  (sha256 97b8dab7f2a2979d6d8195a85e9876937c2e9e42d64cf32b737d31e2fd705e54), standard prompt, 4 new tokens, --cache-mb 512,
  all hash 06c81aed58f5ade2...:

| run | what happened | decode tok/s | prefill tok/s | disk GB / gen tok | pinned MB | peak WS MB | Available at load -> min MB |
|---|---|---|---|---|---|---|---|
| default (no flags) | pinned: "Available at load 7913 MB >= pin + cache 512 MB + margin 1536 MB" | 0.2515 | 0.900 | 1.599 | 2,865.6 | 4,441 | 8,157 -> 2,087 |
| forced fallback (SN_XS_PIN_AVAIL_MB=1) | ran unpinned, one log line | 0.1924 | 0.820 | 3.929 | 0 | 1,573 | 8,166 -> 4,868 |
| SN_XS_PIN=0 | unpinned | 0.1951 | 0.838 | 3.929 | 0 | 1,573 | 8,171 -> 4,829 |

## What it buys (r33 verification, same binary family, all hash-identical to flags-off)
- Decode +27 to +31% on every CPU run (0.2304 -> 0.300 at 16 tokens, cache 512; 0.213 -> 0.270 on the 17-token reply;
  0.1528 -> 0.195 on the 295-token prompt stacked with PFX_WHOLE). Decode disk bytes per token -58 to -60%.
- Cost: 2.87 GB of RAM. Peak working set = pin + cache + about 1.1 GB.

## The margin (decided: 4,800 MB)
Buffered pack reads also take Available down: in every r33 run Available fell **1.46 to 2.19 GB more than the engine's own
working set** (system file cache), with or without PIN. Measured on TheWorkstation:
- PIN, cache 512: Available 7,253 / 7,445 MB before the run -> min 997 / 1,121 MB (16 tokens); 8,205 -> 1,832; 8,157 -> 2,087.
- PIN + PFX_WHOLE, cache 1024: 7,569 / 8,194 -> 1,111 / 1,275 MB.
- The first rule (pin + cache + 1,536) would have allowed pinning in all of these and Available still dipped to about 1.0 GB.

So the default is now **pin + cache + 4,800 MB** (about 8.2 GB Available at load with cache 512). Trade-off, accepted: with a
game or other apps open, PIN usually falls back (idle Available was 7.2-8.2 GB tonight); it pins on a quiet machine, and
unattended runs can opt into a smaller margin with SN_XS_PIN_MARGIN_MB. Every path gives the same output.
