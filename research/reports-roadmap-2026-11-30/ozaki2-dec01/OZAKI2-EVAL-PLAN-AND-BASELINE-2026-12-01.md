# NTSE Ozaki II reconversion: evaluation lane (Mr Data, 1 Dec 2026)

**Status at 2:05 PM ET:** U4 term set at 4 threads is done and matches the 29 Nov hash. A3, the 1-thread term set, U6 and U8 are waiting on Available (now about 4.4 GB; start lines are 5,036 MB and 6,010 MB). A retry driver is rechecking every 5 minutes. The overnight plan and set (a)/(b) packs are not on disk yet.
- **1.1 (baseline) is waiting.** JD has been at TheWorkstation all along: his last input was 1-5 minutes before each check, and the rule is 15 minutes with no input. No battery run has started.
- **The 1.2 plan and all the box-side prep are done.**
- **U8 sizing updated (Cortana, 12:27 PM ET).** U8 now needs Available of at least 3.45 GB (measured working set) + 1 GB headroom + the floor. That is **6,010 MB while JD is active or a game is running**, and **5,242 MB when he's away**. At 12:27 Available was 6.3 GB, so U8 fits, but it waits on the idle gate like U4 and U6.

Lane approved by JD at 12:17 PM ET via Cortana. Paper: Mazumder, Calotoiu and Hoefler, arXiv:2609.37693. Memo sections read: 2.4, 2.6, 3 and 4 (Q1, Q2, Q5).

## 1.1 Baseline results so far (1:58 PM ET, then waiting on memory)

JD cleared the machine at 1:37 PM ET. I added `-IgnoreIdle` so the 15-minute input window is skipped, and I kept the 1.5 GB floor (JD treated as around). U8 still needs Available of 6,010 MB. The driver pauses on a game and aborts at the floor or on Pages Output above 500/s for 5 s. GPU-BUSY is logged, not a pause, so Cortana's GPU quantizer can run on the card. This job stays CPU only.

Two early launches failed in 7 s with `ln_retain: unknown argument Why=;`. PowerShell treats variable names as case-insensitive, so `$B` (the pack-ckpt path) collided with Run1's `$b` (the rung), and `$PF` (the pause file) collided with `$pf` (the preflight object). `--pack-ckpt` became `4` and `--pause-file` became the preflight object, which split into the token `Why=;`. I renamed those variables, syntax-checked the script, and relaunched. The plan files also now start with a required `base` row. No `.done` stamps were written for the failed launches, and those outputs were removed.

### U4 term set at 4 threads — done, hash matches 29 Nov

| item | value |
|---|---|
| Run | u4-term4, started 1:46:23 PM ET, finished 1:58:35 PM ET |
| Machine | TheWorkstation i5-12450H, **CPU only** |
| Reader | `build\plusone-mid\ln_retain_p.exe`, sha256 `7D32DCE3148FF191`, MSYS2 GCC 16.2.0, release-type (no debug sections; exact -O flags not recorded) |
| Scratch HEAD | `f68c690` |
| Pack | `build\retention\upacks\nemo9b-u4.nq2` (read-only), generation `357987fc0ee808ee`, sha256 `bfaa6025...` |
| Threads | `--threads 4`, affinity cores 0-3 (0xF), max 7 OS threads, about 3.24 CPU s / wall s |
| Priority | BelowNormal, hidden, no windows |
| Wall | 733 s (base 356.2 s + u4 368.7 s), paused 0 s (TheWorkstation i5-12450H) |
| Peak working set | 2,450 MB (process PeakWorkingSet64); monitor sample peak 2,191 MB |
| Available | 5,654 MB at start; **minimum 2,126 MB** during the run (above the 1,536 MB floor); Pages Output 0 |
| base | 17/50 first, 16/50 all, NLL 163.6059, hash `2dbb65ab1fdc090b` (matches the standing base hash) |
| u4 | 48/50 first, 47/50 all, NLL 19.1781, wl2 0.12188, hash **`a3c2fb8005897957` — same as the 29 Nov term receipt** |

**Flips vs bf16 (G1 ref, hash `6d76c8f8052da1a5`):** 2, both gains: t46 (all 0→1, NLL 1.207→0.470) and t48 (first and all 0→1, NLL 0.880→0.555). Zero-flip **FAIL**, as expected for U4. A3 flips (the baseline's 8) are not measured yet.

### Remaining 1.1 jobs — waiting on Available

At 1:58 PM, just after the term process exited, Available was 4,521 MB, below the U4/U6 start line of 5,036 MB (3,500 + 1,536) and the U8 line of 6,010 MB. I did not lower those thresholds: an A3 run whose working set approaches 3.45 GB would dip under the 1.5 GB floor if it started at 4.5 GB Available.

A retry driver (`-IgnoreIdle`, no `-Once`) is running and rechecks every 5 minutes. u4-term4 is skipped via its `.done` stamp. At 2:05 PM ET Available was 3,816–4,501 MB, still short. Cortana's `test_gc_pick` (build\gpuconv) ran briefly on the GPU around 2:00 PM and has since exited. No game, no GPU-BUSY marker, gate.ps1 and cpucap.ps1 left running.

Waiting: u4-a3t4, u4-term1, then U6 term4 / A3 / term1, then U8 if Available reaches 6,010 MB.

## Overnight plan and set (a)/(b)

`Desktop\NTSE Ozaki II Conversion Work - Dec 2026\overnight\OVERNIGHT-PLAN.md` is **not on disk**. The Desktop folder still has only this report. I also looked in `D:\scratch\ntse-ozaki2-2026-12-01` (Cortana's conversion scratch: build scripts and `oz_follow` / `oz_hwcheck`; no packs). No files named `o2a_u4`, `o2b_f1`, `o2b_f2`, or a G2 reference pack were present after the term run, so I have not started grading.

When those packs land I will grade them one CPU job at a time, after 1.1 finishes or between its jobs if memory allows: `flips.py`, term set, 139-item battery, hashes at 4 and 1 threads, and perplexity (U4 must stay below 12.33; U4 flips against the baseline's 8). The 29 Nov perplexity recipe, for when I run it, is `--set ppl` on `build\retention\proto\lnu\cap\probe-ppl.tsv` (8 chunks, 3,055 tokens); ppl = exp(NLL/3055). I will not run GSM8K.

## Setup (same for baseline and grading)
- **Machine:** TheWorkstation i5-12450H, **CPU only**. No GPU was used.
- **Reader:** `build\plusone-mid\ln_retain_p.exe`, sha256 `7d32dce3148ff191...`. It's the same exe as the MDTE-9 plus-one eval, built with MSYS2 GCC 16.2.0. It has no debug sections, so it's a release-type build, but the exact -O flags weren't recorded. Its source (`build\retention\proto\lnp\ln_retain_p.c`) is not in git. The reader runs with `--upack` and `--hash`, and its hash is identical at any thread count by design and by the MDTE-9 check.
- **Scratch HEAD:** `84a2039` ("plusone: Ozaki II conversion options for U4/U6/U8", Cortana).
- **Packs, read-only:** `build\retention\upacks\nemo9b-u{4,6,8}.nq2`. Recorded sha256 values:
  - U4 `bfaa6025...`
  - U6 `895c2597...`
  - U8 `f7780b26...`
- **Batteries:**
  - A3: 139 items (quiz, cand, para, multi, pass, calib).
  - Term set: 50 items.
  - Every row is one rung across all five classes (mamba in_proj, mamba out_proj, mlp up_proj, mlp down_proj, attention q/k/v/o).
- **bf16 reference:** the G1 run of 30 Nov, same exe and same probe. A3: 117/110, hash `c5745d4ad8cb7f91`. Term: 47/45, hash `6d76c8f8052da1a5`. Both are identical at 1/4/8/12 threads.
- **Thread plan per rung:** term at 4 threads (CPUs 0-3), A3 at 4 threads (CPUs 0-3), term at 1 thread (CPU 0). The OS thread count is logged to show the setting took effect.

## 1.1 Baseline table

**Fresh runs: none yet. JD is active, so all three rungs wait on the 15-minute idle gate.** The rows below are the *prior* receipts from 29 Nov, made with a different reader build (ln_retain_u, scratch 3c09f670, 8 threads). The new runs must reproduce these hashes; any mismatch will be flagged.

| rung | A3 first/all | A3 hash (29 Nov) | term first/all | term hash (29 Nov) | flips vs bf16 (29 Nov receipts) | fresh run |
|---|---|---|---|---|---|---|
| U4 | 122/116 | 66c10535c8e32a22 | 48/47 | a3c2fb8005897957 | A3 still pending. Term (this run, 4 threads): 2 flips, both gains (t46, t48). Hash **matches**. | term4 **done** 1:58 PM; A3 and term1 waiting on Available |
| U6 | 117/110 | 374f5cc92d4250f8 | 47/45 | 75ffe39f03d30e18 | 0 | **waiting (JD active)** |
| U8 | 117/110 | 715e5e695e2c0ee4 | 47/45 | 1359a883adee89fc | 0 | **waiting (JD active)**; memory need 6,010 MB active / 5,242 MB away, Available 6.3 GB at 12:27 |

**U8 sizing (Cortana, 12:27 PM ET):** the old 9 GB figure is replaced by the measured need. The reader streams packs from disk, and its working set peaked at 3,453 MB in the plus-one eval. Preflight requires Available of at least 3.45 GB + 1 GB headroom + the floor, where the floor is 1.5 GB if JD gave input in the last 15 minutes or a game is running, and 0.75 GB when he's away. During a run, the driver pauses and then aborts at the floor as before.

## 1.2 Grading plan for the reconverted packs
1. **Identical battery, reader and probe**, scored against the same bf16 reference rows. `flips.py` names every flip, against bf16 and against the 1.1 baseline. Self-test: on the G1 data it reproduces the MDTE-9 counts exactly (A3 flips 7/2/9, term 2/1/2), and ref against itself gives 0.
2. **Options-off identity, in two layers:**
   - **Bytes:** `nq2_uconv --recipe absmax` must be byte-identical to the current packs. Check with `--verify-against` and by comparing sha256 to the U4/U6/U8 sums above.
   - **Output:** the battery hash on that pack must equal the 1.1 baseline hash at 4 and 1 threads.
   - Either mismatch stops grading for that rung.
3. **Per rung:** zero-flip verdict (pass only at 0 flips on A3 and term), plus first/all, NLL and hash, all as deltas against the 1.1 baseline and against bf16.
4. **Per tensor class:** class rows in `plan-u<b>-class.txt`. Each puts the rung on one class and keeps the other four at bf16, for both the baseline pack and the reconverted pack, so a delta can be pinned to a class.
   - These run only for rungs that show any flip, either in the baseline or in the reconversion, because each class row costs a full A3 pass.
   - The per-class weight-error gain comes from `nq2_uconv --tsv`.
5. **Per candidate**, following memo Q1 (best-in-pool) and Q5 (occupied lattice): grade separately each single recipe (search, noclip, lattice, neg) and the pool, as the crew builds them. That way each gain is attributed to one relaxation, as in the memo 2.7 ladder.
6. **Thread identity** for every new pack: term set at 1 and 4 threads must give the same hash.
7. **Every result reports:** hash, threads, CPU, commit, build type, and passes and failures. Timings are labelled TheWorkstation i5-12450H, with peak working set beside each one.

### JD's rulings, 12:26 PM ET (relayed by Cortana)
- **Code 0 (neg) is allowed at U4 and U6.**
- **Clipping is avoided.** It is allowed only when necessary and bounded. Any recipe that clips must report how many groups it clipped and its largest clip ratio, per tensor, from `--tsv`.
- **A recipe that passes becomes the default, with an off switch.** The switch must reproduce the absmax identity pack byte for byte, and the identity hash on the battery (plan step 2).

### Tonight's recipe rows
| row | rungs | notes |
|---|---|---|
| absmax (identity) | U4, U6, U8 | must be byte-identical to the current packs, with battery hash = 1.1 baseline |
| search+lattice | U4, U6, U8 | |
| noclip+lattice | U4, U6, U8 | |
| search+lattice+neg | U4, U6 | **CPU only** until GPU code-0 handling is checked |
| U4 repeat at 12 threads | U4 | the absmax U4 pack, term set at 12 threads (CPUs 0-11), only when JD is away; the hash must equal the 4- and 1-thread hashes |
| best-in-pool | per Cortana's pool | absmax is always member 0; report which recipe each tensor took |

**Every recipe row gets** (Cortana's overnight note):
- term set (50) plus A3 (139)
- hashes at 4 and 1 threads
- held-out perplexity: **U4 must stay below 12.33** (29 Nov: bf16 11.664, U4 12.245)
- **U4 flips compared against the baseline's 8** on A3

No GSM8K. A row passes the zero-flip bar only at 0 flips. For U4, which is expected not to reach zero (see the estimate below), the report gives the flip count against 8, the perplexity against 12.33, and each named flip.

### Inputs come from Chief's conversion runs tonight
Chief's conversion runs tonight will produce the absmax identity packs, the `--verify-against` logs and the per-recipe `--tsv` reports. **Nothing has been converted yet.** Grading starts once each pack and its logs arrive. Each pack will be read-only to me.

### Loose lower bound on flips per rung (memo Q2): an ESTIMATE, not a proof
**How it's derived (lb.py):**
- For each item I take the bf16 first-token margin, logp(gold) minus logp(best other), from the reference top-5.
- A rung adds Gaussian noise to that margin, with a scale proportional to the pack's weight rel-L2 (U4 0.12188, U6 0.02783, U8 0.00669).
- The scale is calibrated on one fact only: plain U4 shows 5 first-token flips on A3.
- Flips then follow a Poisson-binomial distribution. Its 5th percentile is the "floor", and P(0) is the chance of a clean battery.
- A reconversion that cuts squared weight error by a fraction g scales the noise by sqrt(1-g).

| rung | g (squared-error cut) | s (nats) | A3 E[flips] | A3 5th pct floor | A3 P(0 flips) | term E[flips] | term 5th pct | term P(0) |
|---|---|---|---|---|---|---|---|---|
| U4 | 0.00 | 1.3501 | 5.00 | 2 | 0.002 | 0.75 | 0 | 0.392 |
| U4 | 0.05 | 1.3159 | 4.91 | 2 | 0.002 | 0.74 | 0 | 0.396 |
| U4 | 0.10 | 1.2808 | 4.82 | 2 | 0.003 | 0.73 | 0 | 0.401 |
| U4 | 0.25 | 1.1692 | 4.51 | 2 | 0.004 | 0.71 | 0 | 0.417 |
| U6 | 0.00 | 0.3083 | 1.45 | 0 | 0.182 | 0.20 | 0 | 0.804 |
| U6 | 0.05 | 0.3005 | 1.42 | 0 | 0.191 | 0.19 | 0 | 0.813 |
| U6 | 0.10 | 0.2925 | 1.38 | 0 | 0.200 | 0.18 | 0 | 0.821 |
| U6 | 0.25 | 0.2670 | 1.25 | 0 | 0.234 | 0.15 | 0 | 0.849 |
| U8 | 0.00 | 0.0741 | 0.18 | 0 | 0.822 | 0.00 | 0 | 1.000 |
| U8 | 0.05 | 0.0722 | 0.17 | 0 | 0.832 | 0.00 | 0 | 1.000 |
| U8 | 0.10 | 0.0703 | 0.16 | 0 | 0.841 | 0.00 | 0 | 1.000 |
| U8 | 0.25 | 0.0642 | 0.13 | 0 | 0.872 | 0.00 | 0 | 1.000 |

**What it says:**
- U4 is very unlikely to reach zero flips on A3 by weight error alone. Even a 25% cut in squared error leaves a 95% floor of 2 first-token flips, and P(0) is below 0.5%.
- The items closest to the edge are r04 (+0.08), p_insect_2, r09, q48 and p_insect_1. These match the observed U4 flips.
- U6 and U8 can plausibly be zero-flip, and they were on 29 Nov.

**Limits:**
- It covers first-token decisions only.
- It assumes independent Gaussian noise.
- It's calibrated on a single count.
- q46 and p_water_1 look like the same prompt counted twice.
- It also over-predicts U6 a little (expected 1.45 flips, observed 0).

**What it's for:** judging whether a measured result sits at its estimated floor. It does not bound any scheme.

## What's on the box
Scratch folder `D:\scratch\ntse-o2-2026-11-27\reports-roadmap-2026-11-30\ozaki2-dec01\`:
- `run-baseline.ps1`: the gated driver. Before every run it checks for 15 minutes with no input, no game (gate.ps1's list, its PAUSE file, and Steam, Epic and Xbox paths), no GPU-BUSY marker in build\expand or build\gpustream, no other lab or Chief process, Available at or above the floor plus need, and Pages Output at or below 500/s.
  - During a run it checks every 5 s. Input, a game or GPU-BUSY pauses the reader through its own pause file (never gate.ps1's), and it resumes only after another 15 minutes idle.
  - If memory or paging trips for 30 s, it stops the read-only reader and ends the chain.
  - It runs at BelowNormal, hidden, with every child waited on. It resumes from .done stamps.
- `ozaki2-gate.ps1`: the checks.
- `plan-u{4,6,8}.txt` and `plan-u{4,6,8}-class.txt`: the battery plans.
- `flips.py`: the grader, plus `selftest\`.
- `lb.py` and `lb-out.md`: the floor estimate.

**Not done:**
- No battery run has started.
- Nothing committed or pushed.
- gate.ps1, cpucap.ps1, the packs, D:\models, .aaa.www.inc and pchie_nanoquant.exe were all left alone.



