# NTSE roadmap item 1: fidelity methods at low bpw (DRAFT)

Mr Data, 30 November 2026, about 7:30 PM ET. This draft uses **existing results only**. At JD's request, no new CPU runs were started so the machine stays quiet for throughput profiling.

## Provenance
- **Machine:** TheWorkstation i5-12450H, CPU only. No GPU was used.
- **Model:** sigma-3b raw safetensors in scratch (read-only).
- **Source commits** (fidelity source is clean against HEAD; the binaries don't embed a commit, so the mapping is inferred from file times):
  - fid-sigma.exe (SHA-256 e3324f2dd68ce020...) was built 11:52 on 27 Nov from the a446987 source. fid-sigma.c hasn't changed since.
  - fid-quant.exe (88536ab464b8e356...) and fid-distill.exe (61b94eaf315eafbe...) were built 12:21 from the tree committed as **21e33dd** at 12:23 (fid-pq.h fast search, plus 19d45d9's quant/distill).
  - The queue runner is 5214304. nq2-infer-lab-std.exe is 731b8cec6a87d029...
- **Build type:** Release. tools\fidelity\build-fidelity.bat uses -O3 -mavx2 -mfma -ffp-contract=fast -static for the fid tools, and -O2 for nq2-infer-lab-std. The MinGW gcc version was not recorded in build.log.
- **Threads:** every existing result ran at **12 threads**, from queue1 started 27 Nov 12:43 ET and parked 28 Nov 8:19 ET. **No cross-thread hash evidence exists yet for any fidelity result.** That check is pending; see "Pending".
- **Timings:** the historical wall times below were taken at 12 threads on a shared machine. **Working set was not recorded** for them, so they are given for scale only, not as benchmarks.

## 1.1 Top-1 and KL against raw, plus bpw (full eval: 12 sequences, 8064 noised positions, gammas 6 / 1.5 / -1.5)

| run | method | scope bpw | complete bpw | top-1 | top-5 | KL mean | CE quant (raw 4.8810) | logits digest | threads | eval wall (12 thr, WS n/r) |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | reference | 16 | 16 | 1.0000 | 1.0000 | 0.0000 | 4.8810 | b5daa926e05db327 | 12 | 558.6 s |
| w4 | weight-fit PQ d4 K256 (baseline) | 2.1185 | 3.5856 | 0.3114 | 0.3956 | 1.4713 | 6.6263 | d7fcc1af26899a7d | 12 | 1561.3 s |
| a4 | activation-fit d4 | 2.1185 | 3.5856 | 0.4660 | 0.5198 | 0.8098 | 5.8597 | c1c46d36cd35ae07 | 12 | 1203.6 s |
| g4 | act-fit + GPTQ d4 | 2.1185 | 3.5856 | 0.6533 | 0.6836 | 0.3166 | 5.2220 | a1bf0acd757b330b | 12 | 1142.1 s |
| **m1-4** | **method 1**: act + GPTQ + refit 20 + scale refit, d4 | 2.1185 | 3.5856 | **0.6630** | 0.6922 | **0.2987** | 5.1909 | 59824ad31cf0ae97 | 12 | 1201.5 s |
| w8 | weight-fit d8 K256 (baseline) | 1.1185 | 2.6912 | 0.0362 | 0.0763 | 3.7475 | 9.1826 | e867f5ad6ef35510 | 12 | 1124.6 s |
| **m1-8** | **method 1**, d8 | 1.1185 | 2.6912 | **0.3956** | 0.4347 | **1.3695** | 6.4732 | 984f79b5201b929a | 12 | 1307.0 s |

Scope = the 182 layer projections plus the diffusion head (3,428,843,520 weights). Complete bpw counts the 405,208,098 out-of-scope weights at bf16.

**Readings.** At 2.12 bpw, method 1 beats the weight-fit baseline by a wide margin (top-1 0.311 to 0.663, KL 1.47 to 0.30). Most of that gain comes from activation fit plus GPTQ: g4 is already at 0.653 / 0.317. Refit plus scale refit (m1-4 over g4) adds only +0.010 top-1 and -0.018 KL. **That is a small step, and its significance is untested.** At 1.12 bpw no method is usable: m1-8 has top-1 0.396 and KL 1.37.

**Negatives.** Weight-fit alone (w4, w8) and activation fit without GPTQ (a4) are clearly worse. The extra quantize cost of method 1 over g4 is large (m1-4.q 25,231 s vs g4.q 1,782 s, both at 12 threads with no working set recorded) for a small fidelity gain.

## 1.2 Method-2 plan from the per-layer sweep

**Sweep:** each sw-LNN puts only layer NN at the m1-8 state (d8, 1.12 bpw) and keeps every other weight raw, then scores 4 sequences (2688 positions; raw CE on this subset is 5.2414). Coverage is **L00-L19 only**. sw-L20 eval was interrupted at the 28 Nov park, and L21-L25 and the projection-type sweeps (head, q, k, v, o, gate, up, down) never ran.

| rank | layer | mean KL (d8 on this layer only) | top-1 |
|---|---|---|---|
| 1 | L06 | 0.0622 | 0.8508 |
| 2 | L16 | 0.0617 | 0.8635 |
| 3 | L11 | 0.0599 | 0.8404 |
| 4 | L19 | 0.0574 | 0.8504 |
| 5 | L17 | 0.0559 | 0.8378 |
| 6 | L15 | 0.0546 | 0.8404 |
| 7 | L18 | 0.0533 | 0.8426 |
| 8 | L00 | 0.0509 | 0.8531 |
| 9 | L13 | 0.0489 | 0.8608 |
| 10 | L14 | 0.0477 | 0.8456 |
| 11 | L10 | 0.0472 | 0.8553 |
| 12 | L03 | 0.0467 | 0.8545 |
| 13 | L04 | 0.0450 | 0.8605 |
| 14 | L07 | 0.0438 | 0.8516 |
| 15 | L08 | 0.0418 | 0.8415 |
| 16 | L05 | 0.0404 | 0.8705 |
| 17 | L09 | 0.0373 | 0.8657 |
| 18 | L02 | 0.0373 | 0.8545 |
| 19 | L12 | 0.0343 | 0.8716 |
| 20 | L01 | 0.0243 | 0.8914 |

**Plan** (work\m2-plan.txt, built by work\build-m2-plan.py): **L06 and L16 raw; every other layer plus the head keeps the m1-8 state.**

- **Rate,** from the quant reports: one layer at d8 costs 131,006,464 bits (sw-L00.quant.tsv). Plan bits = 3,835,035,648 - 2 x 131,006,464 + 2 x 116,391,936 x 16 = 7,297,564,672. That gives **scope 2.1283 bpw, complete 3.5944 bpw**, against m1-4 at 2.1185 / 3.5856, which is +0.46% on scope. This is the closest matched rate that this "critical raw, rest squeezed" family can reach.
- **Build cost:** no new quantization. It's fid-quant --from-state states\m1-8 --only (all layers except 6 and 16, plus the head), then one full eval.
- **Caveats, stated plainly:**
  1. L20-L25 and the head are unranked. The plan must be rebuilt once those sweeps finish, and the driver does this automatically.
  2. The sensitivity spread is flat: KL ranges from 0.024 (L01) to 0.062 (L06), only 2.6x. The top two are 0.0622 and 0.0617, with L11 at 0.0599, so the choice of L16 over L11 is within 4-sequence noise.
  3. A simple additive estimate predicts this plan will **lose to m1-4** at matched rate. Moving one layer from d8 to d4 costs about 1 bpw on its weights and removes most of its d8 penalty, while d8 to raw costs about 14.9 bpw on its weights. With penalties this uniform, all-d4 (= m1-4) is the better spend.
  
  The plan is worth running as a measured negative, or as a positive surprise if the per-layer interactions are non-additive. **It has not been run.**

## 1.3 Method 5 (distillation of books and scales) on m1-4
**Not run.** It's queued in the driver: fid-distill on states\m1-4 with calib-all.ids and calib-raw.f32, gammas 6,3,0,-3, 8 steps, batch 4, followed by a from-state rebuild and a full eval. There are no prior method-5 results anywhere in runs\.

## 1.4 Lab anchors (75768 raw / 122388 packed)
**Not rechecked tonight.** The raw-anchor run (nq2-infer-lab-std --dir sigma-3b --ids 1 --tokens 1 --steps 1) is queued at 4 threads and at 1 thread. **The packed anchor 122388 is blocked by the standing rule: it needs the shipped Sigma pack opened, and the brief forbids opening the Sigma pack.** It needs JD's explicit OK, or a copy he designates.

On record, unchanged: the precision-gate receipts in docs\precision-gate\runs (A1 packed 122388, A2 raw 75768, 25 Nov). Those were Triforce-engine runs, not the lab engine.

## 1.5 Results at matched bpw (existing data, negatives included)

| rate (scope / complete) | run | top-1 | KL mean | vs m1 at same rate | status |
|---|---|---|---|---|---|
| 2.1185 / 3.5856 | m1-4 | 0.6630 | 0.2987 | reference | measured, 12 thr |
| 2.1185 / 3.5856 | g4 | 0.6533 | 0.3166 | -0.0097 / +0.0179 | measured, 12 thr |
| 2.1185 / 3.5856 | a4 | 0.4660 | 0.8098 | -0.1970 / +0.5111 | measured, negative |
| 2.1185 / 3.5856 | w4 | 0.3114 | 1.4713 | -0.3516 / +1.1726 | measured, negative |
| 2.1283 / 3.5944 | m2-2 (L06, L16 raw) | - | - | predicted worse | **pending CPU** |
| 2.1185 / 3.5856 (+ small book delta) | m5-4 | - | - | - | **pending CPU** |
| ~2.12 (queue2) | m3-4x16, m4-4, m4-4d | - | - | - | **pending CPU** (queue2 never started) |
| 1.1185 / 2.6912 | m1-8 | 0.3956 | 1.3695 | reference | measured, 12 thr |
| 1.1185 / 2.6912 | w8 | 0.0362 | 3.7475 | -0.3594 / +2.3780 | measured, negative |

## Failures and passes
- **Pass:** every finished eval logged a summary and digest, and raw against itself gives top-1 1.0000, KL 0.
- **Failure on record:** the runner logged empty exit codes on 27-28 Nov, so .done stamps were added by hand at the park. The new driver caches the process handle to fix this.
- **Failure on record:** sw-L20.e was interrupted. Its partial output is kept as sw-L20.tsv.partial-2026-11-28-0819.
- **Not yet shown:** hash identity across thread counts. All existing runs used 12 threads.

## Pending: all waits on JD's CPU window
The driver is at work\run-r30.ps1 and **has NOT been launched**. It runs one job at a time at BelowNormal, pinned to cores 0-3, logging wall time, peak working set and OS thread count per job to data\fidelity\runs\r30.log, and it resumes from r30-*.done stamps. Order:
1. Thread-hash check: sw-L20 eval with --max-seqs 1 at 1 and 4 threads, comparing digests.
2. Raw anchor at 4 threads.
3. sw-L20.e, then L21-L25.
4. Rebuild the m2 plan, then the m2-2 build and eval.
5. m1-4 rebuild and eval at 4 threads. The digest must equal 59824ad31cf0ae97 from the 12-thread run, which is the full-size cross-thread check.
6. m5-4 distill, build and eval.
7. Raw anchor at 1 thread.

Not in the driver yet: queue2 (methods 3 and 4) and the projection-type sweeps.
