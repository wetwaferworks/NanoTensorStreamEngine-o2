# PROBES-AND-ANCHOR

Seven, 2026-12-07, about 2:00 AM ET. Local notes for the DTC battery.
Nothing here was guessed: every expected value is tied to a dated file. Gaps are marked UNVERIFIED.

## Verdict

- The U6 and U8 packs that live on TheWorkstation, and that carry the generation hashes published in the engine README, were converted and pack-validated on 2026-12-05. Those generation hashes (U6 `9756842783d5f7fb`, U8 `d425c0ea47f63b1e`) plus the SHA-256 sums in the recipe are the Dec 5 identity records found on this machine. No `<pack>.birthmark.txt` sidecar and no `nq2_birthmark` tool were found.
- The pack-validation probe actually run on Dec 5 is PCHIE `feedcheck.exe` against each pack and its `.nq2manifest`. Expected output is below. The exact command line was not saved; it is reconstructed from `feedcheck.c` and the logs.
- The first-token 5/5 probe is Elfie's `validate` mode in `nq2_glimmer_infer` / `nq2_glimmer_live` (five fixed prompts, pack vs the engine's own bf16 logits). Expected: 5/5 at U4, U6 and U8, with mean logit cosine 0.996912 / 0.999846 / 0.999987 (Elfie's Dec 6 brief; the README/CHANGELOG round those to 0.9969 / 0.99985 / 0.99999). No raw `validate` run log was found on TheWorkstation. A Dec 5 U4 smoke (`run`, not `validate`) was found.
- Elfie's brief also names "bench children" with different generations (U6 `21f35069053f4c74`, U8 `3a283b42b7ea3a85`). Those packs are not on TheWorkstation. Cortana's first Tensor Pets report said so on Dec 6. Their birthmark files and the exact argv of Elfie's 5/5 run are UNVERIFIED here.
- DTC Lane 1 (CPU table-free, CPU table, CUDA `k_u8dot_*_t`, and the Vulkan `_t` shader) is U8 only: `u8f_ok` / `u8t_ok` require `bits == 8`. U6 and U4 take the fused / `--no-dtc` path. The live engine still forces DTC off when the Vulkan stream driver is the one running (hook not landed in `nq2_glimmer_live.c` as of this write-up).
- `--no-dtc` anchors, pre-change (before Cortana's `-ffp-contract=off` on the CPU flags): prefill `0D8200663606D3F8`, steps `E496442B417193DD`, from the Dec 6 8:06 PM ET CPU bit-identity run. Arguments reconstructed from that run's log plus SPEEDUP-REPORT; the launcher script for the `bitid` set was not found. Post-change CPU hashes are TBD (section 5). The battery reads both from `expected-hashes.ps1` and scores only against the post-change slot once it is filled in.

## 1. U6 and U8 child-pack probes

JD's ruling, 1:29 AM ET via Cortana: "child-pack probes" are the regression checks already run against the validated child packs, the U6 child and the U8 child, both with passing birthmarks from December 5. After any engine change, the same pack validation and first-token agreement probes that proved those children must still pass, unchanged.

### 1.1 Packs on TheWorkstation (converted Dec 5)

These are the 418-tensor Muse Glimmer 30B text-stack packs. Cortana converted them on Saturday, 2026-12-05, 9:40 PM ET, from `D:\models\muse-glimmer-30b-bf16\original`, with Elfie's converter at her defaults (absmax, bits 4/6/8, name `glimmer30b`, 12 threads). The recipe says the SHA-256 and generation hashes equal the ones in Elfie's README (her run, other thread count).

| Width | Pack | File size (bytes) | Generation | SHA-256 |
|---|---|---|---|---|
| U6 | `D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u6.nq2` | 21,325,296,384 | `9756842783d5f7fb` | `42a15113d33614c737e019378cb334fa6885b7c8eaf5c03ff4bb75a8ecaa63f3` |
| U8 | `D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u8.nq2` | 28,288,643,840 | `d425c0ea47f63b1e` | `498446735a3026d3181b225dcfb95ff07e12fdeaa547dba7f191b3aa634b7592` |
| U8 copy | `C:\models-fast\glimmer30b-u8.nq2` | 28,288,643,840 | (same file date and size as the D: pack, 2026-12-05 9:44:57 PM) | used as the bit-identity / battery U8 pack |

Manifests sit next to each pack as `*.nq2manifest`.

Sources (all dated 2026-12-05, evening ET):

- `D:\models\muse-glimmer-30b-nanotensor\glimmer30b.RECIPE.txt` (9:59:10 PM ET) — table, converter command, checks, U4 smoke.
- `D:\models\muse-glimmer-30b-nanotensor\glimmer30b.SHA256SUMS.txt` (9:47:08 PM ET) — SHA-256 of packs and manifests.
- `D:\models\muse-glimmer-30b-nanotensor\glimmer30b.convert.out.txt` (9:44:57 PM ET) — converter generations and rel L2 (U6 0.02851, U8 0.00696).
- `D:\models\muse-glimmer-30b-nanotensor\glimmer30b.command.txt` (9:39:54 PM ET) — converter argv:
  `D:\scratch\ntse-o2-2026-12-05\build\plusone\nq2_uconv_glimmer.exe --ckpt D:\models\muse-glimmer-30b-bf16\original --out-dir D:\models\muse-glimmer-30b-nanotensor --threads 12 --tsv D:\models\muse-glimmer-30b-nanotensor\glimmer30b.report.tsv`
- Engine README section "Glimmer: Muse Glimmer 30B at U4, U6 and U8 (3 December 2026)", and CHANGELOG "2026-12-04: release 0.3.0", same hashes.

The U4 parent pack (`glimmer30b-u4.nq2`, generation `7550de49b19468fc`, SHA-256 `268916f161c8af3938f3381dbf69be25492fa4fd7bb64936200c06de693efa17`) was validated the same night. It is not one of the two "children" JD named, but it is the pack used for the Dec 5 smoke.

### 1.2 Pack validation run on Dec 5 (TheWorkstation)

Tool: `D:\scratch\sync-check-2026-12-05\_build\pchie\feedcheck.exe` (built 9:06:11 PM ET). Source: `D:\scratch\sync-check-2026-12-05\_build\pchie\feedcheck.c` (9:06:01 PM ET). The program takes `argv[1]` = pack path and `argv[2]` = manifest path, streams every tensor, and prints `generation_ok` and `manifest_ok`.

Reconstructed commands (UNVERIFIED as a saved command line; the argv shape is from the source, the paths and expected output from the logs):

```
D:\scratch\sync-check-2026-12-05\_build\pchie\feedcheck.exe D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u6.nq2 D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u6.nq2manifest
D:\scratch\sync-check-2026-12-05\_build\pchie\feedcheck.exe D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u8.nq2 D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u8.nq2manifest
```

Expected stdout, byte-for-byte the log bodies:

```
bits 6 tensors 418 generation 9756842783d5f7fb
streamed 21325251584 bytes, generation_ok=1 manifest_ok=1
```

```
bits 8 tensors 418 generation d425c0ea47f63b1e
streamed 28288599040 bytes, generation_ok=1 manifest_ok=1
```

(The streamed byte counts are 44,800 bytes smaller than the pack files; both widths show the same header/overhead difference.)

Logs:

- `D:\scratch\sync-check-2026-12-05\_logs\pchie-feed-u6.out.txt` (9:57:24 PM ET, 108 bytes). stderr empty.
- `D:\scratch\sync-check-2026-12-05\_logs\pchie-feed-u8.out.txt` (9:58:31 PM ET, 108 bytes). stderr empty.
- U4 the same night: `_logs\pchie-feed-u4.out.txt` (9:56:33 PM ET), generation `7550de49b19468fc`, streamed 14361904128, both ok flags 1.
- Earlier the same evening, `_out\pchie-feed.out.txt` (9:06:43 PM ET) already passed U4; `_out\pchie-feed2.out.txt` (9:07:36 PM ET) passed the older 416-tensor pack `muse-glimmer-30b-u4.nq2` (generation `ba62689fb5112296`).

The RECIPE's other Dec 5 checks: "1 vs 12 threads on the first 12 tensors: identical generations and files." Those subset packs are under `D:\scratch\sync-check-2026-12-05\bolt-pch-ie\1\t1\` and `...\12\t12\`, with matching generations U6 `54cf41da87e0b18b` and U8 `880dea410e3f1e0b` (`t1.out.txt` 9:47:59 PM ET, `t12.out.txt` 9:48:19 PM ET). They are a thread-invariance subset, not the full children.

README/CHANGELOG also say "zero canonical-code violations across all 217,604,608 groups" and "DTC reader spot checks pass 12 of 12." No run log of those two checks was found on TheWorkstation for the Glimmer packs. Tool and argv: UNVERIFIED.

### 1.3 First-token agreement probe

Tool (in tree): `main/tools/nq2_glimmer_infer.c` (Elfie's reference) and `main/tools/nq2_glimmer_live.c` (same `validate` mode, same prompts). Usage from the source header:

```
nq2_glimmer_infer --ckpt DIR validate [--pack4 F] [--pack6 F] [--pack8 F]
```

Switches also accepted: `--ref FILE` (load dumped bf16 logits, skip the bf16 pass), `--dump-ref FILE`, `--threads N` (default 4). The live engine also accepts `--dtc` / `--no-dtc`, `--gpu-stream`, `--gpu-stream-backend auto|cuda|vk`.

The five fixed prompts, from `VAL_PROMPTS` in both files (identical lists):

1. `The capital of France is`
2. `The first person to walk on the moon was`
3. `Water is made of hydrogen and`
4. `In a shocking turn of events, the small town of`
5. `The mitochondria is known as the powerhouse of the`

PASS line: `== U6 first-token agreement: 5/5 ==` and `== U8 first-token agreement: 5/5 ==` (and U4). Per-prompt lines print argmax MATCH/DIFF, top-5 overlap, `logit cos` and rel L2. Mean logit cosine is the mean of the five `logit cos` values.

Expected mean logit cosine:

| Width | CORTANA-BRIEF-2026-12-06.md (2026-12-06 1:29:42 PM ET) | README.md / CHANGELOG.md (section dated Dec 3 / entry dated Dec 4) |
|---|---|---|
| U4 | 0.996912 | 0.9969 |
| U6 | 0.999846 | 0.99985 |
| U8 | 0.999987 | 0.99999 |

The brief numbers are the more precise form of the same report (README rounding). A later engine run should still print `5/5` at each width. Comparing mean cosine to the brief figures within 1e-5 covers both published roundings.

Recommended argv on this machine (the in-tree probe, packs that carry the README generations):

```
nq2_glimmer_live --ckpt D:\models\muse-glimmer-30b-bf16\original --threads 8 --dump-ref <ref.bin> validate
nq2_glimmer_live --ckpt D:\models\muse-glimmer-30b-bf16\original --threads 8 --no-dtc --ref <ref.bin> validate --pack4 D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u4.nq2 --pack6 D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u6.nq2 --pack8 D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u8.nq2
```

Repeat the second line with `--dtc`, with `--gpu-stream --gpu-stream-backend cuda` (and with `--dtc`), and with `--gpu-stream --gpu-stream-backend vk` (and with `--dtc`). `--gpu-stream` only takes U8 matrices (`bits == 8` in the live engine); U6/U4 stay on the CPU path.

Sources for the 5/5 result (no raw log):

- `D:\scratch\ntse-o2-2026-12-05\README.md` line 84 (Glimmer section dated 3 December 2026).
- `D:\scratch\ntse-o2-2026-12-05\CHANGELOG.md` line 15 (2026-12-04 release 0.3.0).
- `D:\scratch\tensorpets-2026-12-06\docs\CORTANA-BRIEF-2026-12-06.md` (Elfie, 2026-12-06): "first token agreement with bf16 at 5 of 5 fixed prompts at U4, U6, and U8, mean logit cosine 0.996912 (U4), 0.999846 (U6), 0.999987 (U8). Its artifacts live in the bench tree nanotensor/glimmer-engine-run." That bench tree is not on TheWorkstation.

Per-prompt argmax ids, per-prompt cosines, thread count, and the exact argv of Elfie's original 5/5 run: UNVERIFIED (no log found).

### 1.4 Dec 5 U4 smoke (not the 5/5 probe, recorded because it was run)

Log: `D:\scratch\sync-check-2026-12-05\_logs\glimmer-smoke.out.txt` (9:54:30 PM ET). Recipe paragraph "Smoke" (9:59:10 PM ET).

Observed: pack `D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u4.nq2`, threads 12, 11 prompt ids `200000 51 157074 24 103973 26 2403 583 650 6961 43`, prefill 37.4 s, generated text `" I am a 30-year-old male, and I have"`.

Reconstructed argv (ckpt and `--gen` not printed in the log; ckpt is the only Glimmer checkpoint on the machine, `--gen 12` matches the recipe's "12 tokens"):

```
D:\scratch\ntse-o2-2026-12-05\build\glimmer\nq2_glimmer_infer.exe --ckpt D:\models\muse-glimmer-30b-bf16\original --pack D:\models\muse-glimmer-30b-nanotensor\glimmer30b-u4.nq2 --threads 12 --gen 12 run "Greetings, colleague. How are you today?"
```

This is a single-prompt `run`, not `validate`, and U4 only. It does not replace the 5/5 probe.

### 1.5 Elfie's named bench children (not on this machine)

`CORTANA-BRIEF-2026-12-06.md` (Elfie, 2026-12-06 1:29:42 PM ET): "the U8 child is the main line, generation `3a283b42b7ea3a85`; the U6 child is the lighter line, generation `21f35069053f4c74`." Also cited in `C:\Users\jdwetwork\GrokBot-Transfer\reports\TensorPets-Live\FIRST-REPORT.md` (Cortana, 2026-12-06 2:15 PM ET): "Elfie's bench children (U8 gen `3a283b42b7ea3a85`, U6 gen `21f35069053f4c74`) are not on the workstation."

A search of D:\models, C:\models-fast, D:\scratch (text trees), and GrokBot-Transfer reports found those two hashes only in those documents. No `.birthmark.txt` sidecar and no `nq2_birthmark` binary or source file name were found. PCHIE notes (`METACOGNATE.md`, `RECOMBINANT.md`) describe a birthmark sidecar format and a tool on the NanoTensor side; they also record a seated fixture child generation `516f44017e246c94`, which is a different pack.

If JD's "U6 child / U8 child" means those bench packs, the probes cannot be re-run here until the packs (and their birthmarks) are copied over. The workstation packs in 1.1 are the ones whose Dec 5 validation logs exist here, and they are the packs whose generation/SHA-256 the README treats as the validated U6/U8 Glimmer packs.

### 1.6 Extras (keep, not a substitute)

PCHIE `test_feed_pack` and `test_u8_seat_guard` remain useful seat/feed suites. They are not the Dec 5 Glimmer child-pack probes. Binary/logs from later builds live under `D:\scratch\pchie-2026-12-06\build-win\` (`test_feed_pack.exe` 2026-12-06 5:13:50 PM ET).

## 2. U6 / U4 coverage for DTC Lane 1 (from source)

Lane 1 is U8 only. U6 and U4 do not take the Lane 1 step; they stay on the fused / `--no-dtc` path.

| Path | Gate | Source |
|---|---|---|
| CPU, table-free Lane 1 | `u8f_ok(bits, cols)` is `bits == 8 && uf_ok(cols)` | `main/tools/u8_dtc_free.h` |
| CPU, table Lane 1 | `u8t_ok(bits, cols)` is `bits == 8 && uf_ok(cols)` | `main/tools/u8_dtc.h` |
| Live engine, `--dtc` | uses the gates above; `--gpu-stream` sweep also requires `mats[0].W->bits == 8` | `main/tools/nq2_glimmer_live.c` (around the `u8f_ok` / `u8t_ok` calls and the `gs_engine_sweep` / `gsv_engine_sweep` guards) |
| CUDA `--gpu-stream` Lane 1 | `k_u8dot_h_t` / `k_u8dot_hv_t`, `gs_set_dtc` | `main/accel/src/glimmer_stream.c` (U8 codes, same as the fused k_u8dot_h kernels) |
| Vulkan `--gpu-stream` Lane 1 | `_t` shader, `gsv_set_dtc` | `main/accel/src/glimmer_stream_vk.c` (present as of local commit `3c458eb`) |

Published sequence note, `research/speedup-2026-12-06/DTC-LANE1-SEQUENCE.md` lines 66-67 (as read 2026-12-07): "Lane 1 covers U8 only; U6 and U4 packs take the fused path."

As of this write-up, `nq2_glimmer_live.c` still contains: if DTC is on and the Vulkan stream driver is the one running, it prints `dtc: off for this run (the Vulkan stream driver has no Lane 1 shader yet ...)` and sets `g_dtc = 0`. So a `--gpu-stream-backend vk --dtc` validate run may be forced back to the fused order until that hook is updated. CPU `--dtc` and CUDA `--gpu-stream --dtc` are the Lane 1 engine builds. Default in the file is still `g_dtc = 0` (the scripts pass the flag explicitly).

## 3. Anchor-run arguments (`--no-dtc` hashes)

Pre-change expected hashes (the build that produced them did not use `-ffp-contract=off` on the CPU flags):

- prefill logits: `0D8200663606D3F8`
- decode steps: `E496442B417193DD`

These are recorded in `expected-hashes.ps1` as `AnchorPrefillPreFpcOff` / `AnchorStepsPreFpcOff`. They are the first 16 hex characters of SHA-256 of `--dump-logits` / `--dump-steps` dump files. After the CPU rebuild, do not score the battery against these; use the post-change slot (section 5).

Origin run (the CPU-only bit-identity run, before any DTC lane):

- Log: `D:\scratch\ntse-o2-2026-12-05\research\speedup-2026-12-06\runs-2026-12-06\bitid\cpu.txt` (2026-12-06 8:06:49 PM ET).
- Dumps: `bitid\cpu.prefill.bin`, `bitid\cpu.steps.bin`, hashed in `bitid\summary.txt` (8:37:08 PM ET): `0D8200663606D3F8 cpu.prefill.bin`, `E496442B417193DD cpu.steps.bin`. Wall time 115 s, exit 0.
- Also reported in `C:\Users\jdwetwork\GrokBot-Transfer\reports\TensorPets-Live\SPEEDUP-REPORT.md` (2026-12-06, measured 7:19-8:37 PM ET), section "Bit-identity": CPU only (`--no-gpu --no-ram`) vs GPU + RAM tiers, G01 prompt ids, 8 tokens, those two hashes, identical.

What `cpu.txt` itself prints (verified):

- pack=`C:\models-fast\glimmer30b-u8.nq2` (bits 8)
- threads=8
- `gpu: off (--no-gpu); every matrix on the C path`
- `ram tier: off`
- fast path: `kernel fused AVX2, reads direct, two in flight per thread`
- prompt ids (39), the G01 list: `200000 200022 15651 200023 4662 583 262 3437 24 24649 39770 9686 26 37081 310 1085 4243 17705 26 200008 200022 1556 200023 51 157074 24 103973 26 2403 583 650 6961 43 200008 200022 140680 328 76976 200023`
- prefill 15.8 s for 39 positions
- generated text `"I am doing well, thank you."`, ids `53 1045 8609 2515 24 20446 650 26` (eos at step 8)

Reconstructed argv (the `bitid` launcher script was not found in the tree; flags not printed in `cpu.txt` are taken from SPEEDUP-REPORT and from the battery's `common.ps1` / `07-regress-no-dtc.ps1`, which pin this run as "fused AVX2, U8, 8 threads, --gen 16, no GPU"):

```
nq2_glimmer_live.exe --ckpt D:\models\muse-glimmer-30b-bf16\original --pack C:\models-fast\glimmer30b-u8.nq2 --threads 8 --gen 16 --no-gpu --no-ram --no-spec --dump-logits <cpu.prefill.bin> --dump-steps <cpu.steps.bin> runids 200000,200022,15651,200023,4662,583,262,3437,24,24649,39770,9686,26,37081,310,1085,4243,17705,26,200008,200022,1556,200023,51,157074,24,103973,26,2403,583,650,6961,43,200008,200022,140680,328,76976,200023
```

UNVERIFIED parts of that reconstruction: `--ckpt` (not printed; this is the only Glimmer checkpoint path used everywhere else), `--gen 16` (eos at step 8; 16 is the value used by later measure scripts and by item 7), `--no-spec` (spec was off by default as of commit `74c90c9`, and SPEEDUP-REPORT treats the G01 greeting check as the no-spec path), `--no-ram` (the log says "ram tier: off"; SPEEDUP-REPORT writes `--no-gpu --no-ram`), dump file flags and the exact exe path/commit. `--dtc` / `--no-dtc` did not exist yet on that run; the fused path is what `--no-dtc` must still reproduce. `--mirror` is not mentioned in `cpu.txt`; do not assume a mirror on the anchor command.

The same two hashes later reappeared on many `--no-dtc` runs (Keyes I/O p1-p3, pin/mirror/chunk sets, Data's 4-thread CPU steps). Those confirm stability; they are not the origin run.

Item 7 compares `--no-gpu --no-dtc --no-spec` against the post-change anchors in `expected-hashes.ps1`. While those are TBD it records the measured hashes and stays PENDING.

## 4. UNVERIFIED gaps

1. Exact saved command lines for Dec 5 `feedcheck` and for the U4 smoke (reconstructed from tool source + logs + recipe; not found as a recorded argv).
2. Raw log of Elfie's `validate` 5/5 run (per-prompt cosines, argmax ids, threads, argv, date). Only the published agreement counts and mean cosines were found. Artifacts were said to live in `nanotensor/glimmer-engine-run` on Elfie's bench, which is not here.
3. Packs and birthmarks for Elfie's named bench children (generations `21f35069053f4c74` / `3a283b42b7ea3a85`): not on TheWorkstation. No `.birthmark.txt` files and no `nq2_birthmark` tool found.
4. Tool, argv, and log for "zero canonical-code violations" and "DTC reader spot checks 12 of 12" on the Glimmer packs.
5. Launcher script and complete argv for the Dec 6 `bitid/cpu` anchor run (reconstructed as in section 3).
6. Whether JD's phrase "birthmarks from December 5" means the generation+SHA-256 records in the recipe, or sidecar birthmarks for the bench children that are not here.

Battery item `02-first-token-5of5.ps1` in this folder now runs the Dec 5 `feedcheck` pack-validation on the U6 and U8 workstation packs, then `validate` 5/5 for `--no-dtc`, `--dtc`, `--gpu-stream` CUDA, and `--gpu-stream` Vulkan (DTC off and on), and still runs `test_feed_pack` and `test_u8_seat_guard` as extras. Dry run unless `-Go` is given.

## 5. `-ffp-contract=off` will move the CPU hashes (2026-12-07)

Tonight Cortana is adding `-ffp-contract=off` to the CPU flags in `research/speedup-2026-12-06/build-live.ps1`. The pre-change `--no-dtc` anchors in section 3 were captured from a build that did not have that flag, so they will not be the right target after the rebuild.

The battery must then match against post-change CPU hashes captured from the new build, with the same argv as the bitid CPU run (section 3). Those values are TBD. Do not guess them.

All expected hashes and probe identities for the battery live in one file, `research/dtc-battery-seven-2026-12-07/expected-hashes.ps1`, dotted in by `common.ps1`:

| Slot | Variables | Status |
|---|---|---|
| Pre-change `--no-dtc` anchors | `AnchorPrefillPreFpcOff`, `AnchorStepsPreFpcOff` | recorded: `0D8200663606D3F8` / `E496442B417193DD` |
| Post-change `--no-dtc` anchors (item 7 scores these) | `AnchorPrefill`, `AnchorSteps` | TBD |
| Pre-change mean logit cosine | `ExpectMeanCosPreFpcOff` | recorded: 0.996912 / 0.999846 / 0.999987 |
| Post-change mean logit cosine (item 2 scores these once filled) | `ExpectMeanCos` | TBD; 5/5 agreement is still required |
| Dec 5 feedcheck identities | `FeedExpect` | recorded; pack bytes, not CPU sums, so they do not move with the compiler flag |

After a `--no-dtc` CPU capture on the new build (item 7 will print MEASURED hashes while the slot is TBD), fill in `AnchorPrefill` and `AnchorSteps` and leave the pre-change lines alone. Recapture mean cosine the same way if it moves. Until the post-change slots are filled, item 7a is PENDING rather than PASS/FAIL, and item 2 records cosine without failing it against the pre-change figures.

As of this write-up, `build-live.ps1` did not yet contain `-ffp-contract=off` (the gcc line was still `-O3 -march=native ...` without it).
