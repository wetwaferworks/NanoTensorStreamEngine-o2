# Makefile for the plus-one pack tools (pure C), in this folder.
#
# Build:   make            (compiles the tools into ../../../build/plusone/)
# Test:    make check      (builds, then runs u_conv_test, the UDEC battery
#                          (u_dec_test + pk_check + u_dtc_dec on synthetic
#                          UDEC packs), the U12 battery (u12_test + pk_check
#                          + u_dtc_r16 on a synthetic U12 pack), the U12/U16
#                          wide battery (u_wide_test: U16 format, admission
#                          gate, invalid-width refusals, fidelity cross-check
#                          when the fidelity crew's data dir is passed), pk_test, and
#                          the hardening-wave batteries: Crew A's
#                          u_dec_hardening_test, Crew B's u_dtc_v5_test and
#                          u_dtc_r16_pre_test, Crew C's u_cback_test at
#                          canonical and native flags, Crew D's
#                          nt_container_test and nt_layers_test, Crew I's
#                          nt_sfmt2_test, Crew K's nt_sfmt2_exec_test
#                          at canonical and native flags, Crew L's
#                          nt_admission_test, the hostile-input admission
#                          regression suite, Crew O's u_aligned_test
#                          at canonical and native flags, Crew Q's
#                          u_uscale_test (the uniform binary32 scale
#                          format, sfmt 2), and Crew R's
#                          nt_repr_policy_test at canonical and native
#                          flags (the representation policy prototype,
#                          composed onto this branch from
#                          research-r-repr-policy with its conversion
#                          preset recalibrated to full-call scope by
#                          Crew A1 under Disposition A1, 2026-12-11))
# Clean:   make clean      (removes ../../../build/plusone/)
# Preview: make -n         (prints every command without running any)
#
# What this build does, in full: it runs the C compiler on the .c files
# listed below and links the tools. Nothing else. It does not download
# anything, open the network, install anything, write outside
# ../../../build/plusone/, or run the programs it builds (running the tests
# is the separate, explicit "check" target). Every command make runs is
# echoed to the terminal as it runs. See BUILDING.md.

CC       ?= cc
ROOT     := ../../..
OUT      := $(ROOT)/build/plusone
LN       := $(ROOT)/main/littlenemo/src
OBJ      := $(OUT)/obj

FLAGS    := -O2 -std=gnu11 -ffp-contract=off -Wall -Wextra -Wno-misleading-indentation -Wno-format-truncation -D_FILE_OFFSET_BITS=64
ENGFLAGS := -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64

# AVX2 for the SIMD engine file on x86_64 only, as in the old script.
UNAME_M  := $(shell uname -m)
ifneq ($(filter x86_64 amd64,$(UNAME_M)),)
SIMD     := -mavx2
else
SIMD     :=
endif

# Little Nemo engine objects the pack tools link against, in the same
# order the old build-plusone.sh used.
LIB      := $(OBJ)/forward.o $(OBJ)/nn_u8.o $(OBJ)/attn.o $(OBJ)/mamba.o $(OBJ)/nn.o $(OBJ)/nn_simd.o \
            $(OBJ)/loader.o $(OBJ)/json.o $(OBJ)/pool.o $(OBJ)/tokenizer.o

TOOLS    := $(OUT)/nq2_plusone $(OUT)/pk_diag $(OUT)/nq2_uconv $(OUT)/nq2_uconv_glimmer $(OUT)/pk_mconv \
            $(OUT)/pk_dtc $(OUT)/pk_mk $(OUT)/pk_check $(OUT)/u_dtc_sgn $(OUT)/mk_u \
            $(OUT)/u_conv_test $(OUT)/u_io_test $(OUT)/u_crt_audit $(OUT)/u_kmax $(OUT)/pk_test \
            $(OUT)/nq2_udec_conv $(OUT)/u_dtc_dec $(OUT)/u_dec_test $(OUT)/u_dtc_r16 $(OUT)/u12_test \
            $(OUT)/u_dec_hardening_test $(OUT)/u_scale_ceil_experiment \
            $(OUT)/nt_container_test $(OUT)/nt_layers_test $(OUT)/nt_scale_experiment \
            $(OUT)/u_dtc_v5_test $(OUT)/u_dtc_r16_pre_test $(OUT)/u_cback_test $(OUT)/u_cback_test_native \
            $(OUT)/nt_exec_test $(OUT)/nt_exec_pre_test $(OUT)/nt_sfmt2_test \
            $(OUT)/nt_sfmt2_exec_test $(OUT)/nt_sfmt2_exec_test_native $(OUT)/nt_admission_test \
            $(OUT)/u_aligned_test $(OUT)/u_aligned_test_native $(OUT)/u_aligned_bench \
            $(OUT)/nt_repr_policy_test $(OUT)/nt_repr_policy_test_native $(OUT)/nt_repr_eval \
            $(OUT)/u_admit_test $(OUT)/u_admit_test_native \
            $(OUT)/nq2_glimmer_infer $(OUT)/nq2_glimmer_live $(OUT)/pk_mixstat \
            $(OUT)/u_wide_test $(OUT)/u_uscale_test \
            $(OUT)/nq2_pack_write $(OUT)/u_write_test $(OUT)/nt_tier1_gen
all: $(TOOLS)
	@echo "built the plus-one tools, u_dtc_sgn, mk_u, pk_test, pk_mconv, the Ozaki II conversion tools (nq2_uconv, nq2_uconv_glimmer), the UDEC tools (nq2_udec_conv, u_dtc_dec, u_dec_test) and the U12 tools (u_dtc_r16, u12_test) in $(OUT)"

$(OBJ):
	mkdir -p $(OBJ)

$(OBJ)/%.o: $(LN)/%.c $(wildcard $(LN)/*.h) | $(OBJ)
	$(CC) $(ENGFLAGS) -c -o $@ $<

$(OBJ)/nn_simd.o: $(LN)/nn_simd.c $(wildcard $(LN)/*.h) | $(OBJ)
	$(CC) -O2 -std=c99 $(SIMD) -D_POSIX_C_SOURCE=200809L -c -o $@ $<

# Header prerequisites (Final Composition, Performance Review Spec section 1):
# every tool rule names the headers its translation unit includes, directly
# or transitively, so an incremental make rebuilds exactly what a header
# change touches. The Second Integration pass traced a phantom sfmt 2
# refusal to a stale pk_check binary built before a header merge; the
# original tool rules listed only the .c. The engine objects take the
# broader $(wildcard $(LN)/*.h): any engine header change rebuilds them.
# Formal release gates still run from clean builds regardless.
$(OUT)/nq2_plusone: nq2_plusone.c pk1.h pk_thr.h $(LN)/forward.h $(LN)/pool.h $(LN)/nn_u8.h $(LN)/mamba.h $(LN)/loader.h $(LN)/attn.h $(LIB)
	$(CC) $(FLAGS) -I$(LN) -o $@ nq2_plusone.c $(LIB) -lm -pthread

$(OUT)/pk_diag: pk_diag.c pk1.h $(LN)/loader.h $(LIB)
	$(CC) $(FLAGS) -I$(LN) -o $@ pk_diag.c $(LIB) -lm -pthread

$(OUT)/nq2_uconv: nq2_uconv.c pk_thr.h u_conv.h u_pack.h $(LN)/forward.h $(LN)/pool.h $(LN)/nn_u8.h $(LN)/mamba.h $(LN)/loader.h $(LN)/attn.h $(LIB)
	$(CC) $(FLAGS) -I$(LN) -o $@ nq2_uconv.c $(LIB) -lm -pthread

$(OUT)/nq2_uconv_glimmer: nq2_uconv_glimmer.c pk_thr.h u_conv.h u_pack.h $(LN)/loader.h $(LIB)
	$(CC) $(FLAGS) -I$(LN) -o $@ nq2_uconv_glimmer.c $(LIB) -lm -pthread

$(OUT)/pk_mconv: o2mid/pk_mconv.c pk1.h pk_thr.h $(LN)/forward.h $(LN)/pool.h $(LN)/nn_u8.h $(LN)/mamba.h $(LN)/loader.h $(LN)/attn.h $(LIB)
	$(CC) $(FLAGS) -I. -I$(LN) -o $@ o2mid/pk_mconv.c $(LIB) -lm -pthread

$(OUT)/pk_dtc: pk_dtc.c pk1.h pk_thr.h
	$(CC) $(FLAGS) -o $@ pk_dtc.c -lm -pthread

$(OUT)/pk_mk: pk_mk.c pk1.h
	$(CC) $(FLAGS) -o $@ pk_mk.c -lm -pthread

$(OUT)/pk_check: pk_check.c pk1.h u_dec.h u_pack.h
	$(CC) $(FLAGS) -o $@ pk_check.c -lm -pthread

$(OUT)/u_dtc_sgn: u_dtc_sgn.c u_pack.h pk_thr.h
	$(CC) $(FLAGS) -o $@ u_dtc_sgn.c -lm -pthread

$(OUT)/mk_u: mk_u.c u_pack.h
	$(CC) $(FLAGS) -o $@ mk_u.c -lm -pthread

$(OUT)/u_conv_test: u_conv_test.c u_conv.h u_crt.h u_pack.h pk_thr.h
	$(CC) $(FLAGS) -o $@ u_conv_test.c -lm -pthread

$(OUT)/u_io_test: u_io_test.c u_crt.h u_pack.h
	$(CC) $(FLAGS) -o $@ u_io_test.c -lm -pthread

$(OUT)/u_crt_audit: u_crt_audit.c u_crt.h u_pack.h
	$(CC) $(FLAGS) -o $@ u_crt_audit.c -lm -pthread

$(OUT)/u_kmax: u_kmax.c
	$(CC) $(FLAGS) -o $@ u_kmax.c -lm -pthread

$(OUT)/pk_test: pk_test.c pk1.h pk_thr.h u_pack.h
	$(CC) $(FLAGS) -DPK_WITH_UPACK -o $@ pk_test.c -lm -pthread

$(OUT)/nq2_udec_conv: nq2_udec_conv.c u_dec.h u_pack.h pk_thr.h $(LN)/forward.h $(LN)/pool.h $(LN)/nn_u8.h $(LN)/mamba.h $(LN)/loader.h $(LN)/attn.h $(LIB)
	$(CC) $(FLAGS) -I$(LN) -o $@ nq2_udec_conv.c $(LIB) -lm -pthread

$(OUT)/u_dtc_dec: u_dtc_dec.c u_dec.h u_pack.h pk_thr.h
	$(CC) $(FLAGS) -o $@ u_dtc_dec.c -lm -pthread

$(OUT)/u_dec_test: u_dec_test.c u_dec.h u_pack.h
	$(CC) $(FLAGS) -o $@ u_dec_test.c -lm -pthread

$(OUT)/u_dtc_r16: u_dtc_r16.c u_pack.h pk_thr.h
	$(CC) $(FLAGS) -o $@ u_dtc_r16.c -lm -pthread

$(OUT)/u12_test: u12_test.c u_dec.h u_pack.h
	$(CC) $(FLAGS) -o $@ u12_test.c -lm -pthread

# Crew M battery (2026-12-10): the U16 uniform format and the U12 stack's
# container / admission / fidelity verification. The second argument is the
# fidelity crew's data dir (Qwen3 bf16 extracts); the cross-check section
# skips when the extracts are absent, as on a clean clone.
$(OUT)/u_wide_test: u_wide_test.c nt_pack_verify.h u_pack.h u_dec.h
	$(CC) $(FLAGS) -o $@ u_wide_test.c -lm -pthread

# Crew Q battery (Post-Integration Directive section 1): the uniform
# binary32 scale format (sfmt 2) - container discipline and admission at
# both widths, the matched-fidelity reproduction of Crew P's published
# figures through the production implementation, requantization
# convergence, the scale classes, and fixed-point execution
# compatibility (u_ufixp.h). The second argument is the fidelity crew's
# data dir, as for u_wide_test; the Qwen3 section skips when absent.
$(OUT)/u_uscale_test: u_uscale_test.c nt_pack_verify.h u_pack.h u_dec.h u_ufixp.h u_cback.h u_x12.h
	$(CC) $(FLAGS) -o $@ u_uscale_test.c -lm -pthread

$(OUT)/u_dec_hardening_test: u_dec_hardening_test.c u_dec.h u_dec_checked.h u_dec_telemetry.h u_pack.h
	$(CC) $(FLAGS) -o $@ u_dec_hardening_test.c -lm

$(OUT)/u_scale_ceil_experiment: u_scale_ceil_experiment.c u_dec.h u_dec_telemetry.h u_dec_checked.h u_pack.h
	$(CC) $(FLAGS) -o $@ u_scale_ceil_experiment.c -lm

# Crew D architecture work (hardening directive sections 5.3, 6.3, 12-14):
# header-only modules (nt_pack_verify.h, nt_layers.h, nt_policy.h,
# nt_memacct.h) exercised by two batteries; the scale experiment is an
# investigation program that reads the fidelity crew's tensor extracts, so
# it is built here but run manually, not in check.
$(OUT)/nt_container_test: nt_container_test.c nt_pack_verify.h u_pack.h u_dec.h
	$(CC) $(FLAGS) -o $@ nt_container_test.c -lm -pthread

$(OUT)/nt_layers_test: nt_layers_test.c nt_layers.h nt_policy.h nt_memacct.h u_pack.h u_dec.h
	$(CC) $(FLAGS) -o $@ nt_layers_test.c -lm -pthread

$(OUT)/nt_scale_experiment: nt_scale_experiment.c u_pack.h
	$(CC) $(FLAGS) -o $@ nt_scale_experiment.c -lm -pthread

# Crew B batteries (hardening directive section 7/8): the V5 bit-identity
# battery and the radix-16 PRE battery; each includes its lane source.
$(OUT)/u_dtc_v5_test: u_dtc_v5_test.c u_dtc_dec.c u_dec.h u_pack.h
	$(CC) $(FLAGS) -o $@ u_dtc_v5_test.c -lm -pthread

$(OUT)/u_dtc_r16_pre_test: u_dtc_r16_pre_test.c u_dtc_r16.c u_dec.h u_pack.h
	$(CC) $(FLAGS) -o $@ u_dtc_r16_pre_test.c -lm -pthread

# Crew C battery (hardening directive sections 10/11): the conventional
# backends and UDEC12 unpackers. Built twice, as Crew C ran it: canonical
# FLAGS (211 checks) and native flags (295 checks; the SIMD-only checks
# compile in only when the target ISA provides them).
$(OUT)/u_cback_test: u_cback_test.c u_cback.h u_x12.h u_dec.h u_pack.h
	$(CC) $(FLAGS) -o $@ u_cback_test.c -lm -pthread

$(OUT)/u_cback_test_native: u_cback_test.c u_cback.h u_x12.h u_dec.h u_pack.h
	$(CC) -O3 -march=native -std=gnu11 -o $@ u_cback_test.c -lm -pthread

# Crew H policy battery (Integration and Verification Directive section 3):
# the production execution policy (nt_exec.h) - selection determinism, the
# envelope fallback ladder, pinning, strict mode, and the end-to-end smoke.
# Each battery drives the tool-resident factored lanes through their own
# translation units (u_dtc_dec.c / u_dtc_r16.c included with main renamed),
# the route Crew B's batteries established. The pack smoke inside
# nt_exec_test takes the Qwen3-1.7B UDEC8 pack path as an argument and
# skips (does not fail) when the pack is absent, as on a clean clone.
$(OUT)/nt_exec_test: nt_exec_test.c nt_exec.h nt_layers.h u_cback.h u_x12.h u_dtc_dec.c u_dec.h u_pack.h pk_thr.h
	$(CC) $(FLAGS) -o $@ nt_exec_test.c -lm -pthread

$(OUT)/nt_exec_pre_test: nt_exec_pre_test.c nt_exec.h nt_layers.h u_cback.h u_x12.h u_dtc_r16.c u_dec.h u_pack.h pk_thr.h
	$(CC) $(FLAGS) -o $@ nt_exec_pre_test.c -lm -pthread

# Crew I battery (Integration and Verification Directive section 4): the
# binary32 scale format (sfmt 2) validation — four fidelity classes,
# copy-cycle idempotence, container round-trip, storage accounting.
$(OUT)/nt_sfmt2_test: nt_sfmt2_test.c nt_pack_verify.h u_dec.h u_dec_checked.h u_dec_telemetry.h u_pack.h
	$(CC) $(FLAGS) -o $@ nt_sfmt2_test.c -lm -pthread

# Crew K battery (Second Integration Directive section 3): sfmt 2 execution
# integration - every production lane wired to the format-aware read
# (ud_read_tensor_f32), identical-grid bit-identity between the binary16 and
# binary32 interfaces, the extreme-scale no-silent-narrowing proof, named
# refusals, hostile regressions, and real-pack execution. Built twice like
# Crew C's battery: canonical FLAGS and native flags (the AVX-512 dispatch
# checks compile in only when the target ISA provides them; the native rule
# keeps -ffp-contract=off so the bit-identity axes compare like with like).
# The real-pack section takes the Qwen3-1.7B UDEC8 pack path as an argument
# and skips (does not fail) when the pack is absent, as on a clean clone.
$(OUT)/nt_sfmt2_exec_test: nt_sfmt2_exec_test.c nt_exec.h nt_layers.h u_cback.h u_x12.h u_dtc_dec.c u_dec.h u_pack.h pk_thr.h nt_pack_verify.h
	$(CC) $(FLAGS) -o $@ nt_sfmt2_exec_test.c -lm -pthread

$(OUT)/nt_sfmt2_exec_test_native: nt_sfmt2_exec_test.c nt_exec.h nt_layers.h u_cback.h u_x12.h u_dtc_dec.c u_dec.h u_pack.h pk_thr.h nt_pack_verify.h
	$(CC) -O3 -march=native -std=gnu11 -ffp-contract=off -o $@ nt_sfmt2_exec_test.c -lm -pthread

# Crew L battery (Second Integration Directive section 4): the hostile-input
# admission regression suite of ADMISSION-AUDIT-2026-12-10.md — Crew G's
# demonstrations D1-D11 as permanent cases with valid-control twins, the
# boundary/token proofs in-process (it links the Little Nemo engine objects
# for the production nn_u8 reader), and the minting-order proofs. It drives
# the production tools from TOOLSDIR, including the two Glimmer tools below,
# which this Makefile builds into OUT for the purpose (their own build
# script, main/tools/build-glimmer-live.sh, remains the release route).
$(OUT)/nt_admission_test: nt_admission_test.c u_dec.h u_dec_checked.h u_pack.h pk1.h nt_pack_verify.h $(LIB)
	$(CC) $(FLAGS) -I$(LN) -o $@ nt_admission_test.c $(LIB) -lm -pthread

# Crew O battery (Release Candidate Directive section 2): the persistent
# aligned-count representation - conversion exactness against the per-code
# reference at every width and scale format, GEMV bit-identity against the
# packed fixed-point lane by memcmp, accounting and digest-seal proofs,
# structural refusals at use, explicit representation selection, and the
# pack-level converter's admission cases with hostile twins. Built twice
# like Crew C's battery (canonical and native flags). u_aligned_bench is
# the production performance smoke: built here, run manually, not in check.
$(OUT)/u_aligned_test: u_aligned_test.c u_aligned.h u_cback.h u_x12.h u_dec.h u_pack.h
	$(CC) $(FLAGS) -o $@ u_aligned_test.c -lm -pthread

$(OUT)/u_aligned_test_native: u_aligned_test.c u_aligned.h u_cback.h u_x12.h u_dec.h u_pack.h
	$(CC) -O3 -march=native -std=gnu11 -ffp-contract=off -o $@ u_aligned_test.c -lm -pthread

$(OUT)/u_aligned_bench: u_aligned_bench.c u_aligned.h u_cback.h u_x12.h u_dec.h u_pack.h
	$(CC) $(FLAGS) -o $@ u_aligned_bench.c -lm -pthread

# Crew R research (Post-Integration Directive section 2), composed onto
# this branch from research-r-repr-policy by Crew A1 (2026-12-11): the
# representation policy prototype - selection determinism, pin
# absoluteness, named refusals, decision print, and byte accounting
# against the production converter. Built twice like Crew C's battery
# (canonical and native flags) and run in check. nt_repr_eval is the
# evaluation harness: built here, run manually, not in check (it times
# lanes and compares the policy against an oracle over the grid).
$(OUT)/nt_repr_policy_test: nt_repr_policy_test.c nt_repr_policy.h u_aligned.h u_cback.h u_x12.h u_dec.h u_pack.h
	$(CC) $(FLAGS) -o $@ nt_repr_policy_test.c -lm -pthread

$(OUT)/nt_repr_policy_test_native: nt_repr_policy_test.c nt_repr_policy.h u_aligned.h u_cback.h u_x12.h u_dec.h u_pack.h
	$(CC) -O3 -march=native -std=gnu11 -ffp-contract=off -o $@ nt_repr_policy_test.c -lm -pthread

$(OUT)/nt_repr_eval: nt_repr_eval.c nt_repr_policy.h u_aligned.h u_cback.h u_x12.h u_dec.h u_pack.h
	$(CC) -O3 -march=native -std=gnu11 -ffp-contract=off -o $@ nt_repr_eval.c -lm -pthread
# Crew A2 battery (Morning Technical Disposition items A3/A4): the
# admit-once verified-pack handle and batch conversion - admit-once
# proven by admission call counting, batch output byte-identical to
# the per-tensor paths, handle seal / forgery / freshness refusals,
# modification-after-verification refused by name. Built twice like
# Crew O's battery (canonical and native flags).
$(OUT)/u_admit_test: u_admit_test.c u_aligned.h u_cback.h u_x12.h u_dec.h u_pack.h
	$(CC) $(FLAGS) -o $@ u_admit_test.c -lm -pthread

$(OUT)/u_admit_test_native: u_admit_test.c u_aligned.h u_cback.h u_x12.h u_dec.h u_pack.h
	$(CC) -O3 -march=native -std=gnu11 -ffp-contract=off -o $@ u_admit_test.c -lm -pthread
# Crew A3 (Disposition A6, 2026-12-11): the production pack writer and the
# bounded Tier 1 generation instrument.
$(OUT)/nq2_pack_write: nq2_pack_write.c u_write.h u_pack.h u_dec.h
	$(CC) $(FLAGS) -o $@ nq2_pack_write.c -lm -pthread

$(OUT)/u_write_test: u_write_test.c u_write.h u_pack.h u_dec.h
	$(CC) $(FLAGS) -o $@ u_write_test.c -lm -pthread

$(OUT)/nt_tier1_gen: nt_tier1_gen.c u_pack.h u_dec.h nt_layers.h
	$(CC) $(FLAGS) -o $@ nt_tier1_gen.c -lm -pthread

$(OUT)/nq2_glimmer_infer: ../nq2_glimmer_infer.c ../glimmer_tok.h u_dec.h u_pack.h
	$(CC) $(FLAGS) -I.. -I../../accel/src -o $@ ../nq2_glimmer_infer.c -lm -pthread -ldl

$(OUT)/nq2_glimmer_live: ../nq2_glimmer_live.c ../../accel/src/glimmer_resident.c ../../accel/src/glimmer_resident.h ../../accel/src/glimmer_stream.h ../../accel/src/glimmer_stream_vk.h ../glimmer_tok.h ../glimmer_reader.h ../win_pread.h ../ntse_prefix.h ../ntse_speed.h ../u8_direct.h ../u8_dtc.h ../u8_dtc_free.h u_fused.h u_pack.h
	$(CC) $(FLAGS) -I.. -I../../accel/src -o $@ ../nq2_glimmer_live.c ../../accel/src/glimmer_resident.c -lm -pthread -ldl

# pk_mixstat was built by hand in Crew G's audit (it has no rule above);
# the Crew L battery drives it, so it is built here like the other
# engine-linked tools.
$(OUT)/pk_mixstat: pk_mixstat.c pk1.h u_pack.h pk_thr.h $(LIB)
	$(CC) $(FLAGS) -I$(LN) -o $@ pk_mixstat.c $(LIB) -lm -pthread

# The tests are run only here, never as part of the build itself.
# pk_test writes small synthetic packs into the work dir given to it and
# removes them itself; the dir is created and removed around it.
check: all
	$(OUT)/u_conv_test
	mkdir -p $(OUT)/check-tmp
	$(OUT)/u_dec_test no-weights $(OUT)/check-tmp/udec-test
	$(OUT)/pk_check $(OUT)/check-tmp/udec-test.udec12.nq2 $(OUT)/check-tmp/udec-test.udec16.nq2
	$(OUT)/u_dtc_dec --pack $(OUT)/check-tmp/udec-test.udec12.nq2
	$(OUT)/u_dtc_dec --pack $(OUT)/check-tmp/udec-test.udec16.nq2
	$(OUT)/u12_test $(OUT)/check-tmp/u12-test
	$(OUT)/pk_check $(OUT)/check-tmp/u12-test.u12.nq2
	$(OUT)/u_dtc_r16 --pack $(OUT)/check-tmp/u12-test.u12.nq2
	$(OUT)/u_wide_test $(OUT)/check-tmp/uwide-test ../../../../../udec-validation-2026-12-10/fidelity/data
	$(OUT)/pk_check $(OUT)/check-tmp/uwide-test.u12.nq2 $(OUT)/check-tmp/uwide-test.u16.nq2
	$(OUT)/u_uscale_test $(OUT)/check-tmp/uscale-test ../../../../../udec-validation-2026-12-10/fidelity/data
	mkdir -p $(OUT)/check-tmp/uwrite
	$(OUT)/u_write_test $(OUT)/check-tmp/uwrite
	rm -rf $(OUT)/check-tmp/uwrite
	$(OUT)/pk_test $(OUT)/check-tmp
	$(OUT)/u_dec_hardening_test
	$(OUT)/u_dtc_v5_test
	$(OUT)/u_dtc_r16_pre_test
	$(OUT)/u_cback_test
	$(OUT)/u_cback_test_native
	$(OUT)/nt_exec_test ../../../../../qwen3-web/qwen3-1.7b-udec8.nq2
	$(OUT)/nt_exec_pre_test
	$(OUT)/nt_sfmt2_exec_test $(OUT)/check-tmp ../../../../../qwen3-web/qwen3-1.7b-udec8.nq2
	$(OUT)/nt_sfmt2_exec_test_native $(OUT)/check-tmp ../../../../../qwen3-web/qwen3-1.7b-udec8.nq2
	$(OUT)/u_aligned_test $(OUT)/check-tmp
	$(OUT)/u_aligned_test_native $(OUT)/check-tmp
	$(OUT)/nt_repr_policy_test
	$(OUT)/nt_repr_policy_test_native
	$(OUT)/u_admit_test $(OUT)/check-tmp
	$(OUT)/u_admit_test_native $(OUT)/check-tmp
	cd $(OUT)/check-tmp && ../nt_container_test && ../nt_layers_test && ../nt_sfmt2_test . no-weights
	mkdir -p $(OUT)/check-tmp/adm
	cd $(OUT)/check-tmp/adm && ../../nt_admission_test . ../..
	rm -rf $(OUT)/check-tmp/adm
	rm -f $(OUT)/check-tmp/udec-test.udec12.nq2 $(OUT)/check-tmp/udec-test.udec16.nq2 $(OUT)/check-tmp/u12-test.u12.nq2 $(OUT)/check-tmp/u12-test.u12-corrupt.nq2 $(OUT)/check-tmp/uwide-test.u12.nq2 $(OUT)/check-tmp/uwide-test.u12-corrupt.nq2 $(OUT)/check-tmp/uwide-test.u16.nq2 $(OUT)/check-tmp/uwide-test.u16-corrupt.nq2 $(OUT)/check-tmp/uscale-test.u12-sfmt1.nq2 $(OUT)/check-tmp/uscale-test.u12-sfmt2.nq2 $(OUT)/check-tmp/uscale-test.u16-sfmt1.nq2 $(OUT)/check-tmp/uscale-test.u16-sfmt2.nq2
	rmdir $(OUT)/check-tmp

clean:
	rm -rf $(OUT)

.PHONY: all check clean
