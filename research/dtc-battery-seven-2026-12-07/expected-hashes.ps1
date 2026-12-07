# expected-hashes.ps1 - the one place the DTC battery reads expected hashes and probe identities.
# Dot-sourced by common.ps1. After Cortana's -ffp-contract=off CPU rebuild, fill in the post-change
# slots from a captured --no-dtc run (same argv as the bitid CPU run). Do not guess. Leave the
# pre-change lines alone. See PROBES-AND-ANCHOR.md section 5.
#
# Prefill / steps values are the first 16 hex characters of SHA-256 of --dump-logits / --dump-steps.

# Pre-change (build without -ffp-contract=off on the CPU flags).
# Origin: research/speedup-2026-12-06/runs-2026-12-06/bitid/cpu.txt and bitid/summary.txt,
# 2026-12-06 8:06:49 PM ET, CPU only, fused AVX2, U8, 8 threads, --gen 16, --no-gpu, ram tier off.
$script:AnchorPrefillPreFpcOff = '0D8200663606D3F8'
$script:AnchorStepsPreFpcOff   = 'E496442B417193DD'

# Post-change: capture from the new build-live.ps1 CPU build, same argv as the bitid CPU run.
# The battery scores item 7 against these, not the pre-change values. TBD until that run is recorded.
$script:AnchorPrefill = 'TBD'
$script:AnchorSteps   = 'TBD'

# First-token 5/5 mean logit cosine, pre-change (Elfie, CORTANA-BRIEF-2026-12-06.md;
# README/CHANGELOG round to 0.9969 / 0.99985 / 0.99999).
$script:ExpectMeanCosPreFpcOff = @{ 4 = 0.996912; 6 = 0.999846; 8 = 0.999987 }

# Post-change mean cosine: may move with -ffp-contract=off. Recapture; do not guess.
# The 5/5 agreement count is still required. TBD means item 2 records cosine but does not fail it.
$script:ExpectMeanCos = @{ 4 = 'TBD'; 6 = 'TBD'; 8 = 'TBD' }

# Dec 5 pack-validation identities (feedcheck on the workstation U6 and U8 packs).
# Logs: D:\scratch\sync-check-2026-12-05\_logs\pchie-feed-u6.out.txt and pchie-feed-u8.out.txt,
# 2026-12-05 9:57-9:58 PM ET. These are pack bytes, not CPU-sum hashes, and do not move with the compiler flag.
$script:FeedExpect = @{
    6 = @{ Bits = 6; Tensors = 418; Gen = '9756842783d5f7fb'; Streamed = '21325251584' }
    8 = @{ Bits = 8; Tensors = 418; Gen = 'd425c0ea47f63b1e'; Streamed = '28288599040' }
}
