# expected-hashes.ps1 - the one place the DTC battery reads expected hashes and probe identities.
# Dot-sourced by common.ps1. Pre-change lines stay as history; scoring uses the current slots.
# Prefill / steps values are the first 16 hex characters of SHA-256 of --dump-logits / --dump-steps (G01, 8 steps).

# Pre-change (build without -ffp-contract=off on the CPU flags). Origin: runs-2026-12-06/bitid/cpu.txt + summary.txt,
# 2026-12-06 8:06:49 PM ET, CPU only, fused AVX2, U8, 8 threads, --gen 16, --no-gpu, ram tier off.
$script:AnchorPrefillPreFpcOff = '0D8200663606D3F8'
$script:AnchorStepsPreFpcOff   = 'E496442B417193DD'

# Post-change --no-dtc (fused) anchors, build ee8da00+ (-ffp-contract=off).
# SOURCE: Cortana's claim relayed 2026-12-07 ~2:58 AM ET; the battery verifies it independently (items 4, 6, 7).
$script:AnchorPrefill = '931F98C74A1F299D'
$script:AnchorSteps   = '56FA30D79DFF3C08'

# DTC Lane 1 (U8 default since bfb0ed7) on CPU, resident tail, CUDA --gpu-stream and Vulkan --gpu-stream, G01, 8 steps.
# SOURCE: Cortana's claim relayed 2026-12-07 ~2:58 AM ET (same token ids across all four); verified by items 4, 6, 7.
$script:Lane1Prefill = '6153BDB1CD7510C5'
$script:Lane1Steps   = '6144C71A7582F2AE'

# Lane 1 sweeps hash from test_gs_cross_vk (CUDA = Vulkan, same inputs), research/gpustream-vk-2026-12-07/test-run-cross.txt
# (2026-12-07 1:54 AM ET). That harness prints no CPU hash, so a direct CPU table-free comparison is not available there.
$script:CrossLane1Sweeps = 'f8da35bc6d9397a2'
$script:CrossLane0Sweeps = 'e46897327985ce27'

# First-token 5/5 mean logit cosine, pre-change (Elfie, CORTANA-BRIEF-2026-12-06.md; README rounds 0.9969 / 0.99985 / 0.99999).
$script:ExpectMeanCosPreFpcOff = @{ 4 = 0.996912; 6 = 0.999846; 8 = 0.999987 }
# Post-change mean cosine: no claimed value yet. TBD means item 2 requires 5/5 and records cosine without scoring it.
$script:ExpectMeanCos = @{ 4 = 'TBD'; 6 = 'TBD'; 8 = 'TBD' }

# Dec 5 pack-validation identities (feedcheck), _logs\pchie-feed-u6.out.txt / pchie-feed-u8.out.txt, 2026-12-05 9:57-9:58 PM ET.
# Pack bytes, not CPU sums: they do not move with compiler flags.
$script:FeedExpect = @{
    6 = @{ Bits = 6; Tensors = 418; Gen = '9756842783d5f7fb'; Streamed = '21325251584' }
    8 = @{ Bits = 8; Tensors = 418; Gen = 'd425c0ea47f63b1e'; Streamed = '28288599040' }
}