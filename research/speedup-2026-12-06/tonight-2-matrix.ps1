# tonight-2-matrix.ps1 - CPU vs GPU dump matrix on the G01 prompt: fused and Lane 1, CPU only, resident tail, CUDA stream, Vulkan stream.
# Within a lane every row must give the same prefill and steps hashes. Fused rows must equal the anchor (0D8200663606D3F8 / E496442B417193DD).
. D:\scratch\ntse-o2-2026-12-05\research\speedup-2026-12-06\tonight-common.ps1
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
$o = "$run\matrix"; $base = @('--threads','8','--no-spec','--gen','16','--io-prof')
$cpu = @('--no-gpu','--no-ram')
$runs = [ordered]@{
  'cpu-fused'     = $cpu + @('--no-dtc')
  'cpu-dtc'       = $cpu + @('--dtc')
  'res-fused'     = @('--no-dtc')
  'res-dtc'       = @('--dtc')
  'cuda-fused'    = @('--gpu-stream','--gpu-stream-backend','cuda','--no-dtc')
  'cuda-dtc'      = @('--gpu-stream','--gpu-stream-backend','cuda','--dtc')
  'vk-fused'      = @('--gpu-stream-vk','--no-dtc')
  'vk-dtc'        = @('--gpu-stream-vk','--dtc')
}
foreach ($k in $runs.Keys) { RunEngine $k $o ($base + $runs[$k]) }
"matrix done $(Get-Date)" | Add-Content "$o\summary.txt"