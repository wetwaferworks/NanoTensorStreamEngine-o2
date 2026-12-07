# synchk.ps1 - syntax-only check of nq2_glimmer_live.c in every build combination (run before each commit to that file).
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
Push-Location D:\scratch\ntse-o2-2026-12-05\main\tools
$inc = @('-I','.','-I','..\accel\src','-I','..\accel\shaders','-I','..\accel\third_party\volk','-I','..\accel\third_party\Vulkan-Headers\include')
$rc = 0
foreach ($defs in @(@(), @('-DNQ2_GSTREAM'), @('-DNQ2_GSTREAM','-DNQ2_GREADER'), @('-DNQ2_GSTREAM','-DNQ2_GSTREAM_VK','-DNQ2_GREADER'), @('-DNQ2_GSTREAM_VK'))) {
  $out = & gcc -fsyntax-only -std=gnu11 -Wall -Wno-misleading-indentation -Wno-format-truncation @inc @defs nq2_glimmer_live.c 2>&1 | ? { $_ -match 'error' }
  "{0,-48} {1}" -f (($defs -join ' ') + ' '), $(if ($out) { $rc = 1; 'ERRORS' } else { 'ok' })
  $out | select -First 6
}
Pop-Location; exit $rc