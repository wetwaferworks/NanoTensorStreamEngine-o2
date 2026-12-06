# ozaki2-gate.ps1 (Mr Data, 2026-12-01): preflight + live checks for the Ozaki II baseline. Read-only checks; never touches
# gate.ps1 / cpucap.ps1 / their files. Dot-source it.
Add-Type -ErrorAction SilentlyContinue @"
using System; using System.Runtime.InteropServices;
public static class OzIdle { [StructLayout(LayoutKind.Sequential)] struct L { public uint cb; public uint t; }
 [DllImport("user32.dll")] static extern bool GetLastInputInfo(ref L l);
 public static uint Ms() { L l = new L(); l.cb = 8; GetLastInputInfo(ref l); return (uint)Environment.TickCount - l.t; } }
"@
$OzRoot = 'D:\scratch\ntse-o2-2026-11-27'
function Oz-IdleS { [int]([OzIdle]::Ms() / 1000) }
function Oz-AvailMB { [int]((Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue) }
function Oz-PagesOut { [int]((Get-Counter '\Memory\Pages Output/sec' -SampleInterval 1 -MaxSamples 1).CounterSamples[0].CookedValue) }
function Oz-Game {
  # gate.ps1's game list (LithoKraft / LithoLattice / Play-*), its PAUSE file, plus any full-screen-class game we can name
  $g = @(Get-Process -EA SilentlyContinue | ? { $_.Name -match '^(lithokraft|litholattice)' -or ($_.Path -and $_.Path -match '\\Play-[^\\]+\\|\\steamapps\\common\\|\\Epic Games\\|\\XboxGames\\') })
  if ($g.Count) { return ($g | % { "$($_.Name) $($_.Id)" }) -join ', ' }
  if (Test-Path "$OzRoot\build\retention\PAUSE") { return 'gate.ps1 PAUSE present (game in last 10 min)' }
  return $null
}
function Oz-GpuBusy { @("$OzRoot\build\expand\GPU-BUSY", "$OzRoot\build\gpustream\GPU-BUSY") | ? { Test-Path $_ } }
function Oz-Chief {
  @(Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'sn-engine|test_sn|test_gq|nemo-engine-cuda|gpustream\\|r3\dcpu|chain-[bc]|ln_retain|fid-(sigma|quant|distill)|eval-pack\.ps1|nq2_uconv' -and $_.ProcessId -ne $PID -and $_.Name -notmatch 'Grok Bot' } | % { "$($_.Name) $($_.ProcessId)" })
}
# Floors (Cortana 12:27 PM ET): 1.5 GB Available if JD gave input in the last 15 min OR a game is running; 0.75 GB when away.
function Oz-Floor { if ((Oz-IdleS) -lt 900 -or (Oz-Game)) { 1536 } else { 768 } }
function Oz-Preflight([int]$needMB) {
  $why = @()
  $i = Oz-IdleS; if ($i -lt 900) { $why += "JD input $i s ago (< 900 s)" }
  $g = Oz-Game; if ($g) { $why += "game: $g" }
  $b = Oz-GpuBusy; if ($b) { $why += "GPU-BUSY: $($b -join ', ')" }
  $c = Oz-Chief; if ($c.Count) { $why += "other lab work running: $($c -join ', ')" }
  $a = Oz-AvailMB; $f = Oz-Floor; if ($a -lt $f + $needMB) { $why += "Available $a MB < floor $f + need $needMB" }
  $p = Oz-PagesOut; if ($p -gt 500) { $why += "Pages Output $p/s" }
  [pscustomobject]@{ Ok = ($why.Count -eq 0); Why = ($why -join '; '); Idle = $i; Avail = $a; Floor = $f; PagesOut = $p }
}

