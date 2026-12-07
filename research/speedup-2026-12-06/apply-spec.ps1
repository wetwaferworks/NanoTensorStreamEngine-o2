param([string]$Spec, [string]$Target)
$ErrorActionPreference = 'Stop'
$s = [IO.File]::ReadAllText($Target) -replace "`r`n", "`n"
$sp = [IO.File]::ReadAllText($Spec) -replace "`r`n", "`n"
$parts = [regex]::Split($sp, "(?m)^@@@(OLD|NEW|END|FILE [^\n]*)\n")
$mode = ''; $old = $null; $count = 0
for ($k = 1; $k -lt $parts.Count; $k += 2) {
  $tag = $parts[$k]; $body = $parts[$k + 1]
  if ($tag -eq 'OLD') { $old = $body.TrimEnd("`n") }
  elseif ($tag -eq 'NEW') {
    $new = $body.TrimEnd("`n")
    if ($new.StartsWith('@@@FILE ')) { }
    $i = $s.IndexOf($old); if ($i -lt 0) { throw "anchor not found: $($old.Substring(0,[Math]::Min(70,$old.Length)))" }
    if ($s.IndexOf($old, $i + 1) -ge 0) { throw "anchor not unique: $($old.Substring(0,[Math]::Min(70,$old.Length)))" }
    $s = $s.Substring(0, $i) + $new + $s.Substring($i + $old.Length); $count++
  }
}
[IO.File]::WriteAllText($Target, $s)
"applied $count edits to $Target"
