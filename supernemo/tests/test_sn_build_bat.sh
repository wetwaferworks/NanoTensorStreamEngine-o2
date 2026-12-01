#!/bin/sh
# test_sn_build_bat.sh - supernemo/build.bat must stop on a failed compile
# and say "built" only after every step. A literal PowerShell escape (`r`n)
# once glued "echo built" onto the last gcc line, so a failed test_sn_cache
# link did not exit 1 and "built" never printed. Found in Archie's round 7
# review. Usage: sh supernemo/tests/test_sn_build_bat.sh [build.bat]
B=${1:-$(dirname "$0")/../build.bat}
[ -r "$B" ] || { echo "FAIL cannot read $B"; exit 1; }
fail=0
if grep -qF '`r`n' "$B"; then echo "FAIL literal \`r\`n escape in $B"; fail=1; else echo "PASS no literal escape sequences"; fi
bad=$(tr -d '\r' < "$B" | grep -E '^gcc ' | grep -vE '\|\| exit /b 1$' | head -3)
if [ -n "$bad" ]; then echo "FAIL gcc line without a trailing || exit /b 1:"; printf "%s\n" "$bad" | cut -c1-120; fail=1; else echo "PASS every gcc line ends with || exit /b 1"; fi
last=$(tr -d '\r' < "$B" | grep -vE '^[[:space:]]*$' | tail -n 1)
if [ "$last" = "echo built" ]; then echo "PASS echo built is the last step, on its own line"; else echo "FAIL last step is '$(printf "%s" "$last" | cut -c1-80)'"; fail=1; fi
if [ $fail -eq 0 ]; then echo "RESULT: ALL PASS"; else echo "RESULT: FAIL"; exit 1; fi
