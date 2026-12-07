$ErrorActionPreference = 'Stop'
function Rep([string]$file, [string]$old, [string]$new) {
  $s = [IO.File]::ReadAllText($file) -replace "`r`n", "`n"
  $old = $old -replace "`r`n", "`n"; $new = $new -replace "`r`n", "`n"
  $i = $s.IndexOf($old); if ($i -lt 0) { throw "anchor not found in ${file}: $($old.Substring(0,[Math]::Min(60,$old.Length)))" }
  if ($s.IndexOf($old, $i + 1) -ge 0) { throw "anchor not unique in ${file}: $($old.Substring(0,[Math]::Min(60,$old.Length)))" }
  [IO.File]::WriteAllText($file, $s.Substring(0, $i) + $new + $s.Substring($i + $old.Length))
}
$H = 'D:\scratch\pchie-2026-12-06\include\pchie_c\metacognate.h'
$C = 'D:\scratch\pchie-2026-12-06\src\harness\metacognate.c'
Rep $H "    PCHIE_META_EV_SEAT_REFUSED = 18," @"
    PCHIE_META_EV_SEAT_REFUSED = 18,
    PCHIE_META_EV_VERIFY_REUSED = 19, /* u8 seat | u8 how (1 = streamed and verified earlier in this sitting, 2 = the verify cache) | u64be file bytes | u64be file mtime (Unix seconds) | identity digest[32] | lp(pack path) | lp(where it was verified) */
    PCHIE_META_EV_READING_SHARED = 20, /* u8 from side | u8 to side | reading digest[32] | lp(why): one hemisphere's reading was given to the other instead of a second identical engine run */
"@
Rep $H "} pchie_metacognate_pack_identity;`n" @"
} pchie_metacognate_pack_identity;

/* A pack verification that later seats may reuse instead of streaming the whole pack
 * again. Valid only while the file keeps the same path, size and modification time. */
typedef struct {
    bool valid;
    int how;                 /* 1 = streamed and verified in this sitting, 2 = taken from a verify cache */
    char path[1024];
    uint64_t file_bytes, mtime;
    uint64_t generation, total_bytes;
    uint32_t tensors;
    int bits;
    uint8_t digest[32];      /* the identity digest the stream produced */
    char where[200];         /* plain words: where and when it was verified */
} pchie_pack_verify_memo;

"@
Rep $H "    int required_pack_bits;              /* seat policy: 4, 6 or 8 = only packs of that width may take a seat; 0 = any (default) */`n} pchie_metacognate_system;" @"
    int required_pack_bits;              /* seat policy: 4, 6 or 8 = only packs of that width may take a seat; 0 = any (default) */
    bool reuse_verification;             /* seats reuse one verified stream of an unchanged pack (off by default) */
    pchie_pack_verify_memo verify_memo;  /* the verification they reuse */
} pchie_metacognate_system;
"@
Rep $H "bool pchie_metacognate_system_require_pack_bits(pchie_metacognate_system *s, int bits, pchie_err *err);" @"
bool pchie_metacognate_system_require_pack_bits(pchie_metacognate_system *s, int bits, pchie_err *err);

/* Verify once, seat many. With reuse on, the first seat streams and verifies the pack as
 * before; a later seat given the same path, while the file's size and modification time are
 * unchanged, takes that verified identity instead of streaming the whole pack again, and the
 * journal says so (PCHIE_META_EV_VERIFY_REUSED, then the seat's usual record). trust_verified
 * hands in a verification from an earlier sitting (a verify cache); it is refused unless the
 * file still has the size and modification time the cache recorded. */
void pchie_metacognate_system_reuse_verification(pchie_metacognate_system *s, bool on);
bool pchie_metacognate_system_trust_verified(pchie_metacognate_system *s, const pchie_pack_verify_memo *m, pchie_err *err);
const pchie_pack_verify_memo *pchie_metacognate_system_verify_memo(const pchie_metacognate_system *s);
/* The file's size and modification time, as the memo records them. */
bool pchie_pack_file_stamp(const char *path, uint64_t *bytes, uint64_t *mtime);
/* Seal that side 'from''s reading was given to side 'to' instead of a second engine run. */
bool pchie_metacognate_system_note_shared_reading(pchie_metacognate_system *s, int from, int to, const uint8_t digest[32],
                                                  const char *why, pchie_err *err);
"@
Rep $C "#include <stdlib.h>`n#include <string.h>`n" "#include <stdio.h>`n#include <stdlib.h>`n#include <string.h>`n#include <sys/stat.h>`n"
Rep $C "/* The seat guard (see pchie_metacognate_system_check_seat_pack in metacognate.h): reads only" ((Get-Content "$PSScriptRoot\blocks\p_verify_memo.c" -Raw) + "/* The seat guard (see pchie_metacognate_system_check_seat_pack in metacognate.h): reads only")
Rep $C "    if (pchie_metacognate_system_check_seat_pack(s, PCHIE_SEAT_METACOGNATE, pack_path, err) != PCHIE_SEAT_OK) return false;`n    pack_feed_result r;`n    if (!stream_pack_verified(pack_path, &r, err)) return false;" "    if (pchie_metacognate_system_check_seat_pack(s, PCHIE_SEAT_METACOGNATE, pack_path, err) != PCHIE_SEAT_OK) return false;`n    pack_feed_result r;`n    if (!verified_for_seat(s, PCHIE_SEAT_METACOGNATE, pack_path, &r, err)) return false;"
Rep $C "    if (pchie_metacognate_system_check_seat_pack(s, side, pack_path, err) != PCHIE_SEAT_OK) return false;`n    pack_feed_result r;`n    if (!stream_pack_verified(pack_path, &r, err)) return false;" "    if (pchie_metacognate_system_check_seat_pack(s, side, pack_path, err) != PCHIE_SEAT_OK) return false;`n    pack_feed_result r;`n    if (!verified_for_seat(s, side, pack_path, &r, err)) return false;"
"harness patched"
