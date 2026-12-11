/* nq2_pack_write.c - production full-model pack writer (Crew A3, 2026-12-11,
 * Gizmo Morning Technical Disposition item A6). The CLI face of u_write.h: mints a
 * container-v3 pack from a safetensors manifest for the uniform or UDEC family at
 * sfmt 1 (binary16 scales) or sfmt 2 (binary32 scales), self-verified against the
 * production admission (reader + deep check) before it reports success.
 *
 * usage: nq2_pack_write MANIFEST OUT.nq2 (U|UDEC) BITS SFMT
 *   U:    BITS in 4, 6, 8, 12, 16
 *   UDEC: BITS in 8, 12, 16
 *   SFMT: 1 (binary16 scales) or 2 (binary32 scales)
 * Exit status: 0 written and admitted; 1 refused (reason on stderr, nothing left at
 * OUT); 2 usage error.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "u_write.h"

static int parse_int(const char *s, int *out) {
    if (!*s) return -1;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (!end || *end || v < 0 || v > 1000000) return -1;
    *out = (int)v;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: nq2_pack_write MANIFEST OUT.nq2 (U|UDEC) BITS SFMT\n");
        return 2;
    }
    int family;
    if (!strcmp(argv[3], "U")) family = 0;
    else if (!strcmp(argv[3], "UDEC")) family = 1;
    else { fprintf(stderr, "family must be U or UDEC\n"); return 2; }
    int bits, sfmt;
    if (parse_int(argv[4], &bits) || parse_int(argv[5], &sfmt)) {
        fprintf(stderr, "BITS and SFMT must be plain integers\n");
        return 2;
    }
    uw_result res; char why[1024];
    if (uw_write_pack(argv[1], argv[2], family, bits, sfmt, &res, why, sizeof why)) {
        fprintf(stderr, "nq2_pack_write: refused: %s\n", why);
        return 1;
    }
    printf("WROTE %s family=%s bits=%d sfmt=%d tensors=%u weights=%llu size=%llu gen=%016llx admitted=yes (reader + deep check)\n",
           argv[2], argv[3], bits, sfmt, res.n,
           (unsigned long long)res.total_w, (unsigned long long)res.fsize,
           (unsigned long long)res.gen);
    return 0;
}
