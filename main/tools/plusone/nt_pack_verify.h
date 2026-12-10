/* nt_pack_verify.h - Crew D (engine architecture): the validated-pack boundary and the
 * strict container verifier for the .nq2 pack families (uniform flags 8, UDEC flags 32).
 *
 * Why this exists (hardening directive sections 5.2 and 5.3): the family readers
 * (up_open / ud_open) validate a pack's structure, and the family deep checks
 * (up_deep_check / ud_deep_check) validate its payload and generation hash, but
 * nothing in the baseline tree composes them into a single admission gate, and
 * nothing audits the bytes the readers skip: the zero padding between the header
 * and the body, and the alignment gaps between a tensor's codes and scales and
 * between tensors. The writers only ever write zeros in those regions, so a
 * nonzero byte there is evidence the file was touched after writing. It is the
 * same evidentiary class as the generation hash, and weaker: the hash is the
 * authority, padding is a tripwire. FNV-1a remains a fingerprint, not an
 * authentication mechanism (directive 5.3); this module does not change that.
 *
 * Admission rule this module encodes: a pack is admitted to trusted execution
 * only after open + deep check succeed (nt_pack_admit). Strict mode
 * (nt_pack_verify_strict) additionally requires all padding to be zero.
 *
 * Return codes: 0 = pass, -1 = invalid (a reader or deep check rejected it,
 * reason in why), 2 = structurally valid but strict padding audit failed
 * (details in the report). Pure C, header-only like the family headers. */
#ifndef NT_PACK_VERIFY_H
#define NT_PACK_VERIFY_H
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "u_pack.h"
#include "u_dec.h"

enum { NT_FAM_UNIFORM = 8, NT_FAM_UDEC = 32 };

typedef struct {
    uint64_t hdr_pad_nonzero;   /* nonzero bytes in [header size, body) */
    uint64_t gap_nonzero;       /* nonzero bytes in alignment gaps between regions */
    uint64_t bytes_scanned;     /* padding bytes examined */
} nt_strict_report;

/* Scan [lo, hi) of an open file for nonzero bytes; returns the count. */
static inline uint64_t nt_scan_zeros(FILE *f, uint64_t lo, uint64_t hi) {
    uint8_t buf[65536]; uint64_t nz = 0;
    if (hi <= lo) return 0;
    if (up_seek0(f, (long long)lo, SEEK_SET)) return (uint64_t)-1;
    uint64_t left = hi - lo;
    while (left) {
        size_t want = left < sizeof buf ? (size_t)left : sizeof buf;
        if (fread(buf, 1, want, f) != want) return (uint64_t)-1;
        for (size_t i = 0; i < want; i++) if (buf[i]) nz++;
        left -= want;
    }
    return nz;
}

/* The validated-pack boundary: structural open + payload deep check.
 * family is NT_FAM_UNIFORM or NT_FAM_UDEC. 0 only if the pack is admitted. */
static inline int nt_pack_admit(const char *path, int family, char *why, size_t wl) {
    if (family == NT_FAM_UDEC) {
        ud_pack P; if (ud_open(&P, path, why, wl)) return -1;
        int rc = ud_deep_check(&P, why, wl); ud_close(&P); return rc ? -1 : 0;
    }
    if (family == NT_FAM_UNIFORM) {
        up_pack P; if (up_open(&P, path, why, wl)) return -1;
        int rc = up_deep_check(&P, why, wl); free(P.t); return rc ? -1 : 0;
    }
    snprintf(why, wl, "%s: unknown pack family %d", path, family); return -1;
}

/* Strict verification: admission, plus every padding byte the writers leave
 * zero must still be zero. Fills rep when non-NULL. */
static inline int nt_pack_verify_strict(const char *path, int family, nt_strict_report *rep, char *why, size_t wl) {
    nt_strict_report R; memset(&R, 0, sizeof R);
    if (nt_pack_admit(path, family, why, wl)) { if (rep) *rep = R; return -1; }
    uint64_t hdr = 0, body = 0, fsize = 0; uint32_t n = 0;
    uint64_t *coff = NULL, *cend = NULL, *soff = NULL, *send = NULL;
    if (family == NT_FAM_UDEC) {
        ud_pack P; if (ud_open(&P, path, why, wl)) { if (rep) *rep = R; return -1; }
        hdr = ud_hdr_size(P.n, P.t); body = P.body; fsize = P.fsize; n = P.n;
        coff = (uint64_t *)malloc((size_t)n * 8); cend = (uint64_t *)malloc((size_t)n * 8);
        soff = (uint64_t *)malloc((size_t)n * 8); send = (uint64_t *)malloc((size_t)n * 8);
        if (coff && cend && soff && send)
            for (uint32_t i = 0; i < n; i++) { coff[i] = P.t[i].coff; cend[i] = P.t[i].coff + P.t[i].cbytes; soff[i] = P.t[i].soff; send[i] = P.t[i].soff + P.t[i].sbytes; }
        ud_close(&P);
    } else if (family == NT_FAM_UNIFORM) {
        up_pack P; if (up_open(&P, path, why, wl)) { if (rep) *rep = R; return -1; }
        hdr = up_header_size(P.n, P.t); body = P.body; fsize = P.fsize; n = P.n;
        coff = (uint64_t *)malloc((size_t)n * 8); cend = (uint64_t *)malloc((size_t)n * 8);
        soff = (uint64_t *)malloc((size_t)n * 8); send = (uint64_t *)malloc((size_t)n * 8);
        if (coff && cend && soff && send)
            for (uint32_t i = 0; i < n; i++) { coff[i] = P.t[i].coff; cend[i] = P.t[i].coff + P.t[i].cbytes; soff[i] = P.t[i].soff; send[i] = P.t[i].soff + P.t[i].sbytes; }
        free(P.t);
    } else { snprintf(why, wl, "%s: unknown pack family %d", path, family); if (rep) *rep = R; return -1; }
    if (!coff || !cend || !soff || !send) { free(coff); free(cend); free(soff); free(send); snprintf(why, wl, "%s: out of memory", path); if (rep) *rep = R; return -1; }
    FILE *f = fopen(path, "rb");
    if (!f) { free(coff); free(cend); free(soff); free(send); snprintf(why, wl, "cannot open %s", path); if (rep) *rep = R; return -1; }
    uint64_t hnz = nt_scan_zeros(f, hdr, body);
    int bad = hnz == (uint64_t)-1;
    R.hdr_pad_nonzero = bad ? 0 : hnz; R.bytes_scanned += body - hdr;
    uint64_t cursor = body; uint64_t gaps = 0;
    for (uint32_t i = 0; i < n && !bad; i++) {
        uint64_t a = nt_scan_zeros(f, cursor, coff[i]); if (a == (uint64_t)-1) { bad = 1; break; } gaps += a; R.bytes_scanned += coff[i] - cursor;
        uint64_t b = nt_scan_zeros(f, cend[i], soff[i]); if (b == (uint64_t)-1) { bad = 1; break; } gaps += b; R.bytes_scanned += soff[i] - cend[i];
        cursor = send[i];
    }
    if (!bad && cursor < fsize) { uint64_t a = nt_scan_zeros(f, cursor, fsize); if (a == (uint64_t)-1) bad = 1; else { gaps += a; R.bytes_scanned += fsize - cursor; } }
    fclose(f); free(coff); free(cend); free(soff); free(send);
    R.gap_nonzero = gaps;
    if (rep) *rep = R;
    if (bad) { snprintf(why, wl, "%s: padding scan failed (file changed size while reading?)", path); return -1; }
    if (R.hdr_pad_nonzero || R.gap_nonzero) {
        snprintf(why, wl, "%s: strict padding audit: %llu nonzero byte(s) in header padding, %llu in region gaps (writers leave both zero)",
                 path, (unsigned long long)R.hdr_pad_nonzero, (unsigned long long)R.gap_nonzero);
        return 2;
    }
    return 0;
}
#endif
