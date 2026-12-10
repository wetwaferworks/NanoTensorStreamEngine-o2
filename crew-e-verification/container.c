/* container.c - Crew E malformed-container battery (directive SS5.3 / SS24) against
 * baseline 3d95ad6. Each corruption is applied to a fresh copy of a valid synthetic
 * UDEC12 pack (generation 30f45b3c45807509, written by the repo's own u_dec_test).
 * Contract: every malformed pack is refused with an explicit diagnostic, by ud_open
 * or by ud_deep_check, without crashing (this binary is also run under ASan/UBSan).
 *
 * Usage: container <valid-pack> <workdir>
 * Build: gcc -O2 -std=gnu11 -I<repo>/main/tools/plusone -o container container.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "u_dec.h"

static uint8_t *slurp(const char *path, size_t *n) { FILE *f = fopen(path, "rb"); if (!f) return NULL; fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET); uint8_t *b = malloc((size_t)z); if (fread(b, 1, (size_t)z, f) != (size_t)z) { fclose(f); free(b); return NULL; } fclose(f); *n = (size_t)z; return b; }
static void spit(const char *path, const uint8_t *b, size_t n) { FILE *f = fopen(path, "wb"); fwrite(b, 1, n, f); fclose(f); }

static int checks = 0, fails = 0;
static void probe(const char *dir, const char *name, const uint8_t *b, size_t n, int deep_must_catch) {
    char path[1024]; snprintf(path, sizeof path, "%s/%s", dir, name); spit(path, b, n);
    ud_pack P; char why[512] = {0};
    int rc = ud_open(&P, path, why, sizeof why);
    checks++;
    if (rc != 0) { printf("pass [%-22s] ud_open refused: %s\n", name, why); return; }
    char why2[512] = {0}; int rc2 = ud_deep_check(&P, why2, sizeof why2);
    if (deep_must_catch) {
        if (rc2 != 0) printf("pass [%-22s] ud_open accepted header, ud_deep_check refused: %s\n", name, why2);
        else { fails++; printf("FAIL [%-22s] malformed pack ACCEPTED by ud_open and ud_deep_check\n", name); }
    } else {
        if (rc2 == 0) printf("pass [%-22s] valid control accepted by ud_open + ud_deep_check (gen %016llx)\n", name, (unsigned long long)P.gen);
        else { fails++; printf("FAIL [%-22s] VALID pack refused by ud_deep_check: %s\n", name, why2); }
    }
    ud_close(&P);
}
static void put32(uint8_t *b, size_t off, uint32_t v) { memcpy(b + off, &v, 4); }
static void put64(uint8_t *b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: container <valid-pack> <workdir>\n"); return 2; }
    size_t n; uint8_t *orig = slurp(argv[1], &n);
    if (!orig) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    const char *dir = argv[2];
    printf("Crew E malformed-container battery: valid pack %s (%zu bytes)\n", argv[1], n);
    /* header layout (from ud_open's read order): magic 0..3, ver 4, blk 8, ent 12,
       total_w 16..23, total_g 24..31, n 32..35, group-count table 36..36+8n,
       gen next 8, flags 4, bits 4, qmax 4, off 4, sfmt 4, aln 4, rsv 4, body 8,
       then the tensor table. n=2 in the synthetic pack. */
    uint32_t nt = 0; memcpy(&nt, orig + 32, 4);
    size_t genoff = 36 + (size_t)nt * 8, flagoff = genoff + 8, bitsoff = flagoff + 4;
    size_t taboff = bitsoff + 4 * 6 + 8;   /* after bits,qmax,off,sfmt,aln,rsv,body */
    printf("  parsed: tensors=%u gen@%zu flags@%zu bits@%zu table@%zu\n", nt, genoff, flagoff, bitsoff, taboff);

    probe(dir, "c00-valid.nq2", orig, n, 0);
    { uint8_t *b = malloc(n); memcpy(b, orig, n); probe(dir, "c01-trunc50.nq2", b, n / 2, 1); free(b); }
    { uint8_t *b = malloc(n); memcpy(b, orig, n); probe(dir, "c02-trunc-header.nq2", b, 40, 1); free(b); }
    { uint8_t *b = malloc(n); memcpy(b, orig, n); probe(dir, "c03-trunc-table.nq2", b, taboff + 20, 1); free(b); }
    { uint8_t *b = malloc(n); memcpy(b, orig, n); b[0] = 'X'; probe(dir, "c04-bad-magic.nq2", b, n, 1); free(b); }
    { uint8_t *b = malloc(n); memcpy(b, orig, n); put32(b, flagoff, 8); probe(dir, "c05-bad-flags.nq2", b, n, 1); free(b); }
    { uint8_t *b = malloc(n); memcpy(b, orig, n); put32(b, bitsoff, 7); probe(dir, "c06-bits7.nq2", b, n, 1); free(b); }
    { uint8_t *b = malloc(n); memcpy(b, orig, n); put32(b, 32, 99999); probe(dir, "c07-huge-n.nq2", b, n, 1); free(b); }
    { uint8_t *b = malloc(n); memcpy(b, orig, n); put64(b, genoff, 0xdeadbeefdeadbeefull); probe(dir, "c08-bad-gen.nq2", b, n, 1); free(b); }
    /* tensor table entry: name len 2, name, rows 4, cols 4, ngr 4, coff 8, cbytes 8, soff 8, sbytes 8 */
    size_t t0 = taboff; uint16_t L; memcpy(&L, orig + t0, 2);
    size_t rows_off = t0 + 2 + L, coff_off = rows_off + 12, cbytes_off = coff_off + 8;
    { uint8_t *b = malloc(n); memcpy(b, orig, n); put64(b, cbytes_off, (uint64_t)-1); probe(dir, "c09-cbytes-max.nq2", b, n, 1); free(b); }
    { uint8_t *b = malloc(n); memcpy(b, orig, n); put64(b, coff_off, 0); probe(dir, "c10-coff-zero.nq2", b, n, 1); free(b); }
    { uint8_t *b = malloc(n); memcpy(b, orig, n); put32(b, rows_off, 0); probe(dir, "c11-rows-zero.nq2", b, n, 1); free(b); }
    { /* payload corruption: first code byte of tensor 0 set to an invalid UDEC12 code
         pattern is not byte-addressable; instead flip a scale byte to a NaN half
         (0x7e00): header stays valid, deep check must refuse */
      uint8_t *b = malloc(n); memcpy(b, orig, n);
      uint64_t coff, cbytes, soff; memcpy(&coff, orig + coff_off, 8); memcpy(&cbytes, orig + cbytes_off, 8); memcpy(&soff, orig + cbytes_off + 8, 8);
      (void)coff; (void)cbytes;
      b[soff] = 0x00; b[soff + 1] = 0x7e;   /* scale = NaN */
      probe(dir, "c12-nan-scale.nq2", b, n, 1); free(b); }
    { uint8_t *b = malloc(n + 64); memcpy(b, orig, n); memset(b + n, 0x5A, 64); probe(dir, "c13-trailing.nq2", b, n + 64, 1); free(b); }
    { uint8_t *b = malloc(n); memcpy(b, orig, n); probe(dir, "c14-empty.nq2", b, 0, 1); free(b); }
    printf("== TOTAL: %d container probes, %d failed ==\n", checks, fails);
    free(orig);
    return fails;
}
