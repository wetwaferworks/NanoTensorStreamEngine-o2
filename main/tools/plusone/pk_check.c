/* pk_check.c - validate plus-one family packs (pk_open + pk_deep_check), UDEC family packs
 * (ud_open + ud_deep_check, flags 32) and uniform U packs (up_open + up_deep_check, flags 8):
 * header and tensor table, then every payload and the generation hash. Prints one line per
 * pack; exit 0 only if all pass.
 * usage: pk_check FILE.nq2 [FILE.nq2 ...]   Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX.
 * UDEC dispatch added 2026-12-07 by Elfie (Muse Wonder); uniform dispatch added the same day for the U12 width. */
#include "pk1.h"
#include "u_dec.h"
/* Peek the container flags word (it sits after the per-tensor group counts and the generation
 * hash). Returns 1 and sets *flags on success; anything unreadable falls through to pk_open,
 * which reports its own refusal. */
static int pk_peek_flags(const char *path, uint32_t *flags) {
    FILE *f = fopen(path, "rb"); if (!f) return 0;
    char mg[4]; uint32_t ver, blk, ent, n; uint64_t tw, tg, gen;
    int ok = fread(mg, 4, 1, f) == 1 && fread(&ver, 4, 1, f) == 1 && fread(&blk, 4, 1, f) == 1 && fread(&ent, 4, 1, f) == 1 && fread(&tw, 8, 1, f) == 1 && fread(&tg, 8, 1, f) == 1 && fread(&n, 4, 1, f) == 1;
    (void)ver; (void)blk; (void)ent; (void)tw; (void)tg;
    if (ok && memcmp(mg, "NQ2\0", 4)) ok = 0;
    if (ok && n > 100000) ok = 0;
    if (ok) { uint64_t skip; for (uint32_t i = 0; ok && i < n; i++) ok = fread(&skip, 8, 1, f) == 1; }
    if (ok) ok = fread(&gen, 8, 1, f) == 1 && fread(flags, 4, 1, f) == 1;
    (void)gen;
    fclose(f); return ok;
}
static uint64_t pk_file_size(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return 0;
    uint64_t n = 0; if (!fseeko(f, 0, SEEK_END)) { off_t t = ftello(f); if (t > 0) n = (uint64_t)t; }
    fclose(f); return n;
}
int main(int argc, char **argv) {
    int bad = 0; if (argc < 2) { fprintf(stderr, "usage: pk_check FILE.nq2 ...\n"); return 2; }
    for (int i = 1; i < argc; i++) {
        char why[512]; uint32_t flags = 0;
        if (pk_peek_flags(argv[i], &flags) && flags == UP_FLAG_UNIFORM) {
            up_pack U;
            if (up_open(&U, argv[i], why, sizeof why)) { printf("REFUSED %s: %s\n", argv[i], why); bad++; continue; }
            if (up_deep_check(&U, why, sizeof why)) { printf("REFUSED %s (U%d): %s\n", argv[i], U.bits, why); bad++; }
            else printf("OK %s: U%d, generation %016llx, %u tensors, %llu weights, %llu bytes\n", argv[i], U.bits, (unsigned long long)U.gen, U.n, (unsigned long long)U.total_w, (unsigned long long)pk_file_size(argv[i]));
            free(U.t); fflush(stdout); continue;
        }
        if (pk_peek_flags(argv[i], &flags) && flags == UD_FLAG_DECIMAL) {
            ud_pack D;
            if (ud_open(&D, argv[i], why, sizeof why)) { printf("REFUSED %s: %s\n", argv[i], why); bad++; continue; }
            if (ud_deep_check(&D, why, sizeof why)) { printf("REFUSED %s (UDEC%d): %s\n", argv[i], D.bits, why); bad++; }
            else printf("OK %s: UDEC%d, generation %016llx, %u tensors, %llu weights, %llu bytes\n", argv[i], D.bits, (unsigned long long)D.gen, D.n, (unsigned long long)D.total_w, (unsigned long long)D.fsize);
            ud_close(&D); fflush(stdout); continue;
        }
        pk_pack P; char fn[32];
        if (pk_open(&P, argv[i], why, sizeof why)) { printf("REFUSED %s: %s\n", argv[i], why); bad++; continue; }
        pk_fmt_name(&P.F, fn, sizeof fn);
        if (pk_deep_check(&P, why, sizeof why)) { printf("REFUSED %s (%s): %s\n", argv[i], fn, why); bad++; }
        else printf("OK %s: %s, generation %016llx, %u tensors, %llu weights, %llu bytes\n", argv[i], fn, (unsigned long long)P.gen, P.n, (unsigned long long)P.total_w, (unsigned long long)P.fsize);
        pk_close(&P); fflush(stdout);
    }
    return bad ? 1 : 0;
}
