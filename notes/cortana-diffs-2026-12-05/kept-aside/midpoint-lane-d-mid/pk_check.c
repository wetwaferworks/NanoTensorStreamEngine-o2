/* pk_check.c - validate plus-one family packs: header and tensor table (pk_open), then every payload
 * and the generation hash (pk_deep_check). Prints one line per pack; exit 0 only if all pass.
 * usage: pk_check FILE.nq2 [FILE.nq2 ...]   Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#include "pk1.h"
int main(int argc, char **argv) {
    int bad = 0; if (argc < 2) { fprintf(stderr, "usage: pk_check FILE.nq2 ...\n"); return 2; }
    for (int i = 1; i < argc; i++) {
        pk_pack P; char why[512], fn[32];
        if (pk_open(&P, argv[i], why, sizeof why)) { printf("REFUSED %s: %s\n", argv[i], why); bad++; continue; }
        pk_fmt_name(&P.F, fn, sizeof fn);
        if (pk_deep_check(&P, why, sizeof why)) { printf("REFUSED %s (%s): %s\n", argv[i], fn, why); bad++; }
        else printf("OK %s: %s, generation %016llx, %u tensors, %llu weights, %llu bytes\n", argv[i], fn, (unsigned long long)P.gen, P.n, (unsigned long long)P.total_w, (unsigned long long)P.fsize);
        pk_close(&P); fflush(stdout);
    }
    return bad ? 1 : 0;
}
