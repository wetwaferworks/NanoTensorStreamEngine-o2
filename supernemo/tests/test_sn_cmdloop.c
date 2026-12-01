/* test_sn_cmdloop.c - the REAL sn-engine command loop (sn_cmd_loop in supernemo/src/sn_engine.c).
 *
 * A long PROMPT grows the getline buffer. While that "turn" runs, a short command is queued in a fresh
 * buffer, exactly as poll_command does during generation. The loop adopts it, then reads another long
 * line. Before the fix the loop kept the long line's capacity for the small adopted buffer, so that
 * getline wrote past the end of the heap block, and the long line itself leaked. The handler checks
 * every line against its allocation size, which catches the overflow without a sanitizer; under
 * AddressSanitizer the overflow and the leak are reported directly.
 *
 * Links sn_engine.c built with -DSN_ENGINE_NO_MAIN (see build.bat). Found in Archie's round 7 review;
 * the test links the real loop per Cortana's design call of 2026-11-30.
 * Pure C99, no locks. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/sn_engine.h"

#if defined(_WIN32)
#  include <malloc.h>
#  define ALLOC_SIZE(p) _msize(p)
#else
#  include <malloc.h>
#  include <unistd.h>
#  define ALLOC_SIZE(p) malloc_usable_size(p)
#  define getpid_compat() getpid()
#endif

static int passes, fails;

typedef struct {
    FILE *in;
    char **pending;
    int n_prompt, n_reset, n_quit, small_alloc;
} loop_ctx;

/* poll_command's queueing: a fresh buffer (cap 0) read from the same input. */
static char *queue_from(FILE *in)
{
    size_t pc = 128, len = 0; int c;
    char *pl = (char *)malloc(pc); if (!pl) return NULL;   /* the first allocation getline makes for cap 0 */
    while ((c = fgetc(in)) != EOF) { if (len + 2 > pc) break; pl[len++] = (char)c; if (c == '\n') break; }
    if (len == 0) { free(pl); return NULL; }
    pl[len] = 0;
    return pl;
}

static int handle(void *u, char *line, size_t len)
{
    loop_ctx *c = (loop_ctx *)u;
    if (ALLOC_SIZE(line) < len + 1) {
        c->small_alloc++;
        printf("FAIL line of %zu bytes sits in a %zu-byte allocation (heap overflow)\n", len, (size_t)ALLOC_SIZE(line));
    }
    if (!strncmp(line, "QUIT", 4)) { c->n_quit++; return 1; }
    if (!strncmp(line, "RESET", 5)) c->n_reset++;
    else if (!strncmp(line, "PROMPT ", 7)) {
        c->n_prompt++;
        if (c->n_prompt == 1 && !*c->pending) *c->pending = queue_from(c->in);
    }
    return 0;
}

static FILE *write_script(void)
{
    char path[512];
#if defined(_WIN32)
    snprintf(path, sizeof path, "%s\\ntse-r7-cmdloop.txt", getenv("TEMP") ? getenv("TEMP") : ".");
#else
    snprintf(path, sizeof path, "/tmp/ntse-r7-cmdloop-%ld.txt", (long)getpid_compat());
#endif
    FILE *f = fopen(path, "wb");
    if (!f) return NULL;
    fputs("PROMPT ", f); for (int i = 0; i < 4000; i++) fputc('A', f); fputc('\n', f);   /* grows cap */
    fputs("RESET\n", f);                                                                 /* queued mid-turn */
    fputs("PROMPT ", f); for (int i = 0; i < 2000; i++) fputc('B', f); fputc('\n', f);   /* the getline that overflowed */
    fputs("QUIT\n", f);
    fclose(f);
    FILE *r = fopen(path, "rb");
    remove(path);   /* POSIX keeps the open file; on Windows the remove fails harmlessly and TEMP keeps it */
    return r;
}

int main(void)
{
    FILE *in = write_script();
    if (!in) { printf("FAIL could not write the command script\n"); return 1; }
    char *pending = NULL;
    loop_ctx c = { in, &pending, 0, 0, 0, 0 };
    sn_cmd_loop(in, &pending, handle, &c);
    free(pending);
    fclose(in);

    if (c.small_alloc == 0) { passes++; printf("PASS every line fit its allocation\n"); } else fails++;
    if (c.n_prompt == 2) { passes++; printf("PASS two PROMPT lines were processed\n"); }
    else { fails++; printf("FAIL expected 2 PROMPT lines, got %d\n", c.n_prompt); }
    if (c.n_reset == 1) { passes++; printf("PASS the queued RESET was adopted between them\n"); }
    else { fails++; printf("FAIL expected 1 RESET, got %d\n", c.n_reset); }
    if (c.n_quit == 1) { passes++; printf("PASS QUIT ended the loop\n"); }
    else { fails++; printf("FAIL QUIT was not reached\n"); }
    printf("%d PASS / %d FAIL\n", passes, fails);
    return fails ? 1 : 0;
}
