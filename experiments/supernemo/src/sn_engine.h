/* sn_engine.h - the sn-engine command loop, linkable on its own so tests/test_sn_cmdloop.c runs the real loop.
 * Build sn_engine.c with -DSN_ENGINE_NO_MAIN to link it into a test.
 *
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#ifndef SN_ENGINE_H
#define SN_ENGINE_H
#include <stdio.h>

/* Handle one command line (line ending already stripped, len = its length). Return 1 to stop the loop (QUIT). */
typedef int (*sn_cmd_fn)(void *ctx, char *line, size_t len);

/* Read commands from `in` until EOF or handle() returns 1. A command queued during a turn (*pending, a heap
 * buffer the loop takes ownership of) is run before the next read. Returns 0. */
int sn_cmd_loop(FILE *in, char **pending, sn_cmd_fn handle, void *ctx);
#endif
