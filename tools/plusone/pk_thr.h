/* pk_thr.h - fork/join over a fixed row partition. No mutexes, no shared writes: every worker owns a
 * disjoint slice [lo, hi) and its own outputs, so results do not depend on the thread count. */
#ifndef PK_THR_H
#define PK_THR_H
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif
typedef struct { void (*fn)(void *ctx, long lo, long hi); void *ctx; long lo, hi; } pk_job;
#ifdef _WIN32
static DWORD WINAPI pk_job_run(LPVOID p) { pk_job *j = (pk_job *)p; j->fn(j->ctx, j->lo, j->hi); return 0; }
#else
static void *pk_job_run(void *p) { pk_job *j = (pk_job *)p; j->fn(j->ctx, j->lo, j->hi); return NULL; }
#endif
static inline void pk_parallel(int nt, long n, void (*fn)(void *, long, long), void *ctx) {
    if (nt < 1) nt = 1;
    if (nt > 64) nt = 64;
    if (n < nt) nt = n > 0 ? (int)n : 1;
    pk_job J[64];
    for (int t = 0; t < nt; t++) { J[t].fn = fn; J[t].ctx = ctx; J[t].lo = n * t / nt; J[t].hi = n * (t + 1) / nt; }
    if (nt == 1) { fn(ctx, 0, n); return; }
#ifdef _WIN32
    HANDLE H[64]; for (int t = 1; t < nt; t++) H[t] = CreateThread(NULL, 0, pk_job_run, &J[t], 0, NULL);
    pk_job_run(&J[0]); WaitForMultipleObjects((DWORD)(nt - 1), H + 1, TRUE, INFINITE); for (int t = 1; t < nt; t++) CloseHandle(H[t]);
#else
    pthread_t H[64]; for (int t = 1; t < nt; t++) pthread_create(&H[t], NULL, pk_job_run, &J[t]);
    pk_job_run(&J[0]); for (int t = 1; t < nt; t++) pthread_join(H[t], NULL);
#endif
}
#endif
