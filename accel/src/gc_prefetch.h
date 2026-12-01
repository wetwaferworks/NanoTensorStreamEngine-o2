/* gc_prefetch.h - one reader thread that loads the next tensor while the current one converts (CUDA-lane builds of
 * nq2_uconv and pk_mconv). Fork/join only, no mutexes and no shared writes: the main thread hands a slot to the
 * reader with gc_pf_start and does not touch it again until gc_pf_join returns. The reader runs the same load
 * function the serial path calls, so the floats (and the norm summed over them, in the same order) are the same;
 * only the moment they are read moves earlier. Costs one more tensor in RAM while both are held (at most about
 * 406 MB fp32 + 203 MB bf16 staging on Little Nemo's largest tensor). --no-prefetch turns it off.
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#ifndef GC_PREFETCH_H
#define GC_PREFETCH_H
#ifdef _WIN32
#include <windows.h>
typedef HANDLE gc_thr;
#else
#include <pthread.h>
typedef pthread_t gc_thr;
#endif
typedef struct { void (*fn)(void *); void *ctx; gc_thr h; int live; } gc_pf;
#ifdef _WIN32
static DWORD WINAPI gc_pf_run(LPVOID p) { gc_pf *q = (gc_pf *)p; q->fn(q->ctx); return 0; }
#else
static void *gc_pf_run(void *p) { gc_pf *q = (gc_pf *)p; q->fn(q->ctx); return NULL; }
#endif
/* runs fn(ctx) on the reader thread; if the thread cannot start, runs it here (same result, no overlap) */
static void gc_pf_start(gc_pf *q, void (*fn)(void *), void *ctx) {
    q->fn = fn; q->ctx = ctx; q->live = 0;
#ifdef _WIN32
    q->h = CreateThread(NULL, 0, gc_pf_run, q, 0, NULL); if (q->h) { SetThreadPriority(q->h, GetThreadPriority(GetCurrentThread())); q->live = 1; }
#else
    if (pthread_create(&q->h, NULL, gc_pf_run, q) == 0) q->live = 1;
#endif
    if (!q->live) fn(ctx);
}
static void gc_pf_join(gc_pf *q) {
    if (!q->live) return;
#ifdef _WIN32
    WaitForSingleObject(q->h, INFINITE); CloseHandle(q->h);
#else
    pthread_join(q->h, NULL);
#endif
    q->live = 0;
}
#endif
