/* ntse_speed.h - the speed-ups every NTSE engine takes, in one place.
 *
 * JD's rule: a speed-up that is verified bit-identical (or hash-stable across thread counts) is ON by
 * default and has an off switch. This header is where those defaults and switches are written down, so
 * the Glimmer engine, the Nemotron engines (Little Nemo, SuperNemo) and anything that launches them
 * (Tensor Pets, Bolt PCHIE) read the same numbers instead of each keeping a copy.
 *
 * It holds no code that touches a model: the defaults as macros, the spelling of every switch, and one
 * function that prints the resolved settings as a single log line (so a run's log says what it ran with).
 * An engine includes this, starts its own settings from the NTSE_DEFAULT_* values, handles the switches
 * it has, and prints the line once after its arguments are parsed.
 *
 * Speed-ups and their off switches (an engine takes the ones that apply to its weight format):
 *   Dense Tensor Compute, Lane 1 (U8 packs)   --no-dtc
 *   GPU stream, CUDA then Vulkan then CPU     --no-gpu-stream  (--gpu-stream-backend auto|cuda|vk picks one)
 *   next-sweep read-ahead on the GPU stream   --no-readahead
 *   second-drive mirror reads, auto depth 3   --mirror-auto 0  (--mirror-share N goes back to a fixed split)
 *   16 MB CPU read chunks                     --cpu-chunk-mb 4
 *   16 MB stream reader chunks                --reader-chunk-mb N
 *   drafted tokens, up to 4                   --no-spec
 *   fused U-pack kernels                      --no-fused
 *   direct (unbuffered) reads                 --no-direct-io
 *   conversation reuse between runs           --kv FILE gives the file; the engine reuses what it can
 *   Lane 1 summation order is fixed by the format, not a flag: every backend gives the same bits,
 *   except NaN: a NaN matches by class, not by bit pattern, so hashes match only on NaN-free outputs.
 * All of them are exact: the same weights, the same math, the same order, so no switch changes a result
 * except --no-dtc (it goes back to the fused sequence, whose hashes differ from Lane 1 by design).
 *
 * MIT License, (c) 2026 Jaydee Wetwork / Wet Wafer Works. Direction by JD; written by Cortana. */
#ifndef NTSE_SPEED_H
#define NTSE_SPEED_H
#include <stdio.h>

/* ---- the defaults ---- */
#define NTSE_DEFAULT_DTC              1    /* Lane 1 on U8 packs; U4 and U6 take the fused path */
#define NTSE_DEFAULT_GPU_STREAM       1    /* auto: CUDA, then Vulkan, then the CPU path */
#define NTSE_DEFAULT_READAHEAD        1
#define NTSE_DEFAULT_MIRROR_AUTO      3    /* Keyes, Dec 7: 5.31 s/token against 9.39 with a fixed 1-in-8 split */
#define NTSE_DEFAULT_CPU_CHUNK_MB     16   /* Keyes, Dec 7: 8.13 s/token against 12.20 with 4 MB, same hashes */
#define NTSE_DEFAULT_READER_CHUNK_MB  16   /* stream reader; 4 and 16 were a tie within noise */
#define NTSE_DEFAULT_READER_QD        4
#define NTSE_DEFAULT_SPEC_K           4    /* drafted tokens per pass; 0 turns them off */
#define NTSE_DEFAULT_FUSED            1
#define NTSE_DEFAULT_DIRECT_IO        1

/* ---- one settings record an engine can fill and print ---- */
typedef struct {
    int dtc;                 /* 0/1 */
    const char *stream;      /* "auto", "cuda", "vk", "off", or "cpu-fallback" (wanted, but no backend came up) */
    int readahead;           /* 0/1 */
    int mirror_auto;         /* 0 = fixed split or no mirror */
    int cpu_chunk_mb;
    int reader_chunk_mb;
    int spec_k;
    int fused, direct_io;
    const char *kv;          /* path, or NULL */
} ntse_speed_settings;

static inline void ntse_speed_defaults(ntse_speed_settings *s) {
    s->dtc = NTSE_DEFAULT_DTC;
    s->stream = NTSE_DEFAULT_GPU_STREAM ? "auto" : "off";
    s->readahead = NTSE_DEFAULT_READAHEAD;
    s->mirror_auto = NTSE_DEFAULT_MIRROR_AUTO;
    s->cpu_chunk_mb = NTSE_DEFAULT_CPU_CHUNK_MB;
    s->reader_chunk_mb = NTSE_DEFAULT_READER_CHUNK_MB;
    s->spec_k = NTSE_DEFAULT_SPEC_K;
    s->fused = NTSE_DEFAULT_FUSED;
    s->direct_io = NTSE_DEFAULT_DIRECT_IO;
    s->kv = NULL;
}

/* One line, always the same shape, so a log (or a launcher reading it) can find it:
 *   speed-ups: dtc=on stream=auto readahead=on mirror-auto=3 cpu-chunk=16MB reader-chunk=16MB spec=4 fused=on direct-io=on kv=off
 * The switches that turn each one off are listed in the header comment above. */
static inline void ntse_speed_print(FILE *f, const ntse_speed_settings *s) {
    fprintf(f, "speed-ups: dtc=%s stream=%s readahead=%s mirror-auto=%d cpu-chunk=%dMB reader-chunk=%dMB spec=%d fused=%s direct-io=%s kv=%s\n",
            s->dtc ? "on" : "off", s->stream ? s->stream : "off", s->readahead ? "on" : "off", s->mirror_auto,
            s->cpu_chunk_mb, s->reader_chunk_mb, s->spec_k, s->fused ? "on" : "off", s->direct_io ? "on" : "off",
            s->kv ? s->kv : "off");
}
#endif