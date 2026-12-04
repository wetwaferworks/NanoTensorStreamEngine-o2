/* sn_engine.c - the SuperNemo engine: NTSE chat protocol v3 over sn_model (pure C, zero mutexes).
 *
 *   sn-engine --pack PREFIX [--shapes TSV] --config config.json --tokenizer tokenizer.json
 *             [--threads N] [--max-pos N] [--max-new N] [--think] [--below-normal]
 *             [--ask "text"]      one-shot: print the reply and the measured speed, no protocol
 *             [--no-dtc] [--dtc-force]       Dense Tensor Compute on the packed blocks (default: auto, where it pays)
 *             [--cache-mb N] [--gpu-cache-mb N]   hot-expert cache budgets in RAM / VRAM (default 1024 / 0; on the CPU
 *                                 lane the default 1024 steps down to 512 when that is what lets pinning fit; an explicit
 *                                 --cache-mb or ini cache_mb is used as given)
 *             [--spec] [--no-spec] [--draft-len K]   speculative decoding with the MTP head (greedy, token-identical; default on)
 *             [--gpu-experts] [--no-gpu-experts]   GPU expert stream (default: on whenever the CUDA lane is on): every
 *                                 routed expert goes to the card compressed, is expanded and computed there, and its
 *                                 slot is reused for the next token; --gpu-mb 0 --gpu-experts streams experts only
 *             [--no-prefetch]     stream: do not send the next MoE layer's likely experts early (default: on)
 *             [--no-pinned-cache] stream: keep the RAM expert cache in ordinary memory, copied through staging (default: pinned)
 *             [--no-slot-cap]     stream only (--gpu-mb 0): fill the card with slots instead of the 300-slot cap (default: capped)
 *             [--ini FILE]        read the [supernemo-tuning] section (dtc, cache_mb, gpu_cache_mb, spec, draft_len, gpu_experts,
 *                                 expert_prefetch, pinned_cache, stream_slot_cap);
 *                                 command-line flags win over the ini
 *
 * Speaks the same line protocol as nemo-engine (littlenemo/PROTOCOL.md): PROMPT, STOP, RESET, QUIT in;
 * READY, HW, PREFILL, LAYER, MOE, THINK/TOK, TICK, STATS, MEM, DONE out. MEDIA lines are refused with a
 * plain reason when the pack carries no vision tensors; images go through the RADIO tower (sn_vision) at PROMPT time. Greedy decoding, the same discipline as Little Nemo.
 * The chat template is the checkpoint's own (chat_template.jinja): ChatML with <think> handling.
 *
 * Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

#include "sn_model.h"
#include "sn_vision.h"
#include "sn_image.h"
#include "sn_engine.h"
#include "../../../main/littlenemo/src/pool.h"
#include "../../../main/littlenemo/src/tokenizer.h"

#if defined(_WIN32)
#include <conio.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
static long eng_getline(char **lineptr, size_t *n, FILE *stream) {
    if (!lineptr || !n) return -1;
    if (!*lineptr || *n == 0) { *n = 128; *lineptr = (char *)realloc(*lineptr, *n); if (!*lineptr) return -1; }
    size_t len = 0; int c;
    while ((c = fgetc(stream)) != EOF) {
        if (len + 2 > *n) { size_t n2 = *n * 2; char *nb = (char *)realloc(*lineptr, n2); if (!nb) return -1; *lineptr = nb; *n = n2; }
        (*lineptr)[len++] = (char)c;
        if (c == '\n') break;
    }
    if (len == 0) return -1;
    (*lineptr)[len] = '\0';
    return (long)len;
}
#define getline eng_getline
#else
#include <poll.h>
#endif

static double now_ms(void)
{
#if defined(_WIN32)
    static LARGE_INTEGER freq; LARGE_INTEGER t;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

static long peak_kb(void)
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return (long)(pmc.PeakWorkingSetSize / 1024);
    return 0;
#else
    FILE *f = fopen("/proc/self/status", "r"); if (!f) return 0;
    char line[256]; long kb = 0;
    while (fgets(line, sizeof line, f)) if (sscanf(line, "VmHWM: %ld kB", &kb) == 1) break;
    fclose(f); return kb;
#endif
}

#include "sn_engine_text.inc"

/* ---- engine state ---- */
#define MAX_MEDIA 8
typedef struct {
    int id, wp, hp, tokens;
    unsigned char *rgb; int w, h;
} media_t;

typedef struct {
    sn_model *m;
    sn_vision *vis;
    int max_patches, img_id;
    media_t media[MAX_MEDIA]; int n_media;
    nemo_tokenizer *tk;
    int max_new, max_pos, think_default, turns, pos;
    int eos_a, eos_b;
    int quiet;          /* --ask: no protocol lines */
    int spec_on, draft_len;   /* speculative decoding active / tokens drafted per cycle */
    char *pending_cmd;
    float *logits;
} engine;

/* SN_PROF: token text for the MTP miss lines (control characters shown as spaces) */
static void prof_tokname(void *u, int tok, char *buf, int len)
{
    char *piece = nemo_tokenizer_decode((nemo_tokenizer *)u, &tok, 1, 0);
    buf[0] = 0;
    if (!piece) return;
    snprintf(buf, (size_t)len, "%s", piece);
    for (char *q = buf; *q; q++) if ((unsigned char)*q < 32 || *q == '"') *q = ' ';
    free(piece);
}

static void on_layer_cb(void *u, int layer, char t)
{
    (void)u;
    printf("LAYER %d %s\n", layer, t == 'M' ? "mamba" : t == 'A' ? "attention" : "moe");
}

static void on_moe_cb(void *u, int layer, const int *ex, int k)
{
    (void)u;
    printf("MOE layer=%d experts=", layer);
    for (int i = 0; i < k; i++) printf("%s%d", i ? "%2C" : "", ex[i]);
    printf(" k=%d of=512\n", k);
}

static int poll_command(engine *e)
{
#if defined(_WIN32)
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE); DWORD avail = 0;
    DWORD type = (h == INVALID_HANDLE_VALUE) ? 0 : GetFileType(h);
    if (type == FILE_TYPE_PIPE) { if (!PeekNamedPipe(h, NULL, 0, NULL, &avail, NULL) || avail == 0) return 0; }
    else if (type == FILE_TYPE_CHAR) { if (!_kbhit()) return 0; }
    else return 0;
#else
    struct pollfd pfd; pfd.fd = 0; pfd.events = POLLIN;
    if (poll(&pfd, 1, 0) <= 0 || !(pfd.revents & POLLIN)) return 0;
#endif
    char *line = NULL; size_t cap = 0;
    if (getline(&line, &cap, stdin) < 0) { free(line); e->pending_cmd = NULL; return 0; }
    e->pending_cmd = line;
    return 1;
}

static int argmax(const float *l, int n)
{
    int b = 0; float v = l[0];
    for (int i = 1; i < n; i++) if (l[i] > v) { v = l[i]; b = i; }
    return b;
}

static void media_clear(engine *e)
{
    for (int i = 0; i < e->n_media; i++) free(e->media[i].rgb);
    e->n_media = 0;
}

static void engine_reset(engine *e) { sn_model_reset(e->m); e->turns = 0; e->pos = 0; media_clear(e); }

/* percent-decode in place (RFC 3986, UTF-8 bytes) */
static void pct_decode(char *s)
{
    char *o = s;
    while (*s) {
        if (*s == '%' && s[1] && s[2]) {
            char h[3] = { s[1], s[2], 0 }; char *end;
            long v = strtol(h, &end, 16);
            if (*end == 0) { *o++ = (char)v; s += 3; continue; }
        }
        *o++ = *s++;
    }
    *o = 0;
}
static void pct_encode(const char *in, char *out, size_t cap)
{
    size_t n = 0;
    for (; *in && n + 4 < cap; in++) {
        unsigned char c = (unsigned char)*in;
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '.' || c == '_' || c == '~') out[n++] = (char)c;
        else n += (size_t)sprintf(out + n, "%%%02X", c);
    }
    out[n] = 0;
}
static void media_err(int id, const char *reason)
{
    char q[512]; pct_encode(reason, q, sizeof q);
    printf("MEDIA_ERR id=%d reason=%s\n", id, q); fflush(stdout);
}

/* fopen that accepts UTF-8 paths on Windows (stbi in sn_image.c already does). */
static FILE *fopen_utf8(const char *path, const char *mode)
{
#if defined(_WIN32)
    wchar_t wpath[2048], wmode[16];
    if (!path || !mode) return NULL;
    if (!MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, 2048)) return NULL;
    if (!MultiByteToWideChar(CP_UTF8, 0, mode, -1, wmode, 16)) return NULL;
    return _wfopen(wpath, wmode);
#else
    return fopen(path, mode);
#endif
}

/* MEDIA id=<n> type=<image|video> mime=<m> bytes=<n> [w= h=] name=<pct> path=<pct> */
static void handle_media(engine *e, char *line)
{
    int id = 0; long bytes = -1; char type[16] = "", path[1100] = "";
    for (char *tok = strtok(line + 5, " "); tok; tok = strtok(NULL, " ")) {
        if (!strncmp(tok, "id=", 3)) id = atoi(tok + 3);
        else if (!strncmp(tok, "type=", 5)) { strncpy(type, tok + 5, sizeof type - 1); type[sizeof type - 1] = 0; }
        else if (!strncmp(tok, "bytes=", 6)) bytes = atol(tok + 6);
        else if (!strncmp(tok, "path=", 5)) { strncpy(path, tok + 5, sizeof path - 1); path[sizeof path - 1] = 0; pct_decode(path); }
    }
    if (!e->vis) { media_err(id, "this SuperNemo pack has no vision tensors; text only"); return; }
    if (strcmp(type, "image")) { media_err(id, "this engine accepts images only; video is not supported yet"); return; }
    if (e->n_media >= MAX_MEDIA) { media_err(id, "too many attachments for one turn (limit 8)"); return; }
    for (int i = 0; i < e->n_media; i++) if (e->media[i].id == id) { media_err(id, "duplicate attachment id"); return; }
    FILE *f = path[0] ? fopen_utf8(path, "rb") : NULL;
    if (!f) { media_err(id, "the file does not exist on the engine's machine (it needs a shared path)"); return; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); media_err(id, "the file does not exist on the engine's machine (it needs a shared path)"); return; }
#ifdef _WIN32
    __int64 sz = _ftelli64(f);
#else
    long sz = ftell(f);
#endif
    fclose(f);
    if (sz < 0 || (bytes >= 0 && sz != bytes)) { media_err(id, "the file size does not match bytes="); return; }
    media_t *mt = &e->media[e->n_media];
    memset(mt, 0, sizeof *mt);
    char why[256];
    if (sn_image_load(path, &mt->rgb, &mt->w, &mt->h, why, sizeof why) != 0) { media_err(id, why); return; }
    const sn_vgeom *vg = sn_vision_geom(e->vis);
    /* the checkpoint's own rule first (budget 13312 patches, at least 1024); only when the image itself is bigger than
     * this machine should chew on (--max-patches) is it planned again with the smaller budget (small images keep the
     * reference's scale-up to about 1024 patches) */
    sn_image_plan(mt->w, mt->h, vg->patch, vg->shuffle, 1024, 13312, &mt->wp, &mt->hp);
    long natural = (long)(mt->w / vg->patch + 1) * (long)(mt->h / vg->patch + 1);   /* about the image's own patch count */
    if (mt->wp * mt->hp > e->max_patches && natural > e->max_patches)
        sn_image_plan(mt->w, mt->h, vg->patch, vg->shuffle, 1024, e->max_patches > 64 ? e->max_patches : 64, &mt->wp, &mt->hp);
    mt->id = id; mt->tokens = mt->wp * mt->hp / (vg->shuffle * vg->shuffle);
    e->n_media++;
    printf("MEDIA_OK id=%d type=image tokens=%d\n", id, mt->tokens); fflush(stdout);
}

static int strip_tag(char *s, const char *tag)
{
    size_t tl = strlen(tag); int found = 0; char *p;
    while ((p = strstr(s, tag)) != NULL) { memmove(p, p + tl, strlen(p + tl) + 1); found = 1; }
    return found;
}

/* Feed an already-templated text through the model and generate. */
static int run_templated(engine *e, const char *text, int think_on, const float *embeds, int n_embeds)
{
    int V = sn_model_geom(e->m)->vocab;
    int cap_ids = (int)strlen(text) + 16;
    int *ids = (int *)malloc(sizeof(int) * (size_t)cap_ids);
    if (!ids) return -1;
    int n = nemo_tokenizer_encode(e->tk, text, ids, cap_ids);
    if (n <= 0) { free(ids); printf("ERROR prompt could not be tokenized\n"); fflush(stdout); return -1; }
    if (e->pos + n + 8 > e->max_pos) {
        free(ids); engine_reset(e);
        printf("ERROR the context is full (limit %d tokens); the conversation was reset, send your message again\n", e->max_pos);
        fflush(stdout); return -1;
    }
    double t0 = now_ms();
    /* batched, layer-major prefill: each weight matrix and each routed expert is read once per 128-token chunk */
    int *erow = (int *)malloc(sizeof(int) * (size_t)n);
    if (!erow) { free(ids); return -1; }
    int ei = 0;
    for (int i = 0; i < n; i++) erow[i] = (n_embeds > 0 && ids[i] == e->img_id && ei < n_embeds) ? ei++ : -1;
    int prc = sn_model_prefill(e->m, ids, erow, embeds, n, e->logits);
    free(erow);
    if (prc != 0) { free(ids); engine_reset(e); printf("ERROR forward pass failed during prompt; state reset\n"); fflush(stdout); return -1; }
    double prefill_ms = now_ms() - t0;
    unsigned long long io_pf_disk = 0, io_pf_pin = 0; sn_model_io_stats(e->m, &io_pf_disk, &io_pf_pin, NULL); unsigned long long io_pf_ops = sn_model_io_ops(e->m);
    e->pos += n;
    if (!e->quiet) { printf("PREFILL tokens=%d ms=%.0f tps=%.3f\n", n, prefill_ms, prefill_ms > 0 ? n / (prefill_ms / 1000.0) : 0.0); fflush(stdout); }
    free(ids);
    splitter sp; memset(&sp, 0, sizeof sp);
    sp.thinking = think_on ? 1 : 0;
    int generated = 0, stopped = 0;
    double gen_ms = 0.0;
    int done = 0;
    while (generated < e->max_new && !done) {
        int next = argmax(e->logits, V);
        if (next == e->eos_a || next == e->eos_b) {
            /* commit the end-of-message token so the state holds the whole reply */
            sn_model_step(e->m, next, NULL); e->pos++;
            break;
        }
        char *piece = nemo_tokenizer_decode(e->tk, &next, 1, 0);
        if (piece) { split_feed(&sp, piece); free(piece); }
        generated++;
        int room = e->max_new - generated, k = e->spec_on ? (e->draft_len < room ? e->draft_len : room) : 0;
        int acc[SN_NV], na = 0, rc;
        double t1 = now_ms();
        if (k >= 1) { rc = sn_model_spec_cycle(e->m, next, k, e->eos_a, e->eos_b, acc, e->logits); if (rc > 0) na = rc; }
        else rc = sn_model_step(e->m, next, e->logits);
        double ms = now_ms() - t1;
        gen_ms += ms; e->pos += 1 + na;
        if (rc < 0) { engine_reset(e); printf("ERROR forward pass failed during generation; state reset\n"); fflush(stdout); return -1; }
        int emitted = 1, first_tick = generated;
        for (int j = 0; j < na; j++) {
            if (acc[j] == e->eos_a || acc[j] == e->eos_b) { done = 1; break; }   /* the stop token is already committed */
            piece = nemo_tokenizer_decode(e->tk, &acc[j], 1, 0);
            if (piece) { split_feed(&sp, piece); free(piece); }
            generated++; emitted++;
        }
        if (!e->quiet)
            for (int j = 0; j < emitted; j++)       /* one TICK per emitted token; a cycle's time is shared evenly */
                printf("TICK mode=%s layer=%d next=-1 active=1 staged=0 tok=%d ms_tok=%.1f gbs=0\n", sp.thinking ? "thinking" : "answering", sn_model_geom(e->m)->n_layers - 1, first_tick + j, ms / emitted);
        fflush(stdout);
        if (e->pos + 2 >= e->max_pos) break;
        if (!e->quiet && poll_command(e)) {
            if (e->pending_cmd && strncmp(e->pending_cmd, "STOP", 4) == 0) { free(e->pending_cmd); e->pending_cmd = NULL; stopped = 1; break; }
            break;
        }
    }
    split_flush(&sp, 1);
    double total_ms = now_ms() - t0;
    printf("STATS tokens=%d ms=%.0f tps=%.4f ms_per_tok=%.1f gbs_avg=0 peak_mb=%.1f prompt_tokens=%d prompt_ms=%.0f prompt_tps=%.3f stopped=%d lane=%s gen_tps=%.4f ttft_ms=%.0f\n",
           generated, total_ms, gen_ms > 0 ? generated / (gen_ms / 1000.0) : 0.0, generated ? gen_ms / generated : 0.0,
           peak_kb() / 1024.0, n, prefill_ms, prefill_ms > 0 ? n / (prefill_ms / 1000.0) : 0.0, stopped, sn_model_accel(e->m),
           gen_ms > 0 ? generated / (gen_ms / 1000.0) : 0.0, prefill_ms);
    {
        sn_cache_stats cs; sn_model_cache_stats(e->m, &cs);
        long sc = 0, sd = 0, sa = 0; sn_model_spec_stats(e->m, &sc, &sd, &sa);
        if (e->spec_on) printf("SPEC cycles=%ld drafted=%ld accepted=%ld accept_rate=%.3f\n", sc, sd, sa, sd ? (double)sa / (double)sd : 0.0);
        if (cs.ram_budget || cs.gpu_bytes)
            printf("CACHE ram_hits=%llu gpu_hits=%llu misses=%llu admits=%llu evicts=%llu ram_mb=%.1f gpu_mb=%.1f experts=%d\n", (unsigned long long)cs.hits_ram, (unsigned long long)cs.hits_gpu, (unsigned long long)cs.misses, (unsigned long long)cs.admits, (unsigned long long)cs.evicts, cs.ram_bytes / 1048576.0, cs.gpu_bytes / 1048576.0, cs.ram_experts);
    }
    {   /* SN_XS_IOSTATS=1: engine-side byte counters (pack-file bytes vs pinned-RAM bytes), split at the end of prefill */
        const char *iv = getenv("SN_XS_IOSTATS");
        if (iv && !strcmp(iv, "1")) {
            unsigned long long d = 0, q = 0, pr = 0; sn_model_io_stats(e->m, &d, &q, &pr);
            unsigned long long ops = sn_model_io_ops(e->m);
            printf("IO disk_bytes=%llu pin_bytes=%llu prefill_disk_bytes=%llu prefill_pin_bytes=%llu decode_disk_bytes=%llu decode_pin_bytes=%llu prefill_read_calls=%llu decode_read_calls=%llu pinned_mb=%.1f disk_per_prompt_tok=%.0f disk_per_gen_tok=%.0f\n",
                   d, q, io_pf_disk, io_pf_pin, d - io_pf_disk, q - io_pf_pin, io_pf_ops, ops - io_pf_ops, pr / 1048576.0,
                   n ? (double)io_pf_disk / n : 0.0, generated ? (double)(d - io_pf_disk) / generated : 0.0);
        }
    }
    {
        sn_xs_info xi; sn_model_gpu_experts_info(e->m, &xi);
        if (xi.slots) fprintf(stderr, "GPUX on=%d slots=%d slot_hits=%llu loads=%llu mb_sent=%.1f decode_experts=%llu prefill_experts=%llu dense_prefill=%llu direct=%llu prefetch_sent=%llu prefetch_right=%llu pinned_cache_mb=%.0f\n",
                              xi.on, xi.slots, (unsigned long long)xi.hits, (unsigned long long)xi.loads, xi.bytes_up / 1048576.0,
                              (unsigned long long)xi.experts_dtc, (unsigned long long)xi.experts_gemm, (unsigned long long)xi.dense_gemm,
                              (unsigned long long)xi.direct, (unsigned long long)xi.pf_sent, (unsigned long long)xi.pf_right, xi.pool_bytes / 1048576.0);
    }
    if (getenv("SN_PROF")) sn_model_prof_report(e->m, stderr, prof_tokname, e->tk);
    printf("MEM peak_mb=%.1f\n", peak_kb() / 1024.0);
    e->turns++;
    printf("DONE\n");
    fflush(stdout);
    return 0;
}

static void run_turn(engine *e, const char *user_text)
{
    size_t ul = strlen(user_text);
    char *u = (char *)malloc(ul + 1), *tpl = (char *)malloc(ul + 512);
    if (!u || !tpl) { free(u); free(tpl); printf("ERROR out of memory\n"); fflush(stdout); return; }
    memcpy(u, user_text, ul + 1);
    int think_on = e->think_default;
    if (strip_tag(u, "/no_think")) think_on = 0; else if (strip_tag(u, "/think")) think_on = 1;
    char *b = u; while (*b == ' ' || *b == '\t' || *b == '\n') b++;
    size_t L = strlen(b); while (L && (b[L - 1] == ' ' || b[L - 1] == '\t' || b[L - 1] == '\n')) b[--L] = 0;
    if (L == 0 && e->n_media == 0) { free(u); free(tpl); printf("ERROR empty prompt\n"); fflush(stdout); return; }
    /* Images first, then the text (chat_template.jinja render_content). Each <image> placeholder becomes
     * <img> + one <image> token per projected patch group + </img>, as the checkpoint's processor does. */
    const sn_vgeom *vg = e->vis ? sn_vision_geom(e->vis) : NULL;
    int Hh = sn_model_geom(e->m)->hidden;
    size_t need = ul + 1024, total_tok = 0;
    for (int k = 0; k < e->n_media; k++) { need += 64 + (size_t)e->media[k].tokens * 8; total_tok += (size_t)e->media[k].tokens; }
    free(tpl); tpl = (char *)malloc(need);
    float *embeds = NULL;
    if (!tpl) { free(u); media_clear(e); printf("ERROR out of memory\n"); fflush(stdout); return; }
    if (e->n_media > 0) {
        embeds = (float *)malloc(total_tok * (size_t)Hh * sizeof(float));
        if (!embeds) { free(u); free(tpl); media_clear(e); printf("ERROR out of memory for image embeddings\n"); fflush(stdout); return; }
        size_t at = 0;
        for (int k = 0; k < e->n_media; k++) {
            media_t *mt = &e->media[k];
            const float mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f }, sd[3] = { 0.26862954f, 0.26130258f, 0.27577711f };
            double t0 = now_ms();
            float *pix = sn_image_prepare(mt->rgb, mt->w, mt->h, mt->wp, mt->hp, vg->patch, mean, sd);
            int rc = pix ? sn_vision_embed(e->vis, pix, mt->hp * vg->patch, mt->wp * vg->patch, embeds + at * (size_t)Hh) : -1;
            free(pix);
            if (rc != 0) { free(u); free(tpl); free(embeds); media_clear(e); printf("ERROR the vision tower failed on an image\n"); fflush(stdout); return; }
            at += (size_t)mt->tokens;
            printf("EXPAND tensor=vision.%d ms=%.0f tokens=%d\n", mt->id, now_ms() - t0, mt->tokens);
            fflush(stdout);
        }
    }
    size_t w = 0;
    w += (size_t)sprintf(tpl + w, "%s<|im_start|>user\n", e->turns == 0 ? "<|im_start|>system\n<|im_end|>\n" : "\n");
    for (int k = 0; k < e->n_media; k++) {
        if (e->n_media > 1) w += (size_t)sprintf(tpl + w, "<image %d>", k + 1);
        w += (size_t)sprintf(tpl + w, "<img>");
        for (int t = 0; t < e->media[k].tokens; t++) { memcpy(tpl + w, "<image>", 7); w += 7; }
        w += (size_t)sprintf(tpl + w, "</img>");
    }
    w += (size_t)sprintf(tpl + w, "%s<|im_end|>\n<|im_start|>assistant\n%s", b, think_on ? "<think>\n" : "<think></think>");
    run_templated(e, tpl, think_on, embeds, (int)total_tok);
    free(embeds);
    media_clear(e);
    free(u); free(tpl);
}

/* [supernemo-tuning] keys: dtc (off|auto|force), cache_mb, gpu_cache_mb, spec (0|1), draft_len, gpu_experts (0|1),
 * expert_prefetch, pinned_cache, stream_slot_cap (0|1; xopt[0..2]) */
static void read_ini(const char *path, int *dtc, long *cache_mb, long *gpu_cache_mb, int *spec, int *draft, int *gpu_experts, int *xopt)
{
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "sn-engine: cannot read ini %s\n", path); return; }
    char line[512]; int in = 0;
    while (fgets(line, sizeof line, f)) {
        char *p = line; while (*p == ' ' || *p == '\t') p++;
        size_t L = strlen(p); while (L && (p[L - 1] == '\n' || p[L - 1] == '\r' || p[L - 1] == ' ' || p[L - 1] == '\t')) p[--L] = 0;
        if (!*p || *p == ';' || *p == '#') continue;
        if (*p == '[') { in = !strcmp(p, "[supernemo-tuning]"); continue; }
        if (!in) continue;
        char *eq = strchr(p, '='); if (!eq) continue;
        *eq = 0; char *v = eq + 1; while (*v == ' ' || *v == '\t') v++;
        size_t kl = strlen(p); while (kl && (p[kl - 1] == ' ' || p[kl - 1] == '\t')) p[--kl] = 0;
        int on = !strcmp(v, "1") || !strcmp(v, "on") || !strcmp(v, "yes") || !strcmp(v, "true");
        if (!strcmp(p, "dtc")) *dtc = !strcmp(v, "off") || !strcmp(v, "0") ? 0 : !strcmp(v, "force") || !strcmp(v, "2") ? 2 : 1;
        else if (!strcmp(p, "cache_mb")) *cache_mb = atol(v);
        else if (!strcmp(p, "gpu_cache_mb")) *gpu_cache_mb = atol(v);
        else if (!strcmp(p, "spec")) *spec = on;
        else if (!strcmp(p, "draft_len")) *draft = atoi(v);
        else if (!strcmp(p, "gpu_experts")) *gpu_experts = on;
        else if (!strcmp(p, "expert_prefetch")) xopt[0] = on;
        else if (!strcmp(p, "pinned_cache")) xopt[1] = on;
        else if (!strcmp(p, "stream_slot_cap")) xopt[2] = on;
    }
    fclose(f);
}

/* One protocol command for main's loop. Returns 1 on QUIT. */
static int engine_cmd(void *ctx, char *line, size_t L)
{
    engine *e = (engine *)ctx;
    if (!strncmp(line, "QUIT", 4)) return 1;
    else if (!strncmp(line, "RESET", 5)) { engine_reset(e); printf("DONE\n"); fflush(stdout); }
    else if (!strncmp(line, "STOP", 4)) { /* nothing running */ }
    else if (!strncmp(line, "MEDIA", 5)) handle_media(e, line);
    else if (!strncmp(line, "FRAME", 5)) { /* ignored */ }
    else if (!strncmp(line, "PROMPT ", 7)) { unescape(line + 7); run_turn(e, line + 7); }
    else if (L > 0) { printf("ERROR unknown command\n"); fflush(stdout); }
    return 0;
}

/* The command loop (sn_engine.h). The line buffer is freed and its capacity reset after every command, so a
 * command adopted from *pending never inherits a stale capacity (Archie's round 7 review). */
int sn_cmd_loop(FILE *in, char **pending, sn_cmd_fn handle, void *ctx)
{
    char *line = NULL; size_t cap = 0;
    for (;;) {
        if (*pending) { line = *pending; *pending = NULL; }
        else {
            if (getline(&line, &cap, in) < 0) break;
        }
        size_t L = strlen(line); while (L && (line[L - 1] == '\n' || line[L - 1] == '\r')) line[--L] = 0;
        int stop = handle(ctx, line, L);
        free(line);
        line = NULL;
        cap = 0;
        if (stop) break;
    }
    free(line);
    return 0;
}

#ifndef SN_ENGINE_NO_MAIN
int main(int argc, char **argv)
{
    const char *pack = NULL, *shapes = NULL, *config = NULL, *tokf = NULL, *ask = NULL;
    int threads = 0, max_pos = 4096, max_new = 256, think = 0, below = 0, max_patches = 1024, no_vision = 0, gpu_mb = 0;
    int dtc = 1, spec = 1, draft_len = 3, gpu_experts = -1; long cache_mb = -1, gpu_cache_mb = 0;
    int xopt[3] = { 1, 1, 1 };   /* stream speed-ups: early fetch, pinned RAM cache, stream-only slot cap */
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], "--ini")) read_ini(argv[i + 1], &dtc, &cache_mb, &gpu_cache_mb, &spec, &draft_len, &gpu_experts, xopt);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--pack") && i + 1 < argc) pack = argv[++i];
        else if (!strcmp(argv[i], "--shapes") && i + 1 < argc) shapes = argv[++i];
        else if (!strcmp(argv[i], "--config") && i + 1 < argc) config = argv[++i];
        else if (!strcmp(argv[i], "--tokenizer") && i + 1 < argc) tokf = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-pos") && i + 1 < argc) max_pos = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-new") && i + 1 < argc) max_new = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ask") && i + 1 < argc) ask = argv[++i];
        else if (!strcmp(argv[i], "--max-patches") && i + 1 < argc) max_patches = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-vision")) no_vision = 1;
        else if (!strcmp(argv[i], "--gpu-mb") && i + 1 < argc) gpu_mb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ini") && i + 1 < argc) i++;
        else if (!strcmp(argv[i], "--no-dtc")) dtc = 0;
        else if (!strcmp(argv[i], "--dtc-force")) dtc = 2;
        else if (!strcmp(argv[i], "--cache-mb") && i + 1 < argc) cache_mb = atol(argv[++i]);
        else if (!strcmp(argv[i], "--gpu-cache-mb") && i + 1 < argc) gpu_cache_mb = atol(argv[++i]);
        else if (!strcmp(argv[i], "--spec")) spec = 1;
        else if (!strcmp(argv[i], "--no-spec")) spec = 0;
        else if (!strcmp(argv[i], "--draft-len") && i + 1 < argc) draft_len = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gpu-experts")) gpu_experts = 1;
        else if (!strcmp(argv[i], "--no-gpu-experts")) gpu_experts = 0;
        else if (!strcmp(argv[i], "--no-prefetch")) xopt[0] = 0;
        else if (!strcmp(argv[i], "--prefetch")) xopt[0] = 1;
        else if (!strcmp(argv[i], "--no-pinned-cache")) xopt[1] = 0;
        else if (!strcmp(argv[i], "--pinned-cache")) xopt[1] = 1;
        else if (!strcmp(argv[i], "--no-slot-cap")) xopt[2] = 0;
        else if (!strcmp(argv[i], "--slot-cap")) xopt[2] = 1;
        else if (!strcmp(argv[i], "--think")) think = 1;
        else if (!strcmp(argv[i], "--below-normal")) below = 1;
        else if (!strcmp(argv[i], "--chat") || !strcmp(argv[i], "--serve-stdio")) { /* accepted for GUI parity */ }
        else { fprintf(stderr, "sn-engine: unknown argument %s\n", argv[i]); return 2; }
    }
    /* Default RAM expert cache 1024 MB; when pinning would not fit with it, the model may step it down to 512 MB (JD,
     * 2026-12-01). An explicit --cache-mb or ini cache_mb (including 0) is used as given, with no step-down. */
    const int cache_default = cache_mb < 0;
    if (cache_default) cache_mb = 1024;
    if (!pack || !config || !tokf) {
        fprintf(stderr, "usage: sn-engine --pack PREFIX [--shapes TSV] --config config.json --tokenizer tokenizer.json [--threads N] [--max-pos N] [--max-new N] [--think] [--below-normal] [--ask TEXT]\n  tuning: [--no-dtc|--dtc-force] [--cache-mb N] [--gpu-cache-mb N] [--spec|--no-spec] [--draft-len K] [--gpu-experts|--no-gpu-experts] [--no-prefetch] [--no-pinned-cache] [--no-slot-cap] [--ini FILE]\n");
        return 2;
    }
#if defined(_WIN32)
    if (below) SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
#else
    (void)below;
#endif
    char shapes_buf[1200];
    if (!shapes) { snprintf(shapes_buf, sizeof shapes_buf, "%s.shapes.tsv", pack); shapes = shapes_buf; }
    engine e; memset(&e, 0, sizeof e);
    e.max_new = max_new; e.max_pos = max_pos; e.think_default = think; e.quiet = ask != NULL;
    e.tk = nemo_tokenizer_load(tokf);
    if (!e.tk) { fprintf(stderr, "sn-engine: cannot load tokenizer %s\n", tokf); return 1; }
    e.eos_a = nemo_tokenizer_special(e.tk, "<|im_end|>");
    e.eos_b = nemo_tokenizer_special(e.tk, "</s>");
    if (e.eos_b < 0) e.eos_b = e.eos_a;
    /* The PIN default counts the RAM expert cache, and is off when the CUDA lane is planned */
    sn_model_pin_plan(cache_mb > 0 ? (long long)cache_mb << 20 : 0, gpu_mb > 0 || gpu_experts == 1);
    sn_model_pin_step(cache_default ? 512ll << 20 : 0);
    e.m = sn_model_open(pack, shapes, config, max_pos, threads);
    if (!e.m) return 1;
    long cache_req = cache_mb;
    if (cache_default && cache_mb > 0) cache_mb = (long)(sn_model_pin_reserve_used() >> 20);
    const sn_geom *g = sn_model_geom(e.m);
    e.logits = (float *)malloc((size_t)g->vocab * 4);
    if (!e.logits) return 1;
    if (gpu_mb > 0 || gpu_experts == 1) {
        char gwhy[400] = "";
        int nres = sn_model_cuda(e.m, (long long)gpu_mb << 20, gwhy, sizeof gwhy);
        if (nres < 0) fprintf(stderr, "sn-engine: CUDA lane off: %s\n", gwhy);
        else fprintf(stderr, "sn-engine: CUDA lane on %s: %d tensors, %.0f MB resident\n", sn_model_gpu_name(e.m), nres, sn_model_gpu_bytes(e.m) / 1048576.0);
    }
    sn_model_set_dtc(e.m, dtc);
    if (cache_mb > 0 || gpu_cache_mb > 0) {
        char cwhy[400] = "";
        if (sn_model_cache(e.m, (long long)cache_mb << 20, (long long)gpu_cache_mb << 20, cwhy, sizeof cwhy) != 0) fprintf(stderr, "sn-engine: expert cache: %s\n", cwhy);
        else {
            sn_cache_stats cs; sn_model_cache_stats(e.m, &cs);
            if (cache_mb > 0)
                fprintf(stderr, "sn-engine: expert cache on: RAM %ld MB%s%s%s\n", cache_mb,
                        cache_mb != cache_req ? " (default 1024 MB stepped down so pinning fits)" : "",
                        gpu_cache_mb ? (cwhy[0] ? ", VRAM tier off: " : ", VRAM tier on, ") : "",
                        gpu_cache_mb && cwhy[0] ? cwhy : (gpu_cache_mb ? "requested" : ""));
            else if (gpu_cache_mb > 0)
                fprintf(stderr, "sn-engine: expert cache: RAM off, VRAM tier %s%s\n",
                        cwhy[0] ? "off: " : "on", cwhy[0] ? cwhy : "");
        }
    }
    if (gpu_experts != 0 && (gpu_mb > 0 || gpu_experts == 1)) {
        char xwhy[600] = "";
        sn_model_stream_options(e.m, xopt[0], xopt[1], xopt[2]);
        if (sn_model_gpu_experts(e.m, 1, xwhy, sizeof xwhy) != 0) fprintf(stderr, "sn-engine: GPU expert stream off: %s\n", xwhy);
        else {
            sn_xs_info xi; sn_model_gpu_experts_info(e.m, &xi);
            fprintf(stderr, "sn-engine: GPU expert stream on: %d expert slots%s (%.0f MB VRAM, %.2f MB each), %d pinned staging buffers (%.0f MB RAM), %.0f MB work buffers; sized from %s\n",
                    xi.slots, xi.capped ? " (stream-only cap)" : "", xi.vram_bytes / 1048576.0, xi.slot_bytes / 1048576.0, xi.stage, xi.pinned_bytes / 1048576.0, xi.work_bytes / 1048576.0, xi.sized_by);
            fprintf(stderr, "sn-engine: stream speed-ups: early fetch %s, pinned RAM cache %s, stream-only slot cap %s\n",
                    xopt[0] ? "on" : "off", xopt[1] ? "on" : "off", xopt[2] ? "on" : "off");
        }
    }
    if (spec) {
        if (draft_len < 1) draft_len = 1;
        if (draft_len > SN_NV - 1) draft_len = SN_NV - 1;
        if (sn_model_mtp_enable(e.m, 1) == 0) { e.spec_on = 1; e.draft_len = draft_len; fprintf(stderr, "sn-engine: speculative decoding on (MTP head, draft %d)\n", draft_len); }
        else fprintf(stderr, "sn-engine: speculative decoding off: this pack has no usable MTP head\n");
    }
    e.max_patches = max_patches;
    e.img_id = nemo_tokenizer_special(e.tk, "<image>");
    if (!no_vision && !ask) {
        sn_vgeom vg;
        if (e.img_id >= 0 && sn_vgeom_load(&vg, config, g->hidden) == 0) {
            e.vis = sn_vision_open(sn_model_pack(e.m), sn_model_pool(e.m), sn_model_threads(e.m), &vg);
            if (!e.vis) fprintf(stderr, "sn-engine: vision tower not available; text only\n");
        }
    }
    int cores = nemo_cores();
    if (!e.quiet) sn_model_set_hooks(e.m, on_layer_cb, on_moe_cb, NULL);
    printf("READY nemo-engine 3 model=SuperNemo weights=packed layers=%d cores=%d threads=%d mode=custom simd=0 accel=%s chat=1 think=%d moe=%d%s\n",
           g->n_layers, cores, sn_model_threads(e.m), sn_model_accel(e.m), think, g->moe_experts, e.vis ? " media=image" : "");
    printf("HW cores=%d threads=%d accel=%s\n", cores, sn_model_threads(e.m), sn_model_accel(e.m));
    fflush(stdout);
    if (ask) run_turn(&e, ask);
    else sn_cmd_loop(stdin, &e.pending_cmd, engine_cmd, &e);
    media_clear(&e);
    sn_vision_close(e.vis);
    sn_model_close(e.m);
    free(e.logits);
    nemo_tokenizer_free(e.tk);
    return 0;
}
#endif /* SN_ENGINE_NO_MAIN */
