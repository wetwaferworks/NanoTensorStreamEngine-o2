/* ================= sealed-block KV file (opt-in, lossy) =================
 * --kv-seal 8|4 writes the kept keys and values in sealed blocks, after
 * SealKV (Yang, Dao, Netravali, Saha and Balin, arXiv 2612.02036): a block
 * of 16 positions is coded only once all 16 have arrived; each block keeps
 * its own per-channel mean, which is subtracted before coding; the newest
 * positions (the unsealed tail) stay exact. The codes here are plain
 * per-channel scalar codes, not SealKV's trellis codes. The values are
 * widened back to fp32 on load (this engine has no fused dequant-attention:
 * attention over a short chat is a tiny share of a token here). Lossy, so
 * it is off by default; without it the file is the exact NTSEKV1 format. */
#define KVS_B 16
static int kv_save_sealed(const char *path, const model *M, const prompt_t *P, int bits) {
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb"); if (!f) return -1;
    uint64_t h = 1469598103934665603ull, gen = M->have_pack ? M->pk.gen : 0;
    int32_t hdr[5] = { M->have_pack ? M->pk.bits : 16, P->n, LAYERS, KVDIM, bits };
    const char magic[8] = "NTSEKV2";
    int ok = 1, qmax = bits == 4 ? 7 : 127, nb = P->n / KVS_B;
    float mean[KVDIM], sc[KVDIM]; int8_t code[KVS_B * KVDIM];
#define KVW(ptr, sz) do { if (fwrite((ptr), 1, (sz), f) != (size_t)(sz)) ok = 0; h = kv_fnv(h, (ptr), (sz)); } while (0)
    KVW(magic, 8); KVW(&gen, 8); KVW(hdr, sizeof hdr); KVW(P->ids, (size_t)P->n * sizeof(int32_t));
    for (int L = 0; L < LAYERS; L++)
        for (int w = 0; w < 2; w++) {
            const float *src = w ? P->vc[L] : P->kc[L];
            for (int b = 0; b < nb; b++) {
                const float *blk = src + (size_t)b * KVS_B * KVDIM;
                for (int c = 0; c < KVDIM; c++) {
                    double m = 0; for (int t = 0; t < KVS_B; t++) m += blk[t * KVDIM + c];
                    mean[c] = (float)(m / KVS_B);
                    float mx = 0; for (int t = 0; t < KVS_B; t++) { float r = fabsf(blk[t * KVDIM + c] - mean[c]); if (r > mx) mx = r; }
                    sc[c] = mx > 0 ? mx / qmax : 1.0f;
                    for (int t = 0; t < KVS_B; t++) {
                        long q = lrintf((blk[t * KVDIM + c] - mean[c]) / sc[c]);
                        code[t * KVDIM + c] = (int8_t)(q > qmax ? qmax : q < -qmax ? -qmax : q);
                    }
                }
                KVW(mean, sizeof mean); KVW(sc, sizeof sc);
                if (bits == 4) {   /* two codes a byte */
                    uint8_t pk[KVS_B * KVDIM / 2];
                    for (int i = 0; i < KVS_B * KVDIM; i += 2) pk[i / 2] = (uint8_t)((code[i] + 8) | ((code[i + 1] + 8) << 4));
                    KVW(pk, sizeof pk);
                } else KVW(code, sizeof code);
            }
            KVW(src + (size_t)nb * KVS_B * KVDIM, (size_t)(P->n - nb * KVS_B) * KVDIM * sizeof(float));
        }
#undef KVW
    if (fwrite(&h, 8, 1, f) != 1) ok = 0;
    if (fclose(f)) ok = 0;
    if (!ok) { remove(tmp); return -1; }
#ifdef _WIN32
    if (!MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING)) { remove(tmp); return -1; }
#else
    if (rename(tmp, path)) { remove(tmp); return -1; }
#endif
    return 0;
}
static int kv_load_sealed(const char *path, const model *M, prompt_t *P) {
    FILE *f = fopen(path, "rb"); if (!f) return 0;
    fseek(f, 0, SEEK_END); long long sz = ftello(f); fseek(f, 0, SEEK_SET);
    if (sz < 48 || sz > ((long long)1 << 31)) { fclose(f); return 0; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return 0; }
    fclose(f);
    int reuse = 0; uint64_t gen, h, want = M->have_pack ? M->pk.gen : 0; int32_t hdr[5];
    memcpy(&gen, buf + 8, 8); memcpy(hdr, buf + 16, sizeof hdr);
    int n = hdr[1], bits = hdr[4], nb = n > 0 ? n / KVS_B : 0;
    size_t blkb = (size_t)2 * KVDIM * 4 + (bits == 4 ? KVS_B * KVDIM / 2 : KVS_B * KVDIM);
    size_t per = (size_t)nb * blkb + (size_t)(n - nb * KVS_B) * KVDIM * 4;
    size_t need = 36 + (size_t)(n > 0 ? n : 0) * 4 + (size_t)LAYERS * 2 * per + 8;
    if (memcmp(buf, "NTSEKV2", 8) || gen != want || hdr[0] != (M->have_pack ? M->pk.bits : 16) || hdr[2] != LAYERS || hdr[3] != KVDIM
        || (bits != 4 && bits != 8) || n < 1 || n > MAXPOS || (size_t)sz != need) goto done;
    memcpy(&h, buf + need - 8, 8);
    if (kv_fnv(1469598103934665603ull, buf, need - 8) != h) goto done;
    const int32_t *ids = (const int32_t *)(buf + 36);
    while (reuse < n && reuse < P->n && ids[reuse] == P->ids[reuse]) reuse++;
    if (reuse >= P->n) reuse = P->n - 1;
    if (reuse < 0) reuse = 0;
    const uint8_t *p = buf + 36 + (size_t)n * 4;
    for (int L = 0; L < LAYERS; L++)
        for (int w = 0; w < 2; w++) {
            float *dst = w ? P->vc[L] : P->kc[L];
            float tmpv[KVS_B * KVDIM];
            for (int b = 0; b < nb; b++) {
                const float *mean = (const float *)p, *sc = (const float *)(p + KVDIM * 4);
                const uint8_t *cd = p + 2 * KVDIM * 4;
                for (int i = 0; i < KVS_B * KVDIM; i++) {
                    int q = bits == 4 ? (int)((cd[i / 2] >> ((i & 1) * 4)) & 15) - 8 : (int)(int8_t)cd[i];
                    tmpv[i] = mean[i % KVDIM] + sc[i % KVDIM] * (float)q;
                }
                int t0 = b * KVS_B;
                for (int t = 0; t < KVS_B; t++) if (t0 + t < reuse) memcpy(dst + (size_t)(t0 + t) * KVDIM, tmpv + t * KVDIM, KVDIM * 4);
                p += blkb;
            }
            int tail = n - nb * KVS_B;
            for (int t = 0; t < tail; t++) if (nb * KVS_B + t < reuse) memcpy(dst + (size_t)(nb * KVS_B + t) * KVDIM, p + (size_t)t * KVDIM * 4, KVDIM * 4);
            p += (size_t)tail * KVDIM * 4;
        }
done:
    free(buf);
    return reuse;
}
static int kv_save_any(const char *path, const model *M, const prompt_t *P) {
    return g_kv_seal ? kv_save_sealed(path, M, P, g_kv_seal) : kv_save(path, M, P);
}
static int kv_load_any(const char *path, const model *M, prompt_t *P) {
    int r = kv_load(path, M, P);
    return r ? r : kv_load_sealed(path, M, P);
}
