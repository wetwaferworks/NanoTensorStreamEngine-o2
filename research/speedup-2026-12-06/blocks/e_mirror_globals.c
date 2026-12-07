/* --mirror FILE: a byte-identical copy of the pack on a second drive. Chunks
 * are split between the two by chunk number (--mirror-share N of every 8 go
 * to the mirror), so both drives read at once. Which copy a chunk came from
 * cannot change a result: the bytes are the same. */
static int g_mirror_share = 6;
#ifdef _WIN32
static HANDLE g_dio2 = INVALID_HANDLE_VALUE;
/* same size, and the same first and last MiB (the caller hashes whole files) */
static int same_pack_bytes(const char *a, const char *b) {
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb"); int same = fa && fb;
    static unsigned char ba[1 << 20], bb[1 << 20];
    if (same) { _fseeki64(fa, 0, SEEK_END); _fseeki64(fb, 0, SEEK_END); same = _ftelli64(fa) == _ftelli64(fb) && _ftelli64(fa) > (2 << 20); }
    for (int end = 0; same && end < 2; end++) {
        _fseeki64(fa, end ? -(1 << 20) : 0, end ? SEEK_END : SEEK_SET); _fseeki64(fb, end ? -(1 << 20) : 0, end ? SEEK_END : SEEK_SET);
        same = fread(ba, 1, sizeof ba, fa) == sizeof ba && fread(bb, 1, sizeof bb, fb) == sizeof bb && !memcmp(ba, bb, sizeof ba);
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}
#endif
