/* ---- verify once, seat many ---- */
bool pchie_pack_file_stamp(const char *path, uint64_t *bytes, uint64_t *mtime) {
#if defined(_WIN32)
    struct _stat64 st;
    if (!path || _stat64(path, &st) != 0) return false;
#else
    struct stat st;
    if (!path || stat(path, &st) != 0) return false;
#endif
    *bytes = (uint64_t)st.st_size;
    *mtime = (uint64_t)st.st_mtime;
    return true;
}
void pchie_metacognate_system_reuse_verification(pchie_metacognate_system *s, bool on) {
    if (!s) return;
    s->reuse_verification = on;
    if (!on) memset(&s->verify_memo, 0, sizeof s->verify_memo);
}
const pchie_pack_verify_memo *pchie_metacognate_system_verify_memo(const pchie_metacognate_system *s) {
    return s && s->verify_memo.valid ? &s->verify_memo : NULL;
}
bool pchie_metacognate_system_trust_verified(pchie_metacognate_system *s, const pchie_pack_verify_memo *m, pchie_err *err) {
    uint64_t sz = 0, mt = 0;
    if (!s || !m || !m->valid) {
        if (err) pchie_err_set(err, "metacognate: no verification to trust");
        return false;
    }
    if (!pchie_pack_file_stamp(m->path, &sz, &mt) || sz != m->file_bytes || mt != m->mtime) {
        if (err) pchie_err_set(err, "metacognate: %s changed since it was verified (size or modification time), so it is streamed again", m->path);
        return false;
    }
    s->verify_memo = *m;
    s->verify_memo.how = 2;
    s->reuse_verification = true;
    return true;
}
static bool seal_verify_reused(pchie_metacognate_system *s, int seat, const pchie_pack_verify_memo *m, pchie_err *err) {
    pchie_bytebuf b;
    pchie_bytes_init(&b);
    pchie_bytes_put_u8(&b, PCHIE_META_EV_VERIFY_REUSED);
    pchie_bytes_put_u8(&b, (uint8_t)seat);
    pchie_bytes_put_u8(&b, (uint8_t)m->how);
    pchie_bytes_put_u64be(&b, m->file_bytes);
    pchie_bytes_put_u64be(&b, m->mtime);
    pchie_bytes_put(&b, m->digest, 32);
    pchie_bytes_put_lp(&b, m->path);
    pchie_bytes_put_lp(&b, m->where);
    const bool ok = seal(s, &b, err);
    pchie_bytes_free(&b);
    return ok;
}
bool pchie_metacognate_system_note_shared_reading(pchie_metacognate_system *s, int from, int to, const uint8_t digest[32],
                                                  const char *why, pchie_err *err) {
    if (!s || !digest || (from != PCHIE_IV_LEFT && from != PCHIE_IV_RIGHT) || (to != PCHIE_IV_LEFT && to != PCHIE_IV_RIGHT) || from == to) {
        if (err) pchie_err_set(err, "metacognate: a shared reading needs two different hemispheres and a digest");
        return false;
    }
    pchie_bytebuf b;
    pchie_bytes_init(&b);
    pchie_bytes_put_u8(&b, PCHIE_META_EV_READING_SHARED);
    pchie_bytes_put_u8(&b, (uint8_t)from);
    pchie_bytes_put_u8(&b, (uint8_t)to);
    pchie_bytes_put(&b, digest, 32);
    pchie_bytes_put_lp(&b, why ? why : "");
    const bool ok = seal(s, &b, err);
    pchie_bytes_free(&b);
    return ok;
}
/* A seat's verified identity: the memo when reuse is on and the file is unchanged
 * (journaled as reused), otherwise a full stream, which then becomes the memo. */
static bool verified_for_seat(pchie_metacognate_system *s, int seat, const char *pack_path, pack_feed_result *r, pchie_err *err) {
    uint64_t sz = 0, mt = 0;
    const bool stamped = pchie_pack_file_stamp(pack_path, &sz, &mt);
    pchie_pack_verify_memo *m = &s->verify_memo;
    if (s->reuse_verification && m->valid && stamped && !strcmp(m->path, pack_path) && m->file_bytes == sz && m->mtime == mt) {
        r->generation = m->generation;
        r->total_bytes = m->total_bytes;
        r->file_bytes = m->file_bytes;
        r->tensors = m->tensors;
        r->bits = m->bits;
        memcpy(r->digest, m->digest, 32);
        return seal_verify_reused(s, seat, m, err);
    }
    if (!stream_pack_verified(pack_path, r, err)) return false;
    if (s->reuse_verification && stamped && r->file_bytes == sz && strlen(pack_path) < sizeof m->path) {
        memset(m, 0, sizeof *m);
        m->valid = true;
        m->how = 1;
        snprintf(m->path, sizeof m->path, "%s", pack_path);
        m->file_bytes = sz;
        m->mtime = mt;
        m->generation = r->generation;
        m->total_bytes = r->total_bytes;
        m->tensors = r->tensors;
        m->bits = r->bits;
        memcpy(m->digest, r->digest, 32);
        snprintf(m->where, sizeof m->where, "streamed and verified earlier in this sitting, by the %s seat",
                 seat == PCHIE_SEAT_LEFT ? "left hemisphere" : seat == PCHIE_SEAT_RIGHT ? "right hemisphere" : "metacognate");
    }
    return true;
}

