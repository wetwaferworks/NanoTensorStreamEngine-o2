/* Drafts without a draft model ("prompt lookup"). Glimmer has no MTP heads,
 * so the drafts come from the chat itself: find the latest earlier place
 * where the last token and the token just chosen appear together, and
 * propose the tokens that followed there. All drafts are checked in one
 * weight sweep; a draft is kept only if it is exactly the token greedy
 * decoding picks, so the reply and every kept logit are unchanged. */
static int is_stop(int t) { return t == 200001 || t == 200007 || t == 200008; }
static int spec_draft(const prompt_t *P, int nx, int K, int *d) {
    int n = P->n;
    if (K < 1 || n < 3) return 0;
    int a = P->ids[n - 1];
    for (int i = n - 2; i >= 1; i--)
        if (P->ids[i - 1] == a && P->ids[i] == nx) {
            int c = 0;
            for (int j = i + 1; j < n && c < K; j++) d[c++] = P->ids[j];
            return c;
        }
    return 0;
}
static void add_text(const gtok *T, int id, char *buf, int *nb, size_t cap) {
    int one[1] = { id }; char tb[64]; gtok_decode(T, one, 1, tb, sizeof tb);
    size_t l = strlen(tb);
    if ((size_t)*nb + l < cap - 1) { memcpy(buf + *nb, tb, l); *nb += (int)l; buf[*nb] = 0; }
}
