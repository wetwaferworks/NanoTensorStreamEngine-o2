/* every matrix of this sweep has a GPU-resident copy */
static int gr_all(const fp_mat *mats, int nm) {
    if (!g_gr || !mats || nm < 1) return 0;
    for (int m = 0; m < nm; m++) if (mats[m].W->gpu < 0) return 0;
    return 1;
}
