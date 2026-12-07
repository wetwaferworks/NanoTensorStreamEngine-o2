    if (gr_all(mats, nm)) {
        for (int m = 0; m < nm; m++)
            if (mats[m].ys && gr_gemv(g_gr, mats[m].W->gpu, xs, nv, mats[m].ys)) {
                fprintf(stderr, "gpu: dot products failed on %s\n", mats[m].W->name); exit(1);
            }
        return;
    }
