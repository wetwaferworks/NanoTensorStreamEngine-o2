    if (g_kv_seal != 0 && g_kv_seal != 4 && g_kv_seal != 8) { fprintf(stderr, "--kv-seal takes 4 or 8\n"); return 2; }
    if (g_spec > SPEC_MAX) g_spec = SPEC_MAX;
    if (mirror && g_dio != INVALID_HANDLE_VALUE) {
        if (!same_pack_bytes(pack, mirror)) printf("mirror: %s does not match the pack (size, first or last MiB); not used\n", mirror);
        else g_dio2 = CreateFileA(mirror, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
        if (g_dio2 != INVALID_HANDLE_VALUE) printf("mirror: %s reads %d of every 8 chunks\n", mirror, g_mirror_share);
    }
