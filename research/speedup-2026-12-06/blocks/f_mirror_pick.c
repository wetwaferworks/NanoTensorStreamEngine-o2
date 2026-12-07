    c->dev = 0;
#ifdef _WIN32
    if (g_dio2 != INVALID_HANDLE_VALUE && (k & 7) < g_mirror_share) c->dev = 1;
#endif
