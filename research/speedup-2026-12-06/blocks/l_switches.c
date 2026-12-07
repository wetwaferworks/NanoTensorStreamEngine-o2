        else if (!strcmp(a, "--mirror") && i + 1 < argc) mirror = argv[++i];
        else if (!strcmp(a, "--mirror-share") && i + 1 < argc) g_mirror_share = atoi(argv[++i]);
        else if (!strcmp(a, "--no-gpu")) g_gpu = 0;
        else if (!strcmp(a, "--gpu-mb") && i + 1 < argc) g_gpu_mb = atoll(argv[++i]);
        else if (!strcmp(a, "--spec") && i + 1 < argc) g_spec = atoi(argv[++i]);
        else if (!strcmp(a, "--no-spec")) g_spec = 0;
        else if (!strcmp(a, "--kv-seal") && i + 1 < argc) g_kv_seal = atoi(argv[++i]);
