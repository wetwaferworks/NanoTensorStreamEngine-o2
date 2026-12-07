p = r"D:\scratch\ntse-o2-2026-12-05\main\littlenemo\src\engine.c"
raw = open(p, "rb").read().decode("utf-8")
crlf = "\r\n" in raw
print("crlf:", crlf)
s = raw.replace("\r\n", "\n")
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:70], s.count(old))
    s = s.replace(old, new)
rep('#include "nn.h"\n#include "tokenizer.h"\n', '#include "nn.h"\n#include "state.h"\n#include "tokenizer.h"\n')
rep(' *               [--layers N] [--max-pos N] [--max-new N]\n *\n',
    ' *               [--layers N] [--max-pos N] [--max-new N] [--state FILE]\n *\n'
    ' * --state FILE keeps the conversation between runs: the Mamba and attention state is\n'
    ' * saved to FILE after every turn and restored at start, so a restart continues where\n'
    ' * it left off (state.h). A file made under other weights or settings, or a damaged\n'
    ' * one, is ignored and the conversation starts fresh. Messages about it go to stderr.\n *\n')
rep('    char *pending_cmd; /* command read while generating (STOP handled) */\n} engine;\n',
'''    char *pending_cmd; /* command read while generating (STOP handled) */
    const char *state_path; /* --state FILE, or NULL */
    uint64_t state_fp;      /* what the saved state is tied to */
    int *hist;              /* every token committed to the model, in order */
    int nhist, hist_cap;
} engine;

static double now_ms(void);
static void hist_push(engine *e, int id) {
    if (e->hist && e->nhist < e->hist_cap) e->hist[e->nhist++] = id;
}
/* After a turn: write the state, if --state is on and the ids and the model's positions agree. */
static void state_save_turn(engine *e) {
    if (!e->state_path || !e->hist || e->nhist < 1 || e->model->n_pos != e->nhist) return;
    double t0 = now_ms();
    if (nemo_state_save(e->state_path, e->model, e->state_fp, e->hist, e->nhist) == 0)
        fprintf(stderr, "nemo-engine: state saved, %d positions, %.0f ms\\n", e->nhist, now_ms() - t0);
    else
        fprintf(stderr, "nemo-engine: state could not be saved to %s\\n", e->state_path);
}
''')
# reset sites in run_turn (three) and the RESET command
rep('            nemo_model_reset(e->model);\n            printf("ERROR forward pass failed during prompt',
    '            nemo_model_reset(e->model);\n            e->nhist = 0;\n            printf("ERROR forward pass failed during prompt')
rep('                nemo_model_reset(e->model);\n                printf("ERROR forward pass failed during generation',
    '                nemo_model_reset(e->model);\n                e->nhist = 0;\n                printf("ERROR forward pass failed during generation')
rep('                nemo_model_reset(e->model);\n                printf("ERROR forward pass failed committing the',
    '                nemo_model_reset(e->model);\n                e->nhist = 0;\n                printf("ERROR forward pass failed committing the')
rep('            nemo_model_reset(&model);\n        } else if (!strncmp(line, "STOP", 4)) {',
    '            nemo_model_reset(&model);\n            e.nhist = 0;\n        } else if (!strncmp(line, "STOP", 4)) {')
# pushes
rep('''            free(logits);
            free(hidden);
            return;
        }
    }
    splitter sp;''', '''            free(logits);
            free(hidden);
            return;
        }
        hist_push(e, ids[i]);
    }
    splitter sp;''')
rep('            last_committed = 1;\n        } else {', '            hist_push(e, next);\n            last_committed = 1;\n        } else {')
rep('            last_committed = 1;\n            capped_commit = 1;', '            hist_push(e, next);\n            last_committed = 1;\n            capped_commit = 1;')
rep('    printf("DONE\\n");\n    fflush(stdout);\n    free(logits);', '    state_save_turn(e);\n    printf("DONE\\n");\n    fflush(stdout);\n    free(logits);')
# args
rep('"[--simd] [--serve PORT [--serve-any] | --serve-stdio]\\n");', '"[--simd] [--state FILE] [--serve PORT [--serve-any] | --serve-stdio]\\n");')
rep('    int simd = 0;\n    int serve_port = 0;', '    int simd = 0;\n    const char *state_path = NULL;\n    int serve_port = 0;')
rep('        else if (i + 1 < argc && !strcmp(argv[i], "--threads"))\n            threads = atoi(argv[++i]);\n',
    '        else if (i + 1 < argc && !strcmp(argv[i], "--threads"))\n            threads = atoi(argv[++i]);\n        else if (i + 1 < argc && !strcmp(argv[i], "--state"))\n            state_path = argv[++i];\n')
rep('    e.head_bytes = tensor_bytes(&cp, "lm_head.weight");\n',
'''    e.head_bytes = tensor_bytes(&cp, "lm_head.weight");
    if (state_path) {
        e.state_path = state_path;
        e.state_fp = nemo_state_fingerprint(&cp, layers, (uint32_t)nemo_simd_active());
        e.hist_cap = max_pos;
        e.hist = (int *)malloc((size_t)max_pos * sizeof(int));
        if (!e.hist) { fprintf(stderr, "nemo-engine: out of memory\\n"); return 1; }
        char why[96];
        e.nhist = nemo_state_load(state_path, &model, e.state_fp, NULL, 0, e.hist, e.hist_cap, why, sizeof why);
        if (e.nhist > 0) fprintf(stderr, "nemo-engine: resumed %d positions from %s\\n", e.nhist, state_path);
        else fprintf(stderr, "nemo-engine: starting fresh (%s: %s)\\n", state_path, why);
    }
''')
rep('    free(line);\n    nemo_model_free(&model);', '    free(line);\n    free(e.hist);\n    nemo_model_free(&model);')
if crlf: s = s.replace("\n", "\r\n")
open(p, "wb").write(s.encode("utf-8"))
print("ok")
