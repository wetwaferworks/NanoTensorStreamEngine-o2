/* state.h - Little Nemo: keep the conversation between runs.
 *
 * A Nemotron-H conversation lives in two kinds of state: the Mamba layers' recurrent states and the
 * attention layers' keys and values. This saves both, with the token ids they cover, in one file
 * (NTSENM1), and restores them so the next run continues instead of reading the conversation again.
 *
 * A Mamba state is the sum of every token so far and cannot be rewound, so a saved conversation is
 * reused only when the whole saved sequence is a prefix of the new prompt (ntse_prefix.h, mode
 * NTSE_PREFIX_EXACT_PREFIX). Anything else, a damaged file, other weights or another layer count means
 * nothing is reused (the model is left as it was, or reset if the load had begun to fill it). Reuse is exact: continuing from a
 * restored state gives bit-identical results to processing the whole conversation again.
 *
 * File: "NTSENM1\0", u64 fingerprint, i32 header[12] (layers, ids, positions, Mamba geometry, attention
 * geometry, layer counts), i32 ids[n], then per layer in order: Mamba = ssm_state and conv_win (fp32),
 * attention = keys then values (bf16, n positions); then the u64 FNV-1a checksum of everything before it.
 * Numbers are in the machine's own byte order (little-endian on every supported target; ids are 4-byte ints).
 * Written to FILE.tmp and renamed. Built on the shared ntse_prefix.h. */
#ifndef NEMO_STATE_H
#define NEMO_STATE_H
#include <stddef.h>
#include <stdint.h>

#include "forward.h"

/* Identifies the weights and settings a state was made under: every tensor's name, shape and place in
 * its shard, each shard's size and its first and last MiB (so a re-quantised copy with the same shapes does
 * not match), the layer count, a math-version constant that changes whenever the numbers a step computes
 * change, and 'extra' (the caller's math switches). Use nemo_state_extra to fold AVX2, whether a U8 pack is
 * in use, and the pack's generation into extra, so a state made on the U8 path never loads into a bf16 run
 * or under another pack. */
uint64_t nemo_state_extra(int simd, int u8_on, uint64_t pack_gen);
uint64_t nemo_state_fingerprint(const nemo_checkpoint *cp, int layer_limit, uint64_t extra);

/* Saves the model's state and the n_ids tokens it covers. n_ids must equal m->n_pos. 0 on success, -1
 * otherwise (the old file is left as it was). */
int nemo_state_save(const char *path, const nemo_model *m, uint64_t fp, const int *ids, int n_ids);

/* Restores a saved conversation into m. With prompt == NULL it resumes whatever was saved. With a prompt
 * it restores only if the saved ids are a prefix of it that leaves at least one token to process.
 * Returns the number of positions restored (>= 1), or 0 with m unchanged or, if the load had begun, reset to
 * its fresh state; 'why' (when not NULL) says what was wrong. ids_out receives the saved ids (ids_cap entries). */
int nemo_state_load(const char *path, nemo_model *m, uint64_t fp, const int *prompt, int n_prompt,
                    int *ids_out, int ids_cap, char *why, size_t whyn);
#endif