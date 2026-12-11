#!/usr/bin/env python3
"""Synthetic checkpoints for the error-path leak regression harness
(test-leak-repro.sh; see LEAK-REPRO.md).

Provenance: Crew S's formal independent verification (2026-12-10),
item 8. These are the fixture builders behind the thirteen error-path
reproducers, made self-contained: the original run copied a real
tokenizer into the synth checkpoints and then overwrote it with the
synthetic one; this version writes the synthetic tokenizer directly.

Usage: leak_repro_fixtures.py <output-dir>

Creates, under <output-dir>:
- leak-ckpt-tiny: safetensors with embed_tokens + lm_head only,
  BF16 [4,8]. Converters enumerate embed, find no layers; the
  --max-tensors 0 case drives the n<=0 enumeration exit.
- leak-ckpt-missing: embed_tokens only -> enumeration failure paths
  in nq2_uconv_glimmer and nq2_udec_conv.
- leak-ckpt-notbf16: embed stored as F32 -> the not-BF16 exit.
- leak-ckpt-synth: full Nemotron-named shell for the glimmer tools:
  209 norm tensors [6656] BF16 with real zero payloads, plus
  embed_tokens / lm_head [202048, 6656] BF16 whose payloads live in a
  sparse region (file truncated to logical size; holes read as zero),
  and a synthetic 200000-entry tokenizer. model_load succeeds; the
  in-mode error exits (bad runids, unknown mode, forward failure,
  validate reference-open failure) are reachable.
- leak-ckpt-synth-nonorm: same but missing
  layers.51.post_feedforward_layernorm.weight, so model_load fails on
  the last layer's last norm, after the norm arrays are allocated
  (the partial-load leak path).
- leak-ckpt-badtok: the synth checkpoint with a 131072-entry
  tokenizer -> the gtok_load vocab-count failure exit.
"""
import json, os, struct, sys

HID = 6656
VOCAB = 202048
LAYERS = 52
NORMS = ["input_layernorm", "post_attention_layernorm",
         "pre_feedforward_layernorm", "post_feedforward_layernorm"]


def write_st(path, tensors):
    """tensors: list of (name, dtype, shape, payload_bytes_or_None,
    logical_nbytes). None payload = sparse (only offsets recorded;
    caller truncates the file)."""
    header = {}
    off = 0
    payloads = []
    for name, dtype, shape, payload, nbytes in tensors:
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [off, off + nbytes]}
        if payload is not None:
            payloads.append((off, payload))
        off += nbytes
    hj = json.dumps(header, separators=(",", ":")).encode()
    # pad header to 8-byte alignment with spaces (valid JSON whitespace)
    while (len(hj) % 8) != 0:
        hj += b" "
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for o, payload in payloads:
            f.seek(8 + len(hj) + o)
            f.write(payload)
        f.truncate(8 + len(hj) + off)
    return off


def make_tokenizer(target):
    """Synthetic tokenizer.json with exactly `target` vocab entries:
    ids 0..255 are the GPT-2 byte-alphabet single chars (so any ASCII
    text encodes byte-wise with no merges), the rest are length-3
    combos over an alphanumeric alphabet. merges is empty."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    vocab = {}
    for b in range(256):
        vocab[b2u[b]] = b
    alpha = [b2u[b] for b in
             list(range(ord('a'), ord('z') + 1))
             + list(range(ord('A'), ord('Z') + 1))
             + list(range(ord('0'), ord('9') + 1))]
    nid = 256
    done = False
    for a in alpha:
        if done:
            break
        for b in alpha:
            if done:
                break
            for c in alpha:
                vocab[a + b + c] = nid
                nid += 1
                if nid >= target:
                    done = True
                    break
    assert len(vocab) == target, len(vocab)
    return {"vocab": vocab, "merges": []}


def tiny(base, dirname, with_lmhead, embed_dtype="BF16"):
    d = os.path.join(base, dirname)
    os.makedirs(d, exist_ok=True)
    nb = 4 * 8 * 2
    ts = [("model.language_model.embed_tokens.weight", embed_dtype, [4, 8],
           b"\x00" * nb, nb)]
    if with_lmhead:
        ts.append(("lm_head.weight", "BF16", [4, 8], b"\x00" * nb, nb))
    write_st(os.path.join(d, "model.safetensors"), ts)


def synth(base, dirname, drop_norm=None, vocab_target=200000):
    d = os.path.join(base, dirname)
    os.makedirs(d, exist_ok=True)
    norm_bytes = HID * 2
    ts = []
    for L in range(LAYERS):
        for nm in NORMS:
            name = f"model.language_model.layers.{L}.{nm}.weight"
            if name == drop_norm:
                continue
            ts.append((name, "BF16", [HID], b"\x00" * norm_bytes, norm_bytes))
    ts.append(("model.language_model.norm.weight", "BF16", [HID],
               b"\x00" * norm_bytes, norm_bytes))
    big = VOCAB * HID * 2
    ts.append(("model.language_model.embed_tokens.weight", "BF16",
               [VOCAB, HID], None, big))
    ts.append(("lm_head.weight", "BF16", [VOCAB, HID], None, big))
    write_st(os.path.join(d, "model.safetensors"), ts)
    with open(os.path.join(d, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(make_tokenizer(vocab_target), f,
                  ensure_ascii=False, separators=(",", ":"))


def main():
    base = sys.argv[1]
    os.makedirs(base, exist_ok=True)
    tiny(base, "leak-ckpt-tiny", with_lmhead=True)
    tiny(base, "leak-ckpt-missing", with_lmhead=False)
    tiny(base, "leak-ckpt-notbf16", with_lmhead=True, embed_dtype="F32")
    synth(base, "leak-ckpt-synth")
    synth(base, "leak-ckpt-synth-nonorm",
          drop_norm="model.language_model.layers.51."
                    "post_feedforward_layernorm.weight")
    synth(base, "leak-ckpt-badtok", vocab_target=131072)
    print("fixtures written to", base)


if __name__ == "__main__":
    main()
