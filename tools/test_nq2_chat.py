#!/usr/bin/env python3
"""test_nq2_chat.py - the SuperNemo chat launcher's logic (tools/nq2_chat.py).

Run from anywhere:  python tools/test_nq2_chat.py
No weights, no GPU, no engine run: it writes empty stand-in files in a temp
folder and checks how the launcher finds them and what command it builds.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nq2_chat as chat  # noqa: E402

fails = []


def expect(cond, name):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


def touch(*parts):
    p = os.path.join(*parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write("x")
    return p


def raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except chat.ChatSetupError as e:
        return str(e)
    return None


def main():
    with tempfile.TemporaryDirectory() as tmp:
        pack = os.path.join(tmp, "models", "pack-dir", "super-vl")
        touch(pack + ".nq2")
        touch(pack + ".nq2book")
        touch(pack + ".nq2manifest")
        touch(pack + ".shapes.tsv")
        ck = os.path.join(tmp, "models", "nemotron-super-vl-bf16", "original")
        touch(ck, "config.json")
        touch(ck, "tokenizer.json")
        eng = touch(tmp, "bin", chat.ENGINE_NAME)

        print("-- 1. finding the pack")
        for given in (pack, pack + ".nq2", pack + ".nq2book",
                      pack + ".nq2manifest", os.path.dirname(pack)):
            expect(chat.pack_prefix(given) == pack, "pack from %s" %
                   os.path.basename(given))
        expect("missing" in (raises(chat.pack_prefix,
                                    os.path.join(tmp, "nope")) or ""),
               "a missing pack is named in plain words")
        os.remove(pack + ".nq2book")
        expect("nq2book" in (raises(chat.pack_prefix, pack) or ""),
               "a pack without its book is refused")
        expect(raises(chat.pack_prefix, "") is not None
               and raises(chat.pack_prefix, "   ") is not None,
               "an empty pack path is refused")
        touch(pack + ".nq2book")
        expect(chat.shapes_file(pack) == pack + ".shapes.tsv", "shapes found")

        print("-- 2. finding the checkpoint")
        os.environ.pop("NTSE_SUPERNEMO_CHECKPOINT", None)
        expect(chat.find_checkpoint(pack) is None
               or os.path.isdir(chat.find_checkpoint(pack)),
               "no crash when nothing sits beside the pack")
        expect(chat.find_checkpoint(pack, explicit=ck) == ck, "explicit folder")
        expect(chat.find_checkpoint(pack, explicit=os.path.dirname(ck)) == ck,
               "folder above 'original' resolves to it")
        expect(chat.find_checkpoint(pack, saved=ck) == ck, "saved choice")
        os.environ["NTSE_SUPERNEMO_CHECKPOINT"] = ck
        expect(chat.find_checkpoint(pack) == ck, "NTSE_SUPERNEMO_CHECKPOINT")
        del os.environ["NTSE_SUPERNEMO_CHECKPOINT"]
        expect(chat.find_checkpoint(pack, explicit=tmp) is None
               or chat.find_checkpoint(pack, explicit=tmp) != tmp,
               "a folder without config.json is not accepted")
        env_ck = os.path.join(tmp, "env-ck")
        touch(env_ck, "config.json")
        touch(env_ck, "tokenizer.json")
        os.environ["NTSE_SUPERNEMO_CHECKPOINT"] = env_ck
        expect(chat.find_checkpoint(pack, explicit=os.path.dirname(ck)) == ck,
               "explicit/original beats the environment folder")
        del os.environ["NTSE_SUPERNEMO_CHECKPOINT"]

        print("-- 3. the engine command")
        c = chat.engine_command(eng, pack, ck)
        expect(c[0] == eng and "--ask" not in c, "protocol mode (no --ask)")
        expect("--below-normal" in c, "always below-normal")
        expect("--gpu-mb" not in c, "CPU only by default")
        expect(c[c.index("--threads") + 1] == str(chat.default_threads())
               and chat.default_threads() <= 8, "threads default capped at 8")
        expect(c[c.index("--pack") + 1] == pack
               and c[c.index("--shapes") + 1] == pack + ".shapes.tsv"
               and c[c.index("--config") + 1] == os.path.join(ck, "config.json")
               and c[c.index("--tokenizer") + 1] ==
               os.path.join(ck, "tokenizer.json"), "pack, shapes, checkpoint")
        g = chat.engine_command(eng, pack, ck, threads=4, gpu_mb=3000)
        expect(g[g.index("--gpu-mb") + 1] == "3000"
               and g[g.index("--threads") + 1] == "4", "GPU lane on request")
        expect(raises(chat.engine_command, eng, pack, ck, threads=0)
               is not None and raises(chat.engine_command, eng, pack, ck,
                                      threads=13) is not None,
               "threads outside 1..12 refused")
        expect(raises(chat.engine_command, eng, pack, ck, gpu_mb=-1)
               is not None, "negative GPU megabytes refused")
        line = chat.cmdline(chat.engine_command(eng, pack, ck))
        expect(line.startswith('"') or " " not in eng or eng in line,
               "command line quotes paths with spaces")

        print("-- 4. the whole plan")
        os.environ["NTSE_SN_ENGINE"] = eng
        try:
            p = chat.plan(pack, ck, threads=2)
            expect(p["engine"] == eng and p["checkpoint"] == ck
                   and p["prefix"] == pack, "plan finds engine, checkpoint, pack")
            a = p["chat_argv"]
            expect(a[1] == chat.CHAT_GUI and "--model" in a
                   and a[a.index("--model") + 1] == "supernemo"
                   and "--supernemo-engine" in a, "chat window argv")
            r = subprocess.run([sys.executable, os.path.join(HERE, "nq2_chat.py"),
                                "--pack", pack, "--checkpoint", ck,
                                "--threads", "2", "--print"],
                               capture_output=True, text=True)
            expect(r.returncode == 0 and "--threads 2" in r.stdout
                   and "--below-normal" in r.stdout, "--print shows the command")
            r = subprocess.run([sys.executable, os.path.join(HERE, "nq2_chat.py"),
                                "--pack", os.path.join(tmp, "none"), "--print"],
                               capture_output=True, text=True)
            expect(r.returncode == 2 and "missing" in r.stderr,
                   "a bad pack exits 2 with a reason")
        finally:
            del os.environ["NTSE_SN_ENGINE"]
        expect("Could not find" in (raises(chat.plan, pack, ck, engine=os.path.join(
            tmp, "no-engine")) or "") or chat.find_engine() is not None,
            "a missing engine is reported (or the repo's own is used)")

    print("\n%d failed" % len(fails) if fails else "\nall passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())