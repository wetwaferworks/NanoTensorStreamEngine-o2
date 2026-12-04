# nq2_chat.py ... the logic behind "Chat with SuperNemo..." in nq2-gui.py.
#
# Python front end only, under JD's ruling that Python may render and relay:
# this module finds the pack, the checkpoint's config and tokenizer, and the
# C engine (supernemo/sn-engine), builds the engine's command line and starts
# the NTSE chat window (littlenemo/gui/nemo_chat.py) pointed at it. The chat
# window talks to the engine over protocol v3 on stdin/stdout; every token it
# shows comes from the C engine. This module does no model work, reads no
# weights and downloads nothing.
#
# The engine runs on the CPU by default (the same bytes at any thread count).
# gpu_mb > 0 adds the card's dense lane (--gpu-mb), which is faster and has its
# own float noise, so its hash differs from the CPU's; leave it off while the
# card is busy with something else.
#
# Command line:  python tools/nq2_chat.py --pack PREFIX_OR_FILE
#                    [--checkpoint DIR] [--threads 8] [--gpu-mb 0] [--print]
#
# Direction by JD. Co-implementation by Cortana, built with Grok Bot by SpaceX.

import argparse
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ENGINE_NAME = "sn-engine.exe" if os.name == "nt" else "sn-engine"
CHAT_GUI = os.path.join(REPO, "littlenemo", "gui", "nemo_chat.py")
CREATE_NO_WINDOW = 0x08000000
PACK_EXTS = (".nq2", ".nq2book", ".nq2manifest")
DEFAULT_THREADS = 8
MAX_THREADS = 12


class ChatSetupError(Exception):
    """A plain-language reason the chat cannot start yet."""


def default_threads():
    return max(1, min(DEFAULT_THREADS, os.cpu_count() or 1))


def pack_prefix(path):
    """The pack's prefix (path without .nq2 / .nq2book / .nq2manifest) from a
    prefix, one of the pack files, or a folder holding exactly one pack."""
    path = (path or "").strip().strip('"')
    if not path:
        raise ChatSetupError("Pick a pack file or folder.")
    path = os.path.abspath(path)
    if os.path.isdir(path):
        found = sorted(glob.glob(os.path.join(glob.escape(path), "*.nq2")))
        if len(found) != 1:
            raise ChatSetupError(
                "Pick the pack's .nq2 file; %s holds %d of them." %
                (path, len(found)))
        path = found[0]
    for ext in PACK_EXTS:
        if path.lower().endswith(ext):
            path = path[:-len(ext)]
            break
    for ext in (".nq2", ".nq2book"):
        if not os.path.isfile(path + ext):
            raise ChatSetupError("The pack is missing %s%s." %
                                 (os.path.basename(path), ext))
    return path


def shapes_file(prefix):
    p = prefix + ".shapes.tsv"
    return p if os.path.isfile(p) else None


def _has_checkpoint(d):
    return (os.path.isfile(os.path.join(d, "config.json"))
            and os.path.isfile(os.path.join(d, "tokenizer.json")))


def find_checkpoint(prefix, explicit=None, saved=None):
    """The folder with the checkpoint's config.json and tokenizer.json.
    Order: the explicit folder, NTSE_SUPERNEMO_CHECKPOINT, the saved choice,
    then folders next to the pack named like the Super VL checkpoint. Returns
    None when nothing fits (the caller asks the user)."""
    cands = []
    if explicit:
        cands.append(explicit)
        cands.append(os.path.join(explicit, "original"))
    env = os.environ.get("NTSE_SUPERNEMO_CHECKPOINT")
    if env:
        cands.append(env)
    if saved:
        cands.append(saved)
    top = os.path.dirname(os.path.dirname(prefix))
    for base in (os.path.dirname(prefix), top):
        for d in sorted(glob.glob(os.path.join(glob.escape(base), "*super*vl*"))):
            cands.extend([os.path.join(d, "original"), d])
    for d in cands:
        d = os.path.abspath(d.strip().strip('"'))
        if os.path.isdir(d) and _has_checkpoint(d):
            return d
    return None


def find_engine(explicit=None):
    for c in (explicit, os.environ.get("NTSE_SN_ENGINE"),
              os.path.join(REPO, "..", "experiments", "supernemo", ENGINE_NAME)):
        if c and os.path.isfile(c):
            return os.path.abspath(c)
    return None


def engine_command(engine, prefix, checkpoint, threads=None, gpu_mb=0,
                   max_new=256, max_pos=4096):
    """sn-engine's argument list for chat (no --ask: it speaks protocol v3).
    Always below-normal. The CPU lane unless gpu_mb > 0."""
    threads = default_threads() if threads is None else int(threads)
    if not 1 <= threads <= MAX_THREADS:
        raise ChatSetupError("Threads must be 1 to %d." % MAX_THREADS)
    gpu_mb = int(gpu_mb or 0)
    if gpu_mb < 0:
        raise ChatSetupError("GPU megabytes cannot be negative.")
    cmd = [engine, "--pack", prefix]
    shapes = shapes_file(prefix)
    if shapes:
        cmd += ["--shapes", shapes]
    cmd += ["--config", os.path.join(checkpoint, "config.json"),
            "--tokenizer", os.path.join(checkpoint, "tokenizer.json"),
            "--max-pos", str(int(max_pos)), "--max-new", str(int(max_new)),
            "--threads", str(threads), "--below-normal"]
    if gpu_mb > 0:
        cmd += ["--gpu-mb", str(gpu_mb)]
    return cmd


def cmdline(argv):
    if os.name == "nt":
        return subprocess.list2cmdline(argv)
    import shlex
    return shlex.join(argv)


def plan(pack, checkpoint=None, saved_checkpoint=None, threads=None,
         gpu_mb=0, max_new=256, engine=None):
    """Everything needed to start the chat, or ChatSetupError. Returns a dict
    with prefix, checkpoint, engine, engine_cmd (list) and chat_argv (list)."""
    prefix = pack_prefix(pack)
    ck = find_checkpoint(prefix, checkpoint, saved_checkpoint)
    if ck is None:
        raise ChatSetupError(
            "Could not find the SuperNemo checkpoint folder (the one with "
            "config.json and tokenizer.json). Choose it, or set "
            "NTSE_SUPERNEMO_CHECKPOINT.")
    eng = find_engine(engine)
    if eng is None:
        raise ChatSetupError(
            "Could not find %s. Build it with experiments\\supernemo\\build.bat, or set "
            "NTSE_SN_ENGINE." % ENGINE_NAME)
    if not os.path.isfile(CHAT_GUI):
        raise ChatSetupError("Could not find the chat window at %s." % CHAT_GUI)
    ecmd = engine_command(eng, prefix, ck, threads, gpu_mb, max_new)
    py = sys.executable
    if os.name == "nt":
        w = os.path.join(os.path.dirname(py), "pythonw.exe")
        if os.path.isfile(w):
            py = w
    argv = [py, CHAT_GUI, "--model", "supernemo",
            "--supernemo-engine", cmdline(ecmd)]
    return {"prefix": prefix, "checkpoint": ck, "engine": eng,
            "engine_cmd": ecmd, "chat_argv": argv}


def launch(p):
    """Start the chat window (it starts the engine itself). Returns the Popen."""
    flags = CREATE_NO_WINDOW if os.name == "nt" else 0
    kw = {"creationflags": flags} if os.name == "nt" else {}
    return subprocess.Popen(p["chat_argv"], cwd=os.path.dirname(CHAT_GUI), **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Open the NTSE chat window on a SuperNemo pack.")
    ap.add_argument("--pack", required=True,
                    help="the pack: its prefix, .nq2 / .nq2book file, or folder")
    ap.add_argument("--checkpoint", help="folder with config.json and "
                    "tokenizer.json (found next to the pack if omitted)")
    ap.add_argument("--threads", type=int, default=None,
                    help="CPU threads, 1 to %d (default %d or fewer)" %
                    (MAX_THREADS, DEFAULT_THREADS))
    ap.add_argument("--gpu-mb", type=int, default=0,
                    help="0 = CPU only (default); 3000 = the card's dense lane")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--engine", help="path to sn-engine")
    ap.add_argument("--print", action="store_true", dest="dry",
                    help="print the engine command and exit")
    a = ap.parse_args(argv)
    try:
        p = plan(a.pack, a.checkpoint, None, a.threads, a.gpu_mb,
                 a.max_new, a.engine)
    except ChatSetupError as e:
        sys.stderr.write("nq2_chat: %s\n" % e)
        return 2
    if a.dry:
        print(cmdline(p["engine_cmd"]))
        return 0
    launch(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())