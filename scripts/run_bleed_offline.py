"""Run MaAI's offline bleed removal (~/MaAI/src/maai/bleed, as example/bleed/bleed_offline.py) without importing
the maai package root (it pulls in audio-device dependencies). Same arguments as bleed_offline.py.
uv run python scripts/run_bleed_offline.py mic1.wav mic2.wav --out_dir out --prefix sess
"""
import argparse
import importlib
import json
import os
import sys
import types

MAAI_SRC = os.environ.get("MAAI_SRC", os.path.expanduser("~/MaAI/src"))
pkg = types.ModuleType("maai")
pkg.__path__ = [os.path.join(MAAI_SRC, "maai")]
sys.modules["maai"] = pkg
bleed = importlib.import_module("maai.bleed")

ap = argparse.ArgumentParser()
ap.add_argument("inputs", nargs="+")
ap.add_argument("--out_dir", default="out")
ap.add_argument("--prefix", default=None)
ap.add_argument("--no_aes", action="store_true")
ap.add_argument("--aes_beta", type=float, default=bleed.OFFLINE_DEFAULTS["aes_beta"])
ap.add_argument("--passes", type=int, default=bleed.OFFLINE_DEFAULTS["passes"])
args = ap.parse_args()
paths = bleed.process_files(args.inputs, out_dir=args.out_dir, prefix=args.prefix, aes=not args.no_aes,
                            aes_beta=args.aes_beta, passes=args.passes)
log = json.load(open(paths["log"], encoding="utf-8"))
print(f"done in {log['elapsed_sec']} s, {log['n_mics']} mics, clipped {log['clipped_samples']}", flush=True)
