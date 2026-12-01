"""Copy trained checkpoints into the model directory the app loads (models/kcreg/<run>/{best.pt,stats.npz}).

  uv run python scripts/bundle_model.py [--runs 'work/runs/cv/KCreg_f*_s*'] [--out models/kcreg]
"""
import argparse
import glob
import os
import shutil

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="work/runs/cv/KCreg_f*_s*")
ap.add_argument("--out", default="models/kcreg")
a = ap.parse_args()
for d in sorted(glob.glob(a.runs)):
    if not os.path.exists(f"{d}/best.pt"):
        continue
    o = os.path.join(a.out, os.path.basename(d))
    os.makedirs(o, exist_ok=True)
    for f in ("best.pt", "stats.npz"):
        shutil.copy2(f"{d}/{f}", o)
    print(o)
