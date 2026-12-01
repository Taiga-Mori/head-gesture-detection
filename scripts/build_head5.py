"""CCDb-HG-compatible head cues from the saved MediaPipe output (all 478 landmarks):
head pose (MediaPipe transformation matrix -> pitch / yaw / roll, degrees) and the 5 region-averaged 3D landmarks
of the CCDb-HG release (left eye, right eye, nose, left ear, right ear; idiap/ccdbhg-head-gesture-recognition
src/utils.py get_landmarks). Written per video at the video frame rate:
  t (N,), detected (N,), pose (N,3) deg [pitch, yaw, roll], pts5 (N,5,3) (crop-normalised x, y, z)
uv run python scripts/build_head5.py [N_PROC]
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from noddet.data import euler_deg  # noqa: E402

REGIONS = [
    [130, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25],  # left eye
    [463, 414, 286, 258, 257, 259, 260, 467, 359, 255, 339, 254, 253, 252, 256, 341],  # right eye
    [51, 5, 281, 45, 4, 275, 220, 134, 236, 3, 195, 248, 456, 363, 440],  # nose
    [234, 93, 227, 137],  # left ear
    [454, 323, 447, 366],  # right ear
]
JOBS = [(f"{ROOT}/work/features/head_all", f"{ROOT}/work/features/head5"),
        (f"{ROOT}/work/features_chiba/head_all", f"{ROOT}/work/features_chiba/head5")]


def convert(args):
    src, out = args
    if os.path.exists(out):
        return out, "skip"
    d = np.load(src)
    lm = d["landmarks"].astype(np.float32)  # (N, 478, 3)
    pts5 = np.stack([lm[:, r].mean(1) for r in REGIONS], 1)
    det = d["detected"].astype(bool) & np.isfinite(pts5).all((1, 2))
    pose = np.nan_to_num(euler_deg(d["matrix"][:, :3, :3].astype(np.float64))).astype(np.float32)
    np.savez(out, t=d["t"], detected=det, pose=pose, pts5=np.nan_to_num(pts5))
    return out, f"{det.mean():.3f}"


def main():
    tasks = []
    for src_dir, out_dir in JOBS:
        os.makedirs(out_dir, exist_ok=True)
        tasks += [(f, f"{out_dir}/{os.path.basename(f)}") for f in sorted(glob.glob(f"{src_dir}/*.npz"))]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        for out, msg in pool.imap_unordered(convert, tasks):
            print(os.path.basename(os.path.dirname(out)), os.path.basename(out), msg, flush=True)


if __name__ == "__main__":
    main()
