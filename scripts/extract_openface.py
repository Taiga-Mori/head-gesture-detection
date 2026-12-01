"""Head pose / landmarks / AUs with OpenFace 2.2 FeatureExtraction (Singularity image), on the full frame.

Output (npz, one row per video frame):
  t          (N,)      frame timestamp [s] (frame index / fps)
  detected   (N,)      bool, OpenFace success
  confidence (N,)      tracking confidence
  pose_T     (N,3)     head position [mm];  pose_R (N,3) rotation (Rx pitch, Ry yaw, Rz roll) [rad]
  landmarks  (N,68,2)  2D landmarks [pixels];  aus (N,17) AU intensities (AU_NAMES)
"""
import argparse
import os
import shutil
import subprocess
import time

import av
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SIF = os.path.join(ROOT, "third_party", "openface", "openface.sif")
BIN = "/home/openface-build/build/bin/FeatureExtraction"
MODEL_DIR = "/home/openface-build/build/bin/model"
AU_NAMES = ["AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU12", "AU14", "AU15", "AU17",
            "AU20", "AU23", "AU25", "AU26", "AU45"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    args = ap.parse_args()
    if os.path.exists(args.out):
        return
    name = os.path.basename(args.out)[:-4]
    tmp = os.path.abspath(os.path.join(ROOT, "work", "scratch", "of_tmp", name))
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    start = time.time()
    # The image's CEN patch experts are root-only, so a downloaded copy of the model directory is mounted over it.
    model = os.path.abspath(os.path.join(ROOT, "third_party", "openface", "model"))
    cmd = [BIN, "-f", os.path.abspath(args.video), "-out_dir", tmp, "-pose", "-2Dfp", "-aus", "-q"]
    if shutil.which("singularity"):
        cmd = ["singularity", "exec", "-B", "/n/work6", "-B", f"{model}:{MODEL_DIR}", SIF] + cmd
    else:  # docker (hosts without Singularity)
        cmd = ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "LC_ALL=C", "-v", "/n/work6:/n/work6",
               "-v", f"{model}:{MODEL_DIR}", "--entrypoint", BIN, "algebr/openface:latest"] + cmd[1:]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   env=dict(os.environ, LC_ALL="C", LANG="C"))
    csv = [f for f in os.listdir(tmp) if f.endswith(".csv")][0]
    d = pd.read_csv(os.path.join(tmp, csv), skipinitialspace=True)
    with av.open(args.video) as c:
        fps = float(c.streams.video[0].average_rate)
    lm = np.stack([d[[f"x_{i}" for i in range(68)]].to_numpy(), d[[f"y_{i}" for i in range(68)]].to_numpy()], -1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out + ".tmp.npz", t=(d["frame"].to_numpy() - 1) / fps,
                        detected=d["success"].to_numpy().astype(bool), confidence=d["confidence"].to_numpy(np.float32),
                        pose_T=d[["pose_Tx", "pose_Ty", "pose_Tz"]].to_numpy(np.float32),
                        pose_R=d[["pose_Rx", "pose_Ry", "pose_Rz"]].to_numpy(np.float32),
                        landmarks=lm.astype(np.float32), aus=d[[f"{a}_r" for a in AU_NAMES]].to_numpy(np.float32))
    os.replace(args.out + ".tmp.npz", args.out)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{args.out}: {len(d)} frames, detected {d['success'].mean():.3f}, {len(d) / (time.time() - start):.1f} fps",
          flush=True)


if __name__ == "__main__":
    main()
