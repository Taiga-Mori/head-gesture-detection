"""Mimi latents for Chiba3Party (3-party): self = own headset channel, partner = sum of the other two.

Every channel is brought to the training audio's band and level first: resampled to 16 kHz (as the training
audio), then scaled so its active level matches the training corpus (ACTIVE_LEVEL), then 16k -> 24k for Mimi.
Output: <out_dir>/<sess><A|B|C>_self.npy and _partner.npy, float16 (T, 512).
"""
import argparse
import glob
import os
import random

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download
from moshi.models import loaders
from scipy.signal import resample_poly

from extract_mimi import encode

WAV_DIR = "/n/work6/mori/Data/Chiba3Party/wav"
TRAIN_AUDIO = "/n/work6/inoue/maai-data/maai-f2f-jp-2025/data/audio_bleedfree_v2_16k"


def active_level(x, sr=16000, top=0.1):
    """RMS over the loudest `top` fraction of 40 ms frames (speech level, independent of how much one talks)."""
    hop = int(sr * 0.04)
    e = (x[: len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1)
    return float(np.sqrt(np.mean(np.sort(e)[-max(1, int(len(e) * top)):])))


def load16(path):
    x, sr = sf.read(path, dtype="float32")
    if sr == 48000:
        x = resample_poly(x, 1, 3).astype(np.float32)
    assert sr in (16000, 48000), path
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "work", "features_chiba", "mimi"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--wav-pattern", default=WAV_DIR + "/chiba{sess}-{p}.wav",
                    help="per-person input; fields sess, p (A/B/C), i (1/2/3), e.g. bleed-removed "
                         "work/chiba/audio_bleed_new/{sess}_s{i}.wav")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train = sorted(glob.glob(f"{TRAIN_AUDIO}/*_audio_s[12].wav"))
    random.Random(0).shuffle(train)
    target = float(np.median([active_level(sf.read(p, dtype="float32")[0]) for p in train[:40]]))
    print(f"target active level {target:.4f} (median of {min(40, len(train))} training channels)", flush=True)

    mimi = loaders.get_mimi(hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME), device=args.device).eval()
    sessions = sorted({os.path.basename(p)[5:9] for p in glob.glob(f"{WAV_DIR}/chiba*-A.wav")})
    for sess in sessions:
        ch = {}
        for p in "ABC":
            x = load16(args.wav_pattern.format(sess=sess, p=p, i="ABC".index(p) + 1))
            g = target / active_level(x)
            ch[p] = x * g
            print(f"{sess}{p}: gain {20 * np.log10(g):+.1f} dB", flush=True)
        for p in "ABC":
            others = [ch[q] for q in "ABC" if q != p]
            for kind, x in [("self", ch[p]), ("partner", others[0] + others[1])]:
                out = os.path.join(args.out_dir, f"{sess}{p}_{kind}.npy")
                if not os.path.exists(out):
                    np.save(out, encode(mimi, resample_poly(x, 3, 2).astype(np.float32), args.device))


if __name__ == "__main__":
    main()
