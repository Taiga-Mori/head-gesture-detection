"""Precompute unquantized Mimi latents (12.5 Hz, 512-dim) for each speaker channel.

Runs Mimi in streaming mode so the features match what the online system sees.
Output: <out_dir>/<session>_<s1|s2>.npy, float16 (T, 512); frame k covers audio [80k, 80k+80) ms.
"""
import argparse
import glob
import os

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from moshi.models import loaders
from scipy.signal import resample_poly
from tqdm import tqdm

CHUNK_FRAMES = 125  # 10 s per streaming step


@torch.no_grad()
def encode(mimi, wav, device):
    fs = mimi.frame_size
    n = len(wav) // fs
    # Pad to whole chunks (CUDA graphs need fixed shapes); Mimi is causal, so padding only affects frames >= n.
    n_pad = -(-n // CHUNK_FRAMES) * CHUNK_FRAMES
    x = torch.zeros(n_pad * fs, device=device)
    x[: n * fs] = torch.from_numpy(wav[: n * fs]).to(device)
    x = x[None, None]
    out = []
    with mimi.streaming(batch_size=1):
        for i in range(0, n_pad, CHUNK_FRAMES):
            out.append(mimi.encode_to_latent(x[..., i * fs:(i + CHUNK_FRAMES) * fs], quantize=False))
    return torch.cat(out, -1)[0, :, :n].T.cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", default="/n/work6/inoue/maai-data/maai-f2f-jp-2025/data/audio_bleedfree_v2_16k")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "work", "features", "mimi"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mimi = loaders.get_mimi(hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME), device=args.device).eval()
    for path in tqdm(sorted(glob.glob(os.path.join(args.audio_dir, "*_audio_s[12].wav")))):
        name = os.path.basename(path).replace("_audio", "").replace(".wav", "")
        out = os.path.join(args.out_dir, name + ".npy")
        if os.path.exists(out):
            continue
        wav, sr = sf.read(path, dtype="float32")
        assert sr == 16000, path
        wav = resample_poly(wav, 3, 2).astype(np.float32)  # 16k -> 24k
        np.save(out, encode(mimi, wav, args.device))


if __name__ == "__main__":
    main()
