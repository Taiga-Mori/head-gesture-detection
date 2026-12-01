"""Measure Mimi encoder speed on CPU in streaming (80 ms chunks) and batch modes."""
import argparse
import time

import torch
from huggingface_hub import hf_hub_download
from moshi.models import loaders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--seconds", type=float, default=20.0)
    args = ap.parse_args()

    mimi = loaders.get_mimi(hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME), device="cpu")
    mimi.eval()
    sr, fs = mimi.sample_rate, mimi.frame_size
    n_frames = int(args.seconds * mimi.frame_rate)
    wav = torch.randn(1, 1, n_frames * fs) * 0.1
    print(f"sample_rate={sr} frame_size={fs} frame_rate={mimi.frame_rate}")

    for th in args.threads:
        torch.set_num_threads(th)
        with torch.no_grad():
            t = time.perf_counter()
            emb = mimi.encode_to_latent(wav, quantize=False)
            batch = time.perf_counter() - t
            with mimi.streaming(batch_size=1):
                for i in range(5):  # warmup
                    mimi.encode_to_latent(wav[..., i * fs:(i + 1) * fs], quantize=False)
                lat = []
                for i in range(5, n_frames):
                    t = time.perf_counter()
                    mimi.encode_to_latent(wav[..., i * fs:(i + 1) * fs], quantize=False)
                    lat.append(time.perf_counter() - t)
        lat.sort()
        print(f"threads={th}: batch RTF={batch / args.seconds:.3f} emb={tuple(emb.shape)} | "
              f"stream per-80ms-chunk mean={1e3 * sum(lat) / len(lat):.1f}ms "
              f"p95={1e3 * lat[int(0.95 * len(lat))]:.1f}ms RTF={sum(lat) / (len(lat) * fs / sr):.3f}")


if __name__ == "__main__":
    main()
