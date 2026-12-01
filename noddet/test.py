"""Evaluate a checkpoint on the test split over the modality x latency grid.

Thresholds are tuned on the validation split for each condition, then applied to test.
uv run python -m noddet.test work/runs/base/best.pt
"""
import argparse
import json
import os

import numpy as np
import torch

from .data import FPS, NodDataset, load_splits
from .evaluate import evaluate, predict_session, tune_thresholds
from .model import build_model

MODALITIES = {"head": (False, False), "head+self": (True, False), "head+partner": (False, True),
              "head+both": (True, True)}
CHUNKS = {"online_0ms": 1, "online_120ms": 4, "online_280ms": 8, "offline": None}  # lookahead = (chunk-1) frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(ck["cfg"]).to(device).eval()
    model.load_state_dict(ck["state"])
    stats = dict(np.load(os.path.join(os.path.dirname(args.ckpt), "stats.npz")))
    splits = load_splits()
    feats, gap = ck.get("features", ("head",)), ck.get("merge_gap", 0.0)
    merge = int(round(gap * FPS))
    val_ds, test_ds = (NodDataset(splits["val"], stats=stats, features=feats, merge_gap=gap,
                                  dual=ck["cfg"].get("arch") == "dual"),
                       NodDataset(splits["test"], stats=stats, features=feats, merge_gap=gap,
                                  dual=ck["cfg"].get("arch") == "dual"))

    results = {}
    for mname, (us, up) in MODALITIES.items():
        for cname, chunk in CHUNKS.items():
            vp = [predict_session(model, it, chunk, us, up, device) for it in val_ds.items]
            params, _ = tune_thresholds(vp, val_ds.items, chunk, merge)
            tp = [predict_session(model, it, chunk, us, up, device) for it in test_ds.items]
            r = evaluate(tp, test_ds.items, params["on"], params["off"], params["split"], chunk, merge=merge,
                         reg=params.get("reg"))
            results[f"{mname}/{cname}"] = dict(**params, **{k: float(v) for k, v in r.items()})
            print(f"{mname:13s} {cname:13s} evF1 {r['event_f1']:.3f} (P {r['event_p']:.3f} R {r['event_r']:.3f}) "
                  f"frF1 {r['frame_f1']:.3f} delay {r['delay_median'] * 1000:.0f}ms", flush=True)
    with open(os.path.join(os.path.dirname(args.ckpt), "test_results.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
