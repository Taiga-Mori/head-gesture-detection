"""Evaluate a checkpoint on the Chiba3Party (3-party) test groups over the modality x latency grid.

Thresholds are tuned per condition on the Chiba validation groups (splits.json: chiba_val / chiba_test).
uv run python -m noddet.chiba work/runs/joint/best.pt
"""
import argparse
import json
import os

import numpy as np
import torch

from .data import FPS, NodDataset, load_splits
from .evaluate import evaluate, predict_session, tune_thresholds
from .model import build_model
from .test import CHUNKS, MODALITIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(ck["cfg"]).to(device).eval()
    model.load_state_dict(ck["state"])
    stats = dict(np.load(os.path.join(os.path.dirname(args.ckpt), "stats.npz")))
    feats, gap = ck.get("features", ("head",)), ck.get("merge_gap", 0.0)
    merge = int(round(gap * FPS))
    splits = load_splits()
    val, test = (NodDataset([], stats=stats, features=feats, merge_gap=gap, chiba_sessions=splits[k]).items
                 for k in ("chiba_val", "chiba_test"))
    print(f"Chiba val {len(val)} / test {len(test)} videos, test nod events "
          f"{sum(len(it['nod_events']) for it in test)}", flush=True)

    results = {}
    for mname, (us, up) in MODALITIES.items():
        for cname, chunk in CHUNKS.items():
            params, _ = tune_thresholds([predict_session(model, it, chunk, us, up, device) for it in val], val,
                                        chunk, merge)
            preds = [predict_session(model, it, chunk, us, up, device) for it in test]
            r = evaluate(preds, test, params["on"], params["off"], params["split"], chunk, merge=merge,
                         reg=params.get("reg"))
            results[f"{mname}/{cname}"] = dict(**params, **{k: float(v) for k, v in r.items()})
            print(f"{mname:13s} {cname:13s} evF1 {r['event_f1']:.3f} (P {r['event_p']:.3f} R {r['event_r']:.3f}) "
                  f"frF1 {r['frame_f1']:.3f} delay {r['delay_median'] * 1000:.0f}ms", flush=True)
    with open(os.path.join(os.path.dirname(args.ckpt), "chiba_test_results.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
