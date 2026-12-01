"""Evaluate a CCDb-HG model (trained with --ccdb) on the paper's test subjects.

- CCDb-HG protocol (noddet/ccdb_metric.py, 30 fps: majority vote marge 5, Dice >= 0.1 association, frame F1
  without +-2 boundary frames). Frame threshold: 0.5 (= their argmax) and tuned on our val subjects.
- Our protocol: hysteresis decoding tuned on val, one-to-one event F1 at IoU >= 0.5.
uv run python -m noddet.ccdb_eval work/runs/ccdb_lmk_hp_gaze/best.pt
"""
import argparse
import json
import os

import numpy as np
import torch

from .ccdb import videos
from .ccdb_metric import ccdb_scores
from .data import NodDataset
from .evaluate import evaluate, predict_session, tune_thresholds
from .model import build_model

CHUNKS = {"offline": None, "online_0ms": 1, "online_267ms": 9}  # 30 fps: lookahead (chunk-1)/30 s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(ck["cfg"]).to(device).eval()
    model.load_state_dict(ck["state"])
    stats = dict(np.load(os.path.join(os.path.dirname(args.ckpt), "stats.npz")))
    feats = ck["features"]
    val, test = (NodDataset([], stats=stats, features=feats, ccdb_videos=videos(k)).items for k in ("val", "test"))
    res = {}
    for cname, chunk in CHUNKS.items():
        vp = [predict_session(model, it, chunk, False, False, device) for it in val]
        tp = [predict_session(model, it, chunk, False, False, device) for it in test]
        p1 = lambda pr: pr if pr.ndim == 1 else pr[:, 0]
        vy, ty = [it["nod"] > 0.5 for it in val], [it["nod"] > 0.5 for it in test]
        thr = max(np.arange(0.2, 0.81, 0.05),
                  key=lambda t: ccdb_scores([p1(p) >= t for p in vp], vy)["event_f1"])
        for tag, t in (("thr0.5", 0.5), ("tuned", thr)):
            r = ccdb_scores([p1(p) >= t for p in tp], ty)
            res[f"ccdb_protocol/{cname}/{tag}"] = dict(thr=float(t), **{k: float(v) for k, v in r.items()})
            print(f"CCDb protocol {cname:13s} {tag:6s} thr {t:.2f} evF1 {r['event_f1']:.3f} "
                  f"(P {r['event_p']:.3f} R {r['event_r']:.3f}) frF1 {r['frame_f1']:.3f}", flush=True)
        params, _ = tune_thresholds(vp, val, chunk, 0)
        r = evaluate(tp, test, params["on"], params["off"], params["split"], chunk, reg=params.get("reg"))
        res[f"iou0.5/{cname}"] = dict(**params, **{k: float(v) for k, v in r.items()})
        print(f"IoU0.5        {cname:13s} evF1 {r['event_f1']:.3f} (P {r['event_p']:.3f} R {r['event_r']:.3f}) "
              f"frF1 {r['frame_f1']:.3f}", flush=True)
    with open(os.path.join(os.path.dirname(args.ckpt), "ccdb_test_results.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
