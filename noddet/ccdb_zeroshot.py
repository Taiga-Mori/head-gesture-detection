"""Reference evaluation on CCDb-HG of a model trained on Kyoto / Chiba with head5 features (no CCDb training).

CCDb-HG released cues (noddet/ccdb.py cache, 30 fps) -> head5 features on the 25 Hz model grid:
  pose: release columns are [yaw, roll, pitch] (rad) with yaw / roll opposite to MediaPipe ->
        [pitch, -yaw, -roll] in degrees; pts5: the released 5 landmarks (pixels; scale is normalised away).
Head only (no audio). Predictions are mapped back to the 30 fps annotation frames for the CCDb-HG protocol
(noddet/ccdb_metric.py); our IoU >= 0.5 event F1 is computed on the 25 Hz grid.
Thresholds: "kyoto" = tuned on Kyoto val (fully zero-shot); "ccdb" = tuned on our CCDb val subjects.
uv run python -m noddet.ccdb_zeroshot work/runs/kato_h5/best.pt
"""
import argparse
import json
import os

import numpy as np
import torch

from .ccdb import CACHE, videos
from .ccdb_metric import ccdb_scores
from .data import FPS, NodDataset, boundary_targets, head5_from_raw, load_splits
from .evaluate import evaluate, predict_session, tune_thresholds
from .model import build_model

CCDB_FPS = 30.0
CHUNKS = {"offline": None, "online_0ms": 1, "online_280ms": 8}


def ccdb_item25(name, features, stats):
    d = np.load(f"{CACHE}/{name}.npz")
    ok = ~d["error"]
    m = len(ok)
    t = np.arange(m) / CCDB_FPS
    n = int(t[-1] * FPS)
    raw = np.clip(np.searchsorted(t, (np.arange(n) + 1) / FPS, side="left") - 1, 0, m - 1)
    idx = np.where(ok, np.arange(m), 0)
    np.maximum.accumulate(idx, out=idx)
    src = idx[raw]
    p = np.degrees(d["head_pose"].astype(np.float64))
    pose = np.stack([p[:, 2], -p[:, 0], -p[:, 1]], 1)[src]
    x = head5_from_raw(pose, d["landmarks"].reshape(m, 5, 3)[src].astype(np.float64), ok[raw], features)
    x = ((x - stats["mean"]) / stats["std"]).astype(np.float32)
    nod30 = (d["label"] == "Nod")
    nod = nod30[raw].astype(np.float32)
    dd = np.diff(np.concatenate([[0], nod.astype(np.int8), [0]]))
    events = list(zip(np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)))
    n_m = (n + 1) // 2
    z = np.zeros((n_m, 512), np.float16)
    frame_bin = np.minimum((np.arange(m) * FPS / CCDB_FPS).astype(int), n - 1)  # 30 fps frame -> 25 Hz bin
    return dict(name=name, head=x, mimi_self=z, mimi_partner=z, nod=nod, nod_events=events,
                nod30=nod30, frame_bin=frame_bin, dist=boundary_targets(events, n))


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
    cval, ctest = ([ccdb_item25(v, feats, stats) for v in videos(k)] for k in ("val", "test"))
    kval = NodDataset(load_splits()["val"], stats=stats, features=feats, merge_gap=0.0).items
    p1 = lambda pr: pr if pr.ndim == 1 else pr[:, 0]
    res = {}
    for cname, chunk in CHUNKS.items():
        pred = {k: [predict_session(model, it, chunk, False, False, device) for it in its]
                for k, its in (("kval", kval), ("cval", cval), ("ctest", ctest))}
        to30 = lambda ps, its: [p1(p)[it["frame_bin"]] for p, it in zip(ps, its)]
        thr = {"kyoto": max(np.arange(0.2, 0.81, 0.05), key=lambda t: ccdb_scores(
                   [p1(p) >= t for p in pred["kval"]], [it["nod"] > 0.5 for it in kval], marge=4)["event_f1"]),
               "ccdb": max(np.arange(0.2, 0.81, 0.05), key=lambda t: ccdb_scores(
                   [p >= t for p in to30(pred["cval"], cval)], [it["nod30"] for it in cval])["event_f1"])}
        for tag, t in thr.items():
            r = ccdb_scores([p >= t for p in to30(pred["ctest"], ctest)], [it["nod30"] for it in ctest])
            res[f"ccdb_protocol/{cname}/thr_{tag}"] = dict(thr=float(t), **{k: float(v) for k, v in r.items()})
            print(f"CCDb protocol {cname:13s} thr from {tag:5s} {t:.2f} evF1 {r['event_f1']:.3f} "
                  f"(P {r['event_p']:.3f} R {r['event_r']:.3f}) frF1 {r['frame_f1']:.3f}", flush=True)
        for tag, (vp, vi) in {"kyoto": (pred["kval"], kval), "ccdb": (pred["cval"], cval)}.items():
            params, _ = tune_thresholds(vp, vi, chunk, 0)
            r = evaluate(pred["ctest"], ctest, params["on"], params["off"], params["split"], chunk)
            res[f"iou0.5/{cname}/thr_{tag}"] = dict(**params, **{k: float(v) for k, v in r.items()})
            print(f"IoU0.5        {cname:13s} thr from {tag:5s} evF1 {r['event_f1']:.3f} "
                  f"(P {r['event_p']:.3f} R {r['event_r']:.3f})", flush=True)
    with open(os.path.join(os.path.dirname(args.ckpt), "ccdb_zeroshot.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
