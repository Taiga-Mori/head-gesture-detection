"""Per-class evaluation of a 4-gesture model (nod + shake / tilt / other) on Chiba, head only.
Thresholds tuned on Chiba val per class and metric, reported on Chiba test:
  iou50     : event F1 with IoU >= 0.5 matching (offline)
  annot     : overlap matching (offline, annotation aid; noddet.usecase.annotation)
  realtime  : trigger in [start - 0.2 s, end) (online, 0 ms lookahead; noddet.usecase.realtime)
uv run python -m noddet.gesture_eval work/runs/X/best.pt [--cpu]
"""
import argparse
import json
import os

import numpy as np
import torch
from torch import nn

from .data import FPS, GESTURES, NodDataset, load_splits
from .evaluate import decode, match_events, predict_session
from .usecase import GRID, annotation, load, realtime


class ClassView(nn.Module):
    """Exposes gesture channel c as the "nod" output so the nod evaluation code can be reused."""

    def __init__(self, base, c):
        super().__init__()
        self.base, self.c = base, c

    def forward(self, *a, **k):
        out = self.base(*a, **k)
        return dict(nod=out["nod"] if self.c < 0 else out["gest"][..., self.c])


def iou50(preds, items, on, off, merge):
    tp = npred = nref = 0
    for p, it in zip(preds, items):
        ev = decode(p, on, off, None, 3, merge)
        tp += len(match_events(ev, it["nod_events"], 0.5))
        npred += len(ev)
        nref += len(it["nod_events"])
    P, R = tp / max(npred, 1), tp / max(nref, 1)
    return dict(P=P, R=R, F1=2 * P * R / max(P + R, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    model, stats, feats, gap = load(args.ckpt, device)
    merge = int(round(gap * FPS))
    sp = load_splits()
    sets = {k: NodDataset([], stats=stats, features=feats, merge_gap=gap, chiba_sessions=sp[k]).items
            for k in ("chiba_val", "chiba_test")}
    res = {}
    for c, g in [(-1, "nod")] + list(enumerate(GESTURES)):
        view = ClassView(model, c).eval()
        items = {k: [dict(it, nod_events=it["nod_events"] if c < 0 else it["gest_events"][g]) for it in v]
                 for k, v in sets.items()}
        n_test = sum(len(it["nod_events"]) for it in items["chiba_test"])
        for name, chunk, fn in [("iou50", None, iou50), ("annot", None, annotation), ("realtime", 1, realtime)]:
            with torch.no_grad():
                pv = [predict_session(view, it, chunk, False, False, device) for it in items["chiba_val"]]
                pt = [predict_session(view, it, chunk, False, False, device) for it in items["chiba_test"]]
            g_best = max(GRID, key=lambda gg: fn(pv, items["chiba_val"], *gg, merge)["F1"])
            r = fn(pt, items["chiba_test"], *g_best, merge)
            res[f"{g}/{name}"] = dict(on=g_best[0], off=g_best[1], n_test=n_test, **r)
            print(f"{g:6s} {name:8s} (test n {n_test:4d}): P {r['P']:.3f} R {r['R']:.3f} F1 {r['F1']:.3f}", flush=True)
    with open(os.path.join(os.path.dirname(args.ckpt), "gesture_results.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
