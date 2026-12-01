"""Error analysis of a checkpoint on the validation split (offline unless --chunk is given).

uv run python -m noddet.analyze work/runs/base/best.pt
"""
import argparse
import os

import numpy as np
import torch

from .data import HOP, NodDataset, load_splits
from .evaluate import decode, match_events, predict_session, tune_thresholds
from .model import build_model


def overlaps(a, bs):
    return [j for j, b in enumerate(bs) if min(a[1], b[1]) > max(a[0], b[0])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--no-audio", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(ck["cfg"]).to(device).eval()
    model.load_state_dict(ck["state"])
    stats = dict(np.load(os.path.join(os.path.dirname(args.ckpt), "stats.npz")))
    ds = NodDataset(load_splits()["val"], stats=stats, features=ck.get("features", ("head",)))
    use = not args.no_audio
    probs = [predict_session(model, it, args.chunk, use, use, device) for it in ds.items]
    params, r = tune_thresholds(probs, ds.items, args.chunk)
    print(f"params {params}: {r}")
    dec = lambda p: decode(p, params["on"], params["off"], params["split"])

    cnt = dict(tp=0, miss=0, merged=0, split=0, boundary=0, fp=0, fp_near=0, n_ref=0, n_pred=0)
    dur_hit, dur_all = np.zeros(6), np.zeros(6)
    bins = [0, 0.25, 0.4, 0.6, 1.0, 2.0, 99]
    for iou_th in [0.1, 0.3, 0.5]:
        tp = npred = nref = 0
        for p, it in zip(probs, ds.items):
            pred, ref = dec(p), it["nod_events"]
            tp += len(match_events(pred, ref, iou_th)); npred += len(pred); nref += len(ref)
        print(f"IoU>={iou_th}: P {tp / npred:.3f} R {tp / nref:.3f} F1 {2 * tp / (npred + nref):.3f}")
    for p, it in zip(probs, ds.items):
        pred, ref = dec(p), it["nod_events"]
        pred2 = [(s, e) for s, e, _ in pred]
        m = match_events(pred, ref)
        hit_r = {j for _, j in m}
        hit_p = {i for i, _ in m}
        cnt["n_ref"] += len(ref); cnt["n_pred"] += len(pred); cnt["tp"] += len(m)
        for j, rr in enumerate(ref):
            d = (rr[1] - rr[0]) * HOP
            b = np.searchsorted(bins, d) - 1
            dur_all[b] += 1
            if j in hit_r:
                dur_hit[b] += 1
                continue
            ov = overlaps(rr, pred2)
            if not ov:
                cnt["miss"] += 1
            elif any(len(overlaps(pred2[i], ref)) > 1 for i in ov):
                cnt["merged"] += 1
            elif len(ov) > 1:
                cnt["split"] += 1
            else:
                cnt["boundary"] += 1
        for i, pp in enumerate(pred2):
            if i in hit_p:
                continue
            if not overlaps(pp, ref):
                near = overlaps((pp[0] - 12, pp[1] + 12), ref)
                cnt["fp_near" if near else "fp"] += 1
    print("unmatched refs: miss (no overlap) {miss}, merged into one pred {merged}, split {split}, "
          "boundary IoU<.5 {boundary} / {n_ref}".format(**cnt))
    print("unmatched preds w/o overlap: isolated {fp}, within 0.5s of a nod {fp_near} / {n_pred}".format(**cnt))
    for k in range(6):
        print(f"ref duration {bins[k]:.2f}-{bins[k + 1]:.2f}s: n={int(dur_all[k])} recall {dur_hit[k] / max(1, dur_all[k]):.3f}")


if __name__ == "__main__":
    main()
