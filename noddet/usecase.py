"""Use-case evaluation (head-only and head+audio), thresholds tuned on validation, reported on test.

(1) real time: online, 0 ms lookahead (chunk=1). A nod is detected if an event triggers in
    [start - 0.2 s, end); one trigger per nod, others are false alarms. Latency = trigger - nod start.
(2) annotation aid: offline. A nod is found if a predicted segment overlaps it (one-to-one, largest overlap);
    best F1, and the precision at the operating points tuned for val recall >= 0.8 / 0.9;
    median onset / offset errors of matched pairs.

Several checkpoints = ensemble (per-frame nod probabilities averaged).
uv run python -m noddet.usecase work/runs/A/best.pt [work/runs/B/best.pt ...] [--out x.json] [--cpu]
"""
import argparse
import json
import os

import numpy as np
import torch

from .data import FPS, NodDataset, load_splits
from .evaluate import decode, predict_session
from .model import build_model

PRE = int(round(0.2 * FPS))
GRID = [(round(on, 2), round(off, 2)) for on in np.arange(0.05, 0.951, 0.05) for off in np.arange(0.05, on + 1e-6, 0.05)]
VALLEYS = (None, 0.3, 0.5, 0.7)
MODES = {"head": (False, False), "head+both": (True, True)}


def realtime(preds, items, on, off, merge):
    tp = fa = nref = 0
    lat = []
    for p, it in zip(preds, items):
        ref = it["nod_events"]
        nref += len(ref)
        used = set()
        rs = np.array([r[0] for r in ref]) if ref else np.zeros(0, int)
        for s, e, trig in decode(p, on, off, None, 3, merge):
            j = None
            for k in np.flatnonzero(rs - PRE <= trig):
                if trig < ref[k][1] and k not in used:
                    j = k
                    break
            if j is None:
                fa += 1
            else:
                used.add(j)
                tp += 1
                lat.append((trig - ref[j][0]) / FPS)
    P, R = tp / max(tp + fa, 1), tp / max(nref, 1)
    return dict(P=P, R=R, F1=2 * P * R / max(P + R, 1e-9),
                lat_med=float(np.median(lat)) if lat else 0.0, lat_p90=float(np.percentile(lat, 90)) if lat else 0.0)


def valley_split(ev, p, v, min_len=3):
    """Cut events at local minima of p below v (keeps neighbouring small nods apart at low thresholds)."""
    if v is None:
        return ev
    out = []
    for s, e, trig in ev:
        q = p[s:e]
        loc = np.flatnonzero((q[1:-1] < v) & (q[1:-1] <= q[:-2]) & (q[1:-1] < q[2:])) + 1
        bounds = [0] + [int(c) for c in loc if min_len <= c <= len(q) - min_len] + [len(q)]
        bounds = [b for i, b in enumerate(bounds) if i == 0 or b - bounds[i - 1] >= min_len or b == len(q)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a >= 1:
                out.append((s + a, s + b, s + a))
    return out


def annotation(preds, items, on, off, merge, valley=None):
    tp = npred = nref = 0
    ons, offs = [], []
    for p, it in zip(preds, items):
        ref = it["nod_events"]
        ev = valley_split(decode(p, on, off, None, 3, merge), p, valley)
        nref += len(ref)
        npred += len(ev)
        used = set()
        for s, e, _ in ev:
            ov = [(min(e, re) - max(s, rs), j) for j, (rs, re) in enumerate(ref)
                  if min(e, re) > max(s, rs) and j not in used]
            if ov:
                j = max(ov)[1]
                used.add(j)
                tp += 1
                ons.append(abs(s - ref[j][0]) / FPS)
                offs.append(abs(e - ref[j][1]) / FPS)
    P, R = tp / max(npred, 1), tp / max(nref, 1)
    return dict(P=P, R=R, F1=2 * P * R / max(P + R, 1e-9),
                on_err=float(np.median(ons)) if ons else 0.0, off_err=float(np.median(offs)) if offs else 0.0)


def load(ckpt, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model = build_model(ck["cfg"]).to(device).eval()
    model.load_state_dict(ck["state"])
    stats = dict(np.load(os.path.join(os.path.dirname(ckpt), "stats.npz")))
    return model, stats, ck["features"], ck.get("merge_gap", 0.0)


def ensemble_preds(models, split, chunk, us, up, device):
    """Averaged per-frame nod probability over models; items of the first model (labels are identical)."""
    sp = load_splits()
    acc, items0 = None, None
    for model, stats, feats, gap in models:
        if split.startswith("chiba"):
            ds = NodDataset([], stats=stats, features=feats, merge_gap=gap, chiba_sessions=sp[split])
        else:
            ds = NodDataset(sp[split], stats=stats, features=feats, merge_gap=gap)
        with torch.no_grad():
            ps = [predict_session(model, it, chunk, us, up, device) for it in ds.items]
        ps = [p if p.ndim == 1 else p[:, 0] for p in ps]
        acc = ps if acc is None else [a + p for a, p in zip(acc, ps)]
        items0 = items0 or ds.items
    return [a / len(models) for a in acc], items0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--annot-only", action="store_true")
    ap.add_argument("--chiba-only", action="store_true")
    args = ap.parse_args()
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    models = [load(c, device) for c in args.ckpts]
    merge = int(round(models[0][3] * FPS))
    res = {}
    for corp, vs, ts in [("kyoto", "val", "test"), ("chiba", "chiba_val", "chiba_test")][int(args.chiba_only):]:
        for mname, (us, up) in MODES.items():
            if not args.annot_only:
              vp, vi = ensemble_preds(models, vs, 1, us, up, device)
              tp, ti = ensemble_preds(models, ts, 1, us, up, device)
              g = max(GRID, key=lambda g: realtime(vp, vi, *g, merge)["F1"])
              r = realtime(tp, ti, *g, merge)
              res[f"{corp}/{mname}/realtime"] = dict(on=g[0], off=g[1], **r)
              print(f"{corp:5s} {mname:9s} realtime  : P {r['P']:.3f} R {r['R']:.3f} F1 {r['F1']:.3f} "
                    f"latency {r['lat_med'] * 1000:.0f} ms (p90 {r['lat_p90'] * 1000:.0f})", flush=True)
            vp, vi = ensemble_preds(models, vs, None, us, up, device)
            tp, ti = ensemble_preds(models, ts, None, us, up, device)
            AG = [g + (v,) for g in GRID for v in VALLEYS if v is None or v > g[1]]
            vals = {g: annotation(vp, vi, *g[:2], merge, g[2]) for g in AG}
            g = max(AG, key=lambda g: vals[g]["F1"])
            r = annotation(tp, ti, *g[:2], merge, g[2])
            res[f"{corp}/{mname}/annot"] = dict(on=g[0], off=g[1], valley=g[2], **r)
            line = (f"{corp:5s} {mname:9s} annotation: P {r['P']:.3f} R {r['R']:.3f} F1 {r['F1']:.3f} "
                    f"err on/off {r['on_err'] * 1000:.0f}/{r['off_err'] * 1000:.0f} ms valley {g[2]}")
            for tgt in (0.8, 0.9):
                ok = [g for g in AG if vals[g]["R"] >= tgt]
                if ok:
                    g = max(ok, key=lambda g: vals[g]["P"])
                    r = annotation(tp, ti, *g[:2], merge, g[2])
                    res[f"{corp}/{mname}/annot_r{int(tgt * 100)}"] = dict(on=g[0], off=g[1], valley=g[2], **r)
                    line += f" | @valR{tgt}: P {r['P']:.3f} R {r['R']:.3f}"
                else:
                    line += f" | @valR{tgt}: unreachable (max {max(v['R'] for v in vals.values()):.3f})"
            print(line, flush=True)
    out = args.out or os.path.join(os.path.dirname(args.ckpts[0]), "usecase.json")
    with open(out, "w") as f:
        json.dump(dict(ckpts=args.ckpts, results=res), f, indent=1)


if __name__ == "__main__":
    main()
