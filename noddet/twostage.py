"""Two-stage ヘッドジェスチャー検出モデル (annotation aid, offline, head only, Chiba):
検出用モデル (any-gesture segments) -> 分類用モデル (none / nod / shake / tilt / other per segment).

Classifier training segments (chiba_train): annotated segments of each class with random boundary jitter, plus the
detector's own segments on chiba_train labelled by the annotated segment they overlap most (or "none").
Classifier selection: chiba_val end-to-end macro F1 (overlap matching) over nod / shake / tilt.
Report: chiba_test per class, overlap matching ("annot") and IoU >= 0.5 ("iou50").

uv run python -m noddet.twostage work/runs/DET/best.pt [--clf seq|stats] [--extra work/runs/GEST/best.pt] [--tag x]
--extra: a model with a gesture head (--w-gest); its per-frame nod / shake / tilt / other probabilities are
         appended to the classifier input (stacking).
"""
import argparse
import json
import os

import numpy as np
import torch
from torch import nn

from .data import FPS, GESTURES, NodDataset, load_splits
from .evaluate import decode, match_events, predict_session
from .usecase import GRID, load

CLS = ("none", "nod") + GESTURES  # classifier classes; "none" = detector false alarm
REAL = ("nod",) + GESTURES
CTX = 12  # context frames on each side of a segment (0.48 s)
MAXLEN = 200


def gt_events(it):
    return {"nod": it["nod_gt"], **it["gest_events"]}


def overlap_label(s, e, gts):
    best, lab = 0, 0
    for c, g in enumerate(REAL):
        for rs, re in gts[g]:
            ov = min(e, re) - max(s, rs)
            if ov > best:
                best, lab = ov, c + 1
    return lab


def seg_stats(x, s, e):
    s = int(min(max(s, 0), len(x) - 2))
    e = int(min(max(e, s + 2), len(x)))
    z = x[s:e]
    return np.nan_to_num(np.concatenate([z.std(0), np.ptp(z, 0), np.abs(z).mean(0), [np.log(e - s + 1)]]))


def seg_window(x, s, e):
    """(L, D + 1) frames [s - CTX, e + CTX) with an inside-segment indicator channel."""
    a, b = max(0, s - CTX), min(len(x), e + CTX)
    if b - a > MAXLEN:  # long segments: keep the start (onset) part
        b = a + MAXLEN
    w = x[a:b]
    inside = ((np.arange(a, b) >= s) & (np.arange(a, b) < e)).astype(np.float32)[:, None]
    return np.concatenate([w, inside], 1).astype(np.float32)


class SeqClf(nn.Module):
    def __init__(self, dim, n, h=64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(dim, h, 5, padding=2), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Conv1d(h, h, 5, padding=2), nn.ReLU())
        self.gru = nn.GRU(h, h, batch_first=True, bidirectional=True)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * h, n))

    def forward(self, x, mask, inside):
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        y, _ = self.gru(y)
        m = (inside * mask)[..., None]
        mean = (y * m).sum(1) / m.sum(1).clamp(min=1)
        mx = y.masked_fill(m == 0, -1e4).max(1).values
        return self.out(torch.cat([mean, mx], -1))


def batchify(wins):
    L = max(len(w) for w in wins)
    X = np.zeros((len(wins), L, wins[0].shape[1]), np.float32)
    M = np.zeros((len(wins), L), np.float32)
    for i, w in enumerate(wins):
        X[i, :len(w)], M[i, :len(w)] = w, 1
    X, M = torch.from_numpy(X), torch.from_numpy(M)
    return X, M, X[..., -1]


def per_class_metrics(pred, items):
    """pred: per item list of (s, e, class_idx>=1); overlap and IoU>=0.5 matching per real class."""
    out = {}
    for c, g in enumerate(REAL):
        tp_o = tp_i = npred = nref = 0
        for evs, it in zip(pred, items):
            ref = gt_events(it)[g]
            ev = [(s, e) for s, e, k in evs if k == c + 1]
            npred += len(ev)
            nref += len(ref)
            tp_i += len(match_events(ev, ref, 0.5))
            used = set()
            for s, e in ev:
                cand = [(min(e, re) - max(s, rs), j) for j, (rs, re) in enumerate(ref)
                        if min(e, re) > max(s, rs) and j not in used]
                if cand:
                    used.add(max(cand)[1])
                    tp_o += 1
        for name, tp in (("annot", tp_o), ("iou50", tp_i)):
            P, R = tp / max(npred, 1), tp / max(nref, 1)
            out[f"{g}/{name}"] = dict(P=P, R=R, F1=2 * P * R / max(P + R, 1e-9), n_ref=nref, n_pred=npred)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("det")
    ap.add_argument("--clf", default="seq", choices=["seq", "stats"])
    ap.add_argument("--extra", default=None)
    ap.add_argument("--no-detseg", action="store_true", help="train the classifier on annotated segments only")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--det-low", type=float, default=None,
                    help="detector on/off threshold for the classifier's training / selection segments (recall-oriented); "
                         "then the test-time detector threshold and per-class score weights are tuned on val (macro F1)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, stats, feats, gap = load(args.det, device)
    merge = int(round(gap * FPS))
    sp = load_splits()
    nod_feats = tuple(f for f in feats if f != "anyg")
    data = {}
    for k in ("chiba_train", "chiba_val", "chiba_test"):
        items = NodDataset([], stats=stats, features=feats, merge_gap=gap, chiba_sessions=sp[k]).items
        nod_items = NodDataset([], stats=stats, features=nod_feats, merge_gap=gap, chiba_sessions=sp[k]).items
        for it, ni in zip(items, nod_items):
            it["nod_gt"] = ni["nod_events"]  # nod-only annotated events (the detector target is any gesture)
        with torch.no_grad():
            for it in items:
                p = predict_session(model, it, None, False, False, device)
                it["p"] = p if p.ndim == 1 else p[:, 0]
        data[k] = items
    if args.extra:  # stacking: per-frame gesture probabilities of a 4-channel model
        from .gesture_eval import ClassView
        em, est, efeats, egap = load(args.extra, device)
        for k, items in data.items():
            eitems = NodDataset([], stats=est, features=efeats, merge_gap=egap, chiba_sessions=sp[k]).items
            for it, ei in zip(items, eitems):
                with torch.no_grad():
                    it["xp"] = np.stack([predict_session(ClassView(em, c).eval(), ei, None, False, False, device)
                                         for c in range(-1, len(GESTURES))], 1)
    frame_x = lambda it: np.concatenate([it["head"], it["p"][:, None]] + ([it["xp"]] if "xp" in it else []), 1)

    # detector thresholds: best any-gesture overlap F1 on val, and a recall-oriented point (lower `on`)
    def any_f1(items, on, off):
        tp = npred = nref = 0
        for it in items:
            ev = decode(it["p"], on, off, None, 3, merge)
            ref = it["nod_events"]
            npred += len(ev)
            nref += len(ref)
            tp += sum(any(min(e, re) > max(s, rs) for rs, re in ref) for s, e, _ in ev)
        P, R = tp / max(npred, 1), tp / max(nref, 1)
        return 2 * P * R / max(P + R, 1e-9), R
    best = max(GRID, key=lambda g: any_f1(data["chiba_val"], *g)[0])
    print(f"detector val any-gesture overlap F1 {any_f1(data['chiba_val'], *best)[0]:.3f} at on/off {best}", flush=True)

    def segments(items, on, off):
        return [[(s, e) for s, e, _ in decode(it["p"], on, off, None, 3, merge)] for it in items]

    # classifier training set
    def examples(items, det_segs, jitter):
        X, Y = [], []
        for it, segs in zip(items, det_segs if det_segs is not None else [None] * len(items)):
            x, gts = frame_x(it), gt_events(it)
            pool = []
            for c, g in enumerate(REAL):
                for s, e in gts[g]:
                    for _ in range(jitter):
                        d = rng.integers(-5, 6, 2) if jitter > 1 else (0, 0)
                        s2, e2 = int(np.clip(s + d[0], 0, len(x) - 2)), int(np.clip(e + d[1], s + 2, len(x)))
                        pool.append((s2, e2, c + 1))
            if segs is not None:
                pool += [(s, e, overlap_label(s, e, gts)) for s, e in segs]
            for s, e, lab in pool:
                X.append(seg_window(x, s, e) if args.clf == "seq" else seg_stats(x, s, e).astype(np.float32))
                Y.append(lab)
        return X, np.array(Y)
    seg_th = (args.det_low, args.det_low) if args.det_low is not None else best
    tr_segs = None if args.no_detseg else segments(data["chiba_train"], *seg_th)
    Xtr, Ytr = examples(data["chiba_train"], tr_segs, 3)
    print("classifier train examples per class", dict(zip(CLS, np.bincount(Ytr, minlength=len(CLS)))), flush=True)
    cnt = np.bincount(Ytr, minlength=len(CLS)).astype(np.float64)
    w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32, device=device)
    w = w / w.mean()
    if args.clf == "stats":
        Xs = np.stack(Xtr)
        mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
        net = nn.Sequential(nn.Linear(Xs.shape[1], 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, len(CLS))).to(device)
        enc = lambda X: (torch.from_numpy((np.stack(X) - mu) / sd).float().to(device),)
        fwd = lambda xb: net(*xb)
    else:
        net = SeqClf(Xtr[0].shape[1], len(CLS)).to(device)
        enc = lambda X: tuple(t.to(device) for t in batchify(X))
        fwd = lambda xb: net(*xb)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)

    def seg_probs(items, segs):
        out = []
        net.eval()
        with torch.no_grad():
            for it, ss in zip(items, segs):
                x = frame_x(it)
                if not ss:
                    out.append(np.zeros((0, len(CLS)), np.float32))
                    continue
                X = [seg_window(x, s, e) if args.clf == "seq" else seg_stats(x, s, e).astype(np.float32) for s, e in ss]
                out.append(torch.cat([torch.softmax(fwd(enc(X[i:i + 256])), -1)
                                      for i in range(0, len(X), 256)]).cpu().numpy())
        return out

    def decide(items, segs, probs, bias=None):
        bias = np.ones(len(CLS)) if bias is None else bias
        out = []
        for it, ss, pr in zip(items, segs, probs):
            k = (pr * bias).argmax(1) if len(pr) else []
            out.append([(s, e, int(kk), float(pr[j, kk]) * float(it["p"][s:e].max()))
                        for j, ((s, e), kk) in enumerate(zip(ss, k)) if kk > 0])
        return out

    def classify(items, segs, bias=None):
        return decide(items, segs, seg_probs(items, segs), bias)

    def macro(items, pred):
        m = per_class_metrics([[(s, e, k) for s, e, k, _ in ev] for ev in pred], items)
        return np.mean([m[f"{g}/annot"]["F1"] for g in ("nod", "shake", "tilt")])
    val_segs = segments(data["chiba_val"], *seg_th)
    order = np.arange(len(Xtr))
    best_score, best_state = -1, None
    for ep in range(40):
        net.train()
        rng.shuffle(order)
        for i in range(0, len(order), 128):
            idx = order[i:i + 128]
            loss = nn.functional.cross_entropy(fwd(enc([Xtr[j] for j in idx])),
                                               torch.from_numpy(Ytr[idx]).to(device), weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m = per_class_metrics([[(s, e, k) for s, e, k, _ in ev] for ev in classify(data["chiba_val"], val_segs)],
                              data["chiba_val"])
        score = np.mean([m[f"{g}/annot"]["F1"] for g in ("nod", "shake", "tilt")])
        if score > best_score:
            best_score, best_state = score, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    print(f"classifier val macro F1 (nod/shake/tilt, overlap) {best_score:.3f}", flush=True)
    bias = np.ones(len(CLS))
    if args.det_low is not None:  # tune the test-time detector threshold and per-class weights on val
        cands = sorted({round(float(t), 2) for t in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, best[0], args.det_low)})
        vc = {t: (segments(data["chiba_val"], t, t),) for t in cands}
        vc = {t: (sg[0], seg_probs(data["chiba_val"], sg[0])) for t, sg in vc.items()}
        grid_w = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
        best_v, best_cfg = -1, None
        for t, (sg, pr) in vc.items():
            b = np.ones(len(CLS))
            for _ in range(2):  # coordinate ascent over none / shake / tilt / other weights
                for c in (0, 2, 3, 4):
                    scores = []
                    for wv in grid_w:
                        b2 = b.copy(); b2[c] = wv
                        scores.append((macro(data["chiba_val"], decide(data["chiba_val"], sg, pr, b2)), wv))
                    b[c] = max(scores)[1]
            v = macro(data["chiba_val"], decide(data["chiba_val"], sg, pr, b))
            if v > best_v:
                best_v, best_cfg = v, (t, b.copy())
        best = (best_cfg[0], best_cfg[0])
        bias = best_cfg[1]
        print(f"tuned on val: detector on/off {best}, class weights {dict(zip(CLS, bias))}, val macro F1 {best_v:.3f}",
              flush=True)
    test_pred = classify(data["chiba_test"], segments(data["chiba_test"], *best), bias)
    res = per_class_metrics([[(s, e, k) for s, e, k, _ in ev] for ev in test_pred], data["chiba_test"])
    oracle = classify(data["chiba_test"], [sorted(s for g in REAL for s in gt_events(it)[g]) for it in data["chiba_test"]], bias)
    res_or = per_class_metrics([[(s, e, k) for s, e, k, _ in ev] for ev in oracle], data["chiba_test"])
    for g in REAL:
        a, i, o = res[f"{g}/annot"], res[f"{g}/iou50"], res_or[f"{g}/annot"]
        print(f"{g:6s} (test n {a['n_ref']:4d}) annot P {a['P']:.3f} R {a['R']:.3f} F1 {a['F1']:.3f} | "
              f"iou50 F1 {i['F1']:.3f} | oracle-segment F1 {o['F1']:.3f}", flush=True)
    tag = args.tag or (f"{args.clf}{'_x' if args.extra else ''}{'_gtonly' if args.no_detseg else ''}"
                       f"{f'_low{args.det_low}' if args.det_low is not None else ''}")
    with open(os.path.join(os.path.dirname(args.det), f"twostage_{tag}.json"), "w") as f:
        json.dump(dict(args=vars(args), det_on_off=best, class_weights=bias.tolist(), test=res, oracle=res_or), f, indent=1)


if __name__ == "__main__":
    main()
