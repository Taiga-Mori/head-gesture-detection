"""Nod metrics following the CCDb-HG protocol (Vuillecard et al., FG 2024; idiap/ccdbhg-head-gesture-recognition,
src/metrics.py: EventDetectionAssociation @ 0.1 = "used for event detection in our paper", FrameClassification).

- frame prediction -> majority vote over 2*marge+1 frames (marge=5 at 30 fps)
- events of <= marge frames are dropped (both prediction and reference)
- event precision: a predicted event is correct if its overlap-F1 (Dice) with ANY reference event >= th
  event recall: a reference event is found if its Dice with ANY predicted event >= th (no one-to-one matching)
- frame F1: frames within +-transition of reference event boundaries are ignored
"""
import numpy as np


def smooth(pred, marge):
    """Binary majority vote over a (2*marge+1) window, zero-padded (ties impossible: odd window)."""
    if marge == 0 or len(pred) <= 2 * marge:
        return pred.astype(bool)
    c = np.convolve(pred.astype(int), np.ones(2 * marge + 1, int), mode="same")
    return c > marge


def get_events(y, marge, faithful=True):
    """Runs of True as inclusive (start, end); runs of <= marge frames are dropped.
    faithful: reproduce the official loop, which removes items from the list while iterating over it, so the
    event right after a removed one is never checked (a short event following a short event survives)."""
    y = np.concatenate([[0], y.astype(np.int8), [0]])
    d = np.diff(y)
    ev = list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))
    if not faithful:
        return [(s, e) for s, e in ev if e - s + 1 > marge]
    i = 0
    while i < len(ev):
        if ev[i][1] - ev[i][0] + 1 <= marge:
            del ev[i]
        i += 1
    return ev


def dice(a, b):
    inter = min(a[1], b[1]) - max(a[0], b[0]) + 1
    if inter <= 0:
        return 0.0
    return 2 * inter / ((a[1] - a[0] + 1) + (b[1] - b[0] + 1))


def ccdb_scores(preds, refs, marge=5, th=0.1, transition=2):
    """preds / refs: lists of per-video binary frame arrays. Returns event P/R/F1 (association) and frame F1."""
    np_ = tp_p = nr = tp_r = 0
    ftp = ffp = ffn = 0
    for p, y in zip(preds, refs):
        p = smooth(np.asarray(p, bool), marge)
        y = np.asarray(y, bool)
        pe, ye = get_events(p, marge), get_events(y, marge)
        np_ += len(pe)
        nr += len(ye)
        # events sorted -> scan only overlapping candidates
        for a in pe:
            tp_p += any(dice(a, b) >= th for b in ye if b[0] <= a[1] and b[1] >= a[0])
        for b in ye:
            tp_r += any(dice(a, b) >= th for a in pe if a[0] <= b[1] and a[1] >= b[0])
        keep = np.ones(len(y), bool)
        if transition:
            for s, e in ye:
                keep[max(s - transition, 0):s + transition] = False
                keep[max(e - transition, 0):e + transition] = False
        pk, yk = p[keep], y[keep]
        ftp += (pk & yk).sum(); ffp += (pk & ~yk).sum(); ffn += (~pk & yk).sum()
    P, R = tp_p / max(np_, 1), tp_r / max(nr, 1)
    return dict(event_p=P, event_r=R, event_f1=2 * P * R / max(P + R, 1e-9),
                frame_f1=2 * ftp / max(2 * ftp + ffp + ffn, 1), n_pred=np_, n_ref=nr)
