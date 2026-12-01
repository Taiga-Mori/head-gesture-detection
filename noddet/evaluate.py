"""Session-level inference (offline / simulated online), event decoding and frame / event metrics."""
import numpy as np
import torch

from .data import HOP

# Online inference is simulated with overlapping windows; frames before WARMUP in a window are discarded
# so every kept frame has its full left context (as with a real streaming cache).
WINDOW, WARMUP = 2000, 1000
OFFLINE_WINDOW, OFFLINE_MARGIN = 1500, 250


@torch.no_grad()
def _run(model, item, s, e, chunk, use_self, use_partner, device, use_head=True):
    h = torch.from_numpy(item["head"][s:e])[None].to(device)
    ms = torch.from_numpy(item["mimi_self"][s // 2:(e + 1) // 2].astype(np.float32))[None].to(device)
    mp = torch.from_numpy(item["mimi_partner"][s // 2:(e + 1) // 2].astype(np.float32))[None].to(device)
    has_head = None if use_head else torch.zeros(1, dtype=torch.bool, device=device)
    face = torch.from_numpy(item["face"][s:e])[None].to(device) if "face" in item else None
    extra = {}
    if "partner_head" in item and use_partner and item["has_partner_head"]:  # "partner" = partner audio + video
        extra = dict(partner_head=torch.from_numpy(item["partner_head"][s:e])[None].to(device),
                     has_partner_head=torch.ones(1, dtype=torch.bool, device=device))
    y = model(h, ms if use_self else None, mp if use_partner else None, chunk=chunk, has_head=has_head, face=face,
              **extra)
    out = torch.sigmoid(y["nod"])[0]
    if "dist" in y:  # columns: nod, start (0 if no start head), log1p dist to start, log1p dist to end
        st = torch.sigmoid(y["start"])[0] if "start" in y else torch.zeros_like(out)
        out = torch.cat([out[:, None], st[:, None], y["dist"][0]], -1)
    elif "start" in y:
        out = torch.stack([out, torch.sigmoid(y["start"])[0]], -1)
    return out.float().cpu().numpy()


def predict_session(model, item, chunk, use_self, use_partner, device, use_head=True):
    """Per-frame outputs for a whole session: (n,) nod probs, or (n, 2) [nod, start] if the model has a start head.

    Online (chunk=int): windows start on a multiple of lcm(2, chunk) so chunk boundaries and the Mimi grid match
    the global stream; the first WARMUP frames of each window only build up left context.
    Offline (chunk=None): overlapping windows with margins on both sides (training crops are short).
    """
    model.eval()
    n = len(item["head"])
    out = None
    if chunk is None:
        step = OFFLINE_WINDOW - 2 * OFFLINE_MARGIN
        for start in range(0, n, step):
            s = max(0, start - OFFLINE_MARGIN)
            s -= s % 2
            e = min(n, start + step + OFFLINE_MARGIN)
            p = _run(model, item, s, e, None, use_self, use_partner, device, use_head)
            if out is None:
                out = np.zeros((n,) + p.shape[1:], np.float32)
            end = min(n, start + step)
            out[start:end] = p[start - s:end - s]
        return out
    align = int(np.lcm(2, chunk))
    start = 0
    while start < n:
        s = max(0, start - WARMUP)
        s -= s % align
        e = min(n, s + WINDOW)
        p = _run(model, item, s, e, chunk, use_self, use_partner, device, use_head)
        if out is None:
            out = np.zeros((n,) + p.shape[1:], np.float32)
        out[start:e] = p[start - s:]
        start = e
    return out


def frames_to_events(y):
    d = np.diff(np.concatenate([[0], y.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def hysteresis_events(p, on, off, min_len=3):
    """Frame probabilities -> [(start_frame, end_frame_exclusive, trigger_frame)].

    An event is a run of p >= off that contains at least one frame >= on; it is detected (triggered)
    at the first frame >= on, and its start is reported back to where the run began.
    """
    runs = frames_to_events(p >= off)
    if not runs:
        return []
    starts, ends = np.array(runs).T
    above = np.flatnonzero(p >= on)
    k = np.searchsorted(above, starts)
    trig = above[np.minimum(k, len(above) - 1)] if len(above) else np.full(len(starts), -1)
    ok = (k < len(above)) & (trig < ends) & (ends - starts >= min_len)
    return list(zip(starts[ok], ends[ok], trig[ok]))


def split_events(events, ps, th, min_len=3):
    """Split events at local maxima of the start probability ps >= th (back-to-back nods)."""
    peak = np.zeros(len(ps), bool)
    peak[1:-1] = (ps[1:-1] >= th) & (ps[1:-1] >= ps[:-2]) & (ps[1:-1] > ps[2:])
    out = []
    for s, e, trig in events:
        cuts = [i for i in np.flatnonzero(peak[s + min_len:e - min_len + 1]) + s + min_len]
        bounds = [s] + cuts + [e]
        for k in range(len(bounds) - 1):
            out.append((bounds[k], bounds[k + 1], trig if k == 0 else bounds[k]))
    return out


def merge_events(events, gap):
    """Join predicted events separated by fewer than `gap` frames (keeps the first trigger)."""
    out = []
    for s, e, trig in events:
        if out and s - out[-1][1] < gap:
            out[-1] = (out[-1][0], e, out[-1][2])
        else:
            out.append((s, e, trig))
    return out


def regression_events(pred, th, nms_iou, min_len=3):
    """Offline decoding from boundary regression: every frame with p >= th proposes the segment
    [t - d_start, t + d_end); proposals are kept greedily by score unless they overlap a kept one by IoU >= nms_iou."""
    p = pred[:, 0]
    cand = np.flatnonzero(p >= th)
    if len(cand) == 0:
        return []
    d = np.expm1(np.clip(pred[cand, 2:4], 0, 6))
    segs = np.stack([np.round(cand - d[:, 0]), np.round(cand + d[:, 1])], 1).astype(int)
    segs[:, 0] = np.clip(segs[:, 0], 0, len(p) - 1)
    segs[:, 1] = np.clip(np.maximum(segs[:, 1], segs[:, 0] + 1), 1, len(p))
    owner = np.full(len(p), -1)
    kept = []
    for k in np.argsort(-p[cand], kind="stable"):
        s, e = segs[k]
        if e - s < min_len:
            continue
        ok = True
        for j in np.unique(owner[s:e]):
            if j < 0:
                continue
            ks, ke = kept[j]
            inter = min(e, ke) - max(s, ks)
            if inter / (max(e, ke) - min(s, ks)) >= nms_iou or inter / (e - s) > 0.8:
                ok = False
                break
        if ok:
            free = owner[s:e] < 0
            owner[s:e][free] = len(kept)
            kept.append((s, e))
    return sorted((s, e, s) for s, e in kept)


def decode(pred, on, off, split=None, min_len=3, merge=0, reg=None):
    """merge: join events closer than this many frames (matches labels built with merge_gap).
    reg: NMS IoU for boundary-regression decoding (offline only; `on` is then the proposal threshold)."""
    if reg is not None and pred.ndim == 2 and pred.shape[1] == 4:
        ev = regression_events(pred, on, reg, min_len)
        return merge_events(ev, merge) if merge else ev
    p = pred if pred.ndim == 1 else pred[:, 0]
    ev = hysteresis_events(p, on, off, min_len)
    if split is not None and pred.ndim == 2:
        ev = split_events(ev, pred[:, 1], split, min_len)
    if merge:
        ev = merge_events(ev, merge)
    return ev


def match_events(pred, ref, iou_th=0.5):
    """Greedy one-to-one matching by IoU. Returns list of (pred_idx, ref_idx)."""
    pairs = []
    j0 = 0
    for i, (ps, pe, *_) in enumerate(pred):
        while j0 < len(ref) and ref[j0][1] <= ps:
            j0 += 1
        j = j0
        while j < len(ref) and ref[j][0] < pe:
            rs, re = ref[j]
            inter = min(pe, re) - max(ps, rs)
            if inter > 0:
                pairs.append(((inter / (max(pe, re) - min(ps, rs))), i, j))
            j += 1
    pairs.sort(reverse=True)
    used_p, used_r, out = set(), set(), []
    for iou, i, j in pairs:
        if iou >= iou_th and i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            out.append((i, j))
    return out


def evaluate(preds, items, on, off, split=None, chunk=None, min_len=3, iou_th=0.5, merge=0, reg=None):
    """preds: per-session outputs of predict_session; items: dataset items (nod frames + annotated nod_events)."""
    tp = fp = fn = 0
    e_tp = e_np = e_nr = 0
    delays = []
    for pred, it in zip(preds, items):
        p = pred if pred.ndim == 1 else pred[:, 0]
        yb, pb = it["nod"] > 0.5, p >= 0.5
        tp += (pb & yb).sum(); fp += (pb & ~yb).sum(); fn += (~pb & yb).sum()
        ev, ref = decode(pred, on, off, split, min_len, merge, reg), it["nod_events"]
        m = match_events(ev, ref, iou_th)
        e_tp += len(m); e_np += len(ev); e_nr += len(ref)
        for i, j in m:
            trig = ev[i][2]
            # an online output for frame t is available at the end of its chunk
            avail = trig + 1 if chunk is None else (trig // chunk + 1) * chunk
            delays.append((avail - ref[j][0]) * HOP)
    f1 = lambda a, b, c: 2 * a / max(1, 2 * a + b + c)
    ep, er = e_tp / max(1, e_np), e_tp / max(1, e_nr)
    return dict(frame_f1=f1(tp, fp, fn), event_p=ep, event_r=er, event_f1=2 * ep * er / max(1e-9, ep + er),
                delay_median=float(np.median(delays)) if delays else float("nan"))


def tune_thresholds(preds, items, chunk=None, merge=0):
    """Grid search of (on, off), then of the split threshold around the best (on, off), on event F1.
    Returns (params dict, metrics)."""
    best = None

    def consider(on, off, sp, reg=None):
        nonlocal best
        r = evaluate(preds, items, on, off, sp, chunk, merge=merge, reg=reg)
        if best is None or r["event_f1"] > best[1]["event_f1"]:
            best = (dict(on=round(float(on), 2), off=round(float(off), 2), split=sp, merge=merge, reg=reg), r)

    if chunk is None and preds[0].ndim == 2 and preds[0].shape[1] == 4:
        for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
            for nms in [0.2, 0.3, 0.5]:
                consider(th, th, None, nms)

    for on in np.arange(0.3, 0.85, 0.05):
        for off in np.arange(0.15, on + 1e-6, 0.05):
            consider(on, off, None)
    if preds[0].ndim == 2 and preds[0][:, 1].any():
        on0, off0 = best[0]["on"], best[0]["off"]
        for sp in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
            for on in [on0 - 0.05, on0, on0 + 0.05]:
                for off in [off0 - 0.05, off0, off0 + 0.05, off0 + 0.1]:
                    if 0.1 <= off <= on:
                        consider(on, off, sp)
    return best
