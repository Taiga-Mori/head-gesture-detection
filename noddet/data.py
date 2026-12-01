"""Data loading: labels, head features and Mimi features aligned on a 25 Hz grid."""
import glob
import json
import os
import re

import numpy as np
import torch
from scipy.signal import lfilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = "/n/work6/inoue/maai-data/maai-f2f-jp-2025"
NOD_DIR = f"{CORPUS}/annotation/nod/txt"
TRANS_DIR = f"{CORPUS}/annotation/trans/txt"
HEAD_DIR = os.environ.get("NODDET_HEAD_DIR", f"{ROOT}/work/features/head")
FLOW_DIR = f"{ROOT}/work/features/flow"
OPENFACE_DIR = f"{ROOT}/work/features/openface"
FLOWHR_DIR = f"{ROOT}/work/features/flowhr"
HEAD_ALL_DIR = f"{ROOT}/work/features/head_all"
FACE_DIR = f"{ROOT}/work/features/facecrop"
MIMI_DIR = os.environ.get("NODDET_MIMI_DIR", f"{ROOT}/work/features/mimi")  # audio variant (bleed study)
SPLIT_FILE = os.environ.get("NODDET_SPLITS", f"{ROOT}/splits.json")  # Chiba group CV: splits_cv/fold*.json
# Chiba3Party (3-party; ELAN annotations, per-person frontal videos); features from scripts/run_chiba_visual.sh
# and scripts/extract_mimi_chiba.py (partner audio = sum of the two other speakers)
CHIBA = "/n/work6/mori/Data/Chiba3Party"
CHIBA_FEAT = f"{ROOT}/work/features_chiba"
CHIBA_MIMI_DIR = os.environ.get("NODDET_CHIBA_MIMI_DIR", f"{CHIBA_FEAT}/mimi")

FPS = 25.0  # model frame rate; one Mimi frame (12.5 Hz) = 2 model frames
HOP = 1.0 / FPS
EMA_TAU = 10.0  # seconds, causal running mean for per-person normalization

# MediaPipe blendshapes: blink L/R, look down L/R, look up L/R, jawOpen, mouthClose, smile L/R
BLENDSHAPE_IDS = [9, 10, 11, 12, 17, 18, 25, 27, 44, 45]
NOSE, EYE_R_OUT, EYE_L_OUT = 0, 5, 8  # indices into the saved landmark subset (ids 1, 33, 263)

# Utterances made only of backchannel tokens (うん, はい, へー, ...)
BACKCHANNEL = re.compile(
    r"^((うん|うーん|ううん|ん|んー|はい|はーい|ええ|えー|へー|へえ|ふーん|ふん|ほう|ほー|ほお|なるほど|"
    r"そう|そうそう|そうですね|そうなんだ|そうなんですね|そうなんですか|ああ|あー|あ|おー|まあ|ね|ねー|確かに|たしかに)[。、!?！？ー〜\s]*)+$"
)
SELF_SILENT, SELF_BACKCHANNEL, SELF_OTHER = 0, 1, 2
START_WIDTH = 2  # frames marked as "nod starts here"


def load_splits():
    with open(SPLIT_FILE) as f:
        return json.load(f)


def targets():
    """All (session, speaker) pairs that have nod annotations."""
    out = []
    for p in sorted(glob.glob(f"{NOD_DIR}/*_video_s[12].txt")):
        sess, spk = re.match(r"(.*)_video_(s\d)\.txt", os.path.basename(p)).groups()
        out.append((sess, spk))
    return out


def read_nods(sess, spk):
    with open(f"{NOD_DIR}/{sess}_video_{spk}.txt") as f:
        return [(float(p[2]), float(p[3])) for p in (line.rstrip("\n").split("\t") for line in f) if len(p) >= 4]


def read_utterances(sess):
    """[(start_s, end_s, speaker, text)] from the transcript."""
    utts = []
    with open(f"{TRANS_DIR}/{sess}_audio_stereo.txt") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4:
                utts.append((int(p[0]) / 1000, int(p[1]) / 1000, p[2][:2], p[3]))
    return utts


def intervals_to_frames(intervals, n):
    y = np.zeros(n, np.float32)
    centers = (np.arange(n) + 0.5) * HOP
    for s, e in intervals:
        y[(centers >= s) & (centers < e)] = 1
    return y


def merge_intervals(intervals, gap):
    """Join intervals separated by less than `gap` seconds (back-to-back nods counted as one event)."""
    out = []
    for s, e in sorted(intervals):
        if out and s - out[-1][1] < gap:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def nod_events(intervals, n):
    """Annotated nods as frame intervals [(start, end_exclusive)], kept separate even when back-to-back."""
    ev = []
    for s, e in sorted(intervals):
        fs = int(round(s / HOP))
        fe = max(fs + 1, int(round(e / HOP)))
        if fs < n:
            ev.append((fs, min(fe, n)))
    return ev


def make_labels(sess, spk, n, merge_gap=0.0):
    """nod (n,), nod start (n,), annotated nod events, self speech class (n,) in {silent, backchannel, other},
    partner VAD (n,)."""
    nods = read_nods(sess, spk)
    if merge_gap > 0:
        nods = merge_intervals(nods, merge_gap)
    nod = intervals_to_frames(nods, n)
    events = nod_events(nods, n)
    start = np.zeros(n, np.float32)
    for fs, _ in events:
        start[fs:fs + START_WIDTH] = 1
    utts = read_utterances(sess)
    own = [u for u in utts if u[2] == spk]
    self_cls = np.full(n, SELF_SILENT, np.int64)
    self_cls[intervals_to_frames([(s, e) for s, e, _, t in own if not BACKCHANNEL.match(t)], n) > 0] = SELF_OTHER
    self_cls[intervals_to_frames([(s, e) for s, e, _, t in own if BACKCHANNEL.match(t)], n) > 0] = SELF_BACKCHANNEL
    partner = intervals_to_frames([(s, e) for s, e, sp, _ in utts if sp != spk], n)
    return nod, start, events, self_cls, partner


def boundary_targets(events, n):
    """(n, 2) frames from each frame back to its event start and forward to its event end (exclusive);
    -1 outside events."""
    d = np.full((n, 2), -1.0, np.float32)
    for fs, fe in events:
        t = np.arange(fs, fe)
        d[fs:fe, 0] = t - fs
        d[fs:fe, 1] = fe - t
    return d


def euler_deg(R):
    pitch = np.arctan2(-R[:, 1, 2], R[:, 2, 2])
    yaw = np.arcsin(np.clip(R[:, 0, 2], -1, 1))
    roll = np.arctan2(-R[:, 0, 1], R[:, 0, 0])
    return np.degrees(np.stack([pitch, yaw, roll], 1))


def causal_ema(x, tau=EMA_TAU):
    a = HOP / tau
    zi = (1 - a) * x[:1]
    return lfilter([a], [1, a - 1], x, axis=0, zi=zi)[0]


VEL_COLS = [3, 4, 5, 9, 10, 11]  # pose and translation velocities in the head_features layout
HEAD_DIM = 61
MOTION_DIM = 50  # pose_rel, vel, tr_rel, tvel, lmk_rel come first in head_features


def _dt_diff(x, ts):
    """Per-second finite difference with the real time between the video frames sampled for consecutive bins
    (30 fps video on the 25 Hz grid: 33 or 67 ms, not a constant 40 ms); 0 where no new frame arrived."""
    dx = np.diff(np.concatenate([x[:1], x]), axis=0)
    dt = np.diff(np.concatenate([ts[:1], ts]))
    return np.where(dt[:, None] > 0, dx / np.maximum(dt, 1e-6)[:, None], 0.0)


def head_features(npz, n=None, dt=False):
    """Raw MediaPipe output (video fps) -> (n, D) features on the 25 Hz grid.

    Every step is causal: frame k uses the latest video frame before the end of its bin,
    missing detections hold the last value, and normalization uses a causal running mean.
    """
    d = np.load(npz)
    t, det = d["t"], d["detected"]
    R, trans = d["matrix"][:, :3, :3], d["matrix"][:, :3, 3]
    lm = d["landmarks"][:, :, :2]
    iod = np.linalg.norm(lm[:, EYE_R_OUT] - lm[:, EYE_L_OUT], axis=1, keepdims=True)
    lm = ((lm - lm[:, NOSE:NOSE + 1]) / iod[:, :, None]).reshape(len(t), -1)
    raw = np.concatenate([euler_deg(R), trans, lm, d["blendshapes"][:, BLENDSHAPE_IDS]], 1)

    # hold last valid value over missed detections
    idx = np.where(det, np.arange(len(t)), 0)
    np.maximum.accumulate(idx, out=idx)
    raw = raw[idx]
    raw[~det[idx]] = 0  # before the first detection

    if n is None:
        n = int(t[-1] * FPS)
    src = np.searchsorted(t, (np.arange(n) + 1) * HOP, side="left") - 1  # last frame before bin end
    src = np.clip(src, 0, len(t) - 1)
    x, valid = raw[src], det[src].astype(np.float32)[:, None]

    pose, tr, lmk, bs = x[:, :3], x[:, 3:6], x[:, 6:6 + lm.shape[1]], x[:, 6 + lm.shape[1]:]
    pose_rel, tr_rel, lmk_rel = pose - causal_ema(pose), tr - causal_ema(tr), lmk - causal_ema(lmk)
    if dt:  # real frame spacing (held frames over missed detections give 0 velocity)
        ts = t[idx][src]
        vel, tvel = _dt_diff(pose, ts), _dt_diff(tr, ts)
    else:
        vel = np.diff(np.concatenate([pose[:1], pose]), axis=0) * FPS
        tvel = np.diff(np.concatenate([tr[:1], tr]), axis=0) * FPS
    return np.concatenate([pose_rel, vel, tr_rel, tvel, lmk_rel, bs, valid], 1).astype(np.float32)


HEAD_ABLATE = {"notr": list(range(6, 12)), "nolmk": list(range(12, 50)), "nobs": list(range(50, 60))}


def ablate_head(x, features):
    """Zero blocks of the 61-dim head_features layout for the cue ablation ("notr", "nolmk", "nobs")."""
    for k, cols in HEAD_ABLATE.items():
        if k in features:
            x[:, cols] = 0
    return x


def bin_index(t, n):
    """For each 25 Hz bin, the index of the last video frame before the bin end."""
    return np.clip(np.searchsorted(t, (np.arange(n) + 1) * HOP, side="left") - 1, 0, len(t) - 1)


def flow_features(npz, n, dt=False):
    """Optical flow summed over the video frames inside each bin (causal), scaled to per-second units.
    dt: divide by the real duration of the summed frames (1 or 2 frames of a 30 fps video per 40 ms bin)
    instead of a constant 40 ms."""
    d = np.load(npz)
    cum = np.concatenate([np.zeros((1, d["flow"].shape[1])), np.cumsum(d["flow"], 0)])
    last = bin_index(d["t"], n) + 1
    first = np.concatenate([[0], last[:-1]])
    if dt:
        vfps = 1.0 / np.median(np.diff(d["t"]))
        k = (last - first)[:, None]
        return np.where(k > 0, (cum[last] - cum[first]) * vfps / np.maximum(k, 1), 0.0).astype(np.float32)
    return ((cum[last] - cum[first]) * FPS).astype(np.float32)


LMK_STEP = 7  # every 7th of the 478 MediaPipe landmarks (69 points)


def landmark_features(npz, n):
    """Dense landmark subset relative to the nose, scaled by inter-ocular distance, minus a causal running mean."""
    d = np.load(npz)
    lm = d["landmarks"][:, :, :2].astype(np.float32)
    det = d["detected"]
    iod = np.linalg.norm(lm[:, 33] - lm[:, 263], axis=1)[:, None, None]
    rel = ((lm[:, ::LMK_STEP] - lm[:, 1:2]) / np.maximum(iod, 1e-6)).reshape(len(lm), -1)
    idx = np.where(det, np.arange(len(det)), 0)
    np.maximum.accumulate(idx, out=idx)
    rel = np.nan_to_num(rel[idx])
    x = rel[bin_index(d["t"], n)]
    return (x - causal_ema(x)).astype(np.float32)


def face_crops(npz, n):
    """Grayscale face crops (n, S, S) uint8 on the 25 Hz grid (last video frame before each bin end)."""
    d = np.load(npz)
    return d["crops"][bin_index(d["t"], n)]


def load_mimi(sess, spk, n):
    """Mimi latents (ceil(n/2), 512), zero-padded / cropped to cover n model frames."""
    m = np.load(f"{MIMI_DIR}/{sess}_{spk}.npy")
    n_m = (n + 1) // 2
    if len(m) < n_m:
        m = np.concatenate([m, np.zeros((n_m - len(m), m.shape[1]), m.dtype)])
    return m[:n_m]


VAP_BINS = [(0, 5), (5, 15), (15, 30), (30, 50)]  # future windows in frames: 0-0.2, 0.2-0.6, 0.6-1.2, 1.2-2.0 s


BP_SHIFT = int(round(0.5 * FPS))  # Kato et al.: backchannel prediction labels shifted 500 ms earlier


def kato_targets(self_cls, partner_vad):
    """Kato et al. (ICMI'26) auxiliary targets for the target person ("self") and the partner:
    vap_idx (n,) in [0, 256): joint future voice activity, 2 speakers x 4 bins (bit k = self bin k, 4 + k = partner);
    bp (n,): own verbal backchannel shifted 500 ms earlier. VAD / BD come from self_cls and partner_vad directly."""
    vs = (self_cls > 0).astype(np.float32)
    bits = np.concatenate([vap_targets(vs), vap_targets(partner_vad)], 1)
    vap_idx = (bits * (2 ** np.arange(8))).sum(1).astype(np.int64)
    bd = (self_cls == SELF_BACKCHANNEL).astype(np.float32)
    bp = np.concatenate([bd[BP_SHIFT:], np.zeros(min(BP_SHIFT, len(bd)), np.float32)])
    return vap_idx, bp


def vap_targets(vad):
    """(n,) voice activity -> (n, len(VAP_BINS)) 1 if the speaker is active for most of each future window."""
    n = len(vad)
    cum = np.concatenate([[0.0], np.cumsum(vad)])
    out = np.zeros((n, len(VAP_BINS)), np.float32)
    t = np.arange(n)
    for k, (a, b) in enumerate(VAP_BINS):
        lo, hi = np.minimum(t + 1 + a, n), np.minimum(t + 1 + b, n)
        out[:, k] = (cum[hi] - cum[lo]) / np.maximum(hi - lo, 1) > 0.5
    return out


# OpenFace 68-point landmarks standing in for the MediaPipe subset (same order as LANDMARK_IDS):
# nose tip, nose bridge x2, upper nose (no forehead point), chin, eye corners, brows, mouth corners, lips,
# jaw sides, nose bottom, inner upper lip (no iris points)
OF_LANDMARKS = [30, 27, 28, 29, 8, 36, 39, 42, 45, 19, 24, 48, 54, 51, 57, 1, 15, 33, 62]
# 10 AUs standing in for the 10 blendshapes: brow raise / lower, lid raise / tighten, cheek, smile, lips part,
# jaw drop, blink
OF_AUS = [0, 1, 2, 3, 4, 5, 8, 14, 15, 16]  # indices into AU_NAMES of scripts/extract_openface.py


def openface_features(npz, n=None):
    """OpenFace output -> the same 61-dim layout as head_features (pose, translation, landmarks, AUs, valid)."""
    d = np.load(npz)
    t, det = d["t"], d["detected"]
    lm = d["landmarks"][:, OF_LANDMARKS]
    iod = np.linalg.norm(lm[:, EYE_R_OUT] - lm[:, EYE_L_OUT], axis=1, keepdims=True)
    lm = ((lm - lm[:, NOSE:NOSE + 1]) / np.maximum(iod, 1e-6)[:, :, None]).reshape(len(t), -1)
    raw = np.concatenate([np.degrees(d["pose_R"]), d["pose_T"] / 100.0, lm, d["aus"][:, OF_AUS] / 5.0], 1)
    idx = np.where(det, np.arange(len(t)), 0)
    np.maximum.accumulate(idx, out=idx)
    raw = raw[idx]
    raw[~det[idx]] = 0
    if n is None:
        n = int(t[-1] * FPS)
    src = np.clip(np.searchsorted(t, (np.arange(n) + 1) * HOP, side="left") - 1, 0, len(t) - 1)
    x, valid = raw[src], det[src].astype(np.float32)[:, None]
    pose, tr, lmk, au = x[:, :3], x[:, 3:6], x[:, 6:6 + lm.shape[1]], x[:, 6 + lm.shape[1]:]
    vel = np.diff(np.concatenate([pose[:1], pose]), axis=0) * FPS
    tvel = np.diff(np.concatenate([tr[:1], tr]), axis=0) * FPS
    return np.concatenate([pose - causal_ema(pose), vel, tr - causal_ema(tr), tvel, lmk - causal_ema(lmk), au, valid],
                          1).astype(np.float32)


# CCDb-HG-compatible head block ("head5"): pose (MediaPipe matrix, deg) + 5 region-averaged 3D landmarks
# (scripts/build_head5.py). Layout: pose_rel 3, vel 3, tr_rel 3, tvel 3, lmk_rel 15,
# [acc 3, tacc 3 if "acc"], [jerk 3 if "jerk"], valid 1
HEAD5_DIR = f"{ROOT}/work/features/head5"


def head5_layout(features):
    """Column groups of the head5 block for the given feature flags."""
    cols = dict(vel=[3, 4, 5, 9, 10, 11], acc=[], jerk=[])
    k = 27
    if "acc" in features:
        cols["acc"], k = list(range(k, k + 6)), k + 6
    if "jerk" in features:
        cols["jerk"], k = list(range(k, k + 3)), k + 3
    if "depth" in features:  # log face scale (distance proxy): deviation, velocity
        cols["vel"], k = cols["vel"] + [k + 1], k + 2
    if "tr3dz" in features:  # depth only of the MediaPipe matrix translation (diagnostic)
        cols["vel"], k = cols["vel"] + [k + 1], k + 2
    if "tr3dxy" in features:  # x, y only of the MediaPipe matrix translation (diagnostic)
        cols["vel"], k = cols["vel"] + [k + 2, k + 3], k + 4
    if "trfit" in features:  # head centre from the canonical-model fit (head_centre_fit)
        cols["vel"], k = cols["vel"] + [k + 3, k + 4, k + 5], k + 6
    if "tr3d" in features:  # MediaPipe matrix translation (not in the CCDb-HG release; diagnostic)
        cols["vel"], k = cols["vel"] + [k + 3, k + 4, k + 5], k + 6
    cols["dim"], cols["motion"] = k + 1, list(range(k))
    if "tr3aux" in features:  # MediaPipe translation (rel 3, vel 3) appended after "valid": training target only
        cols["aux"] = list(range(k + 1, k + 7))
        cols["vel"] = cols["vel"] + [k + 4, k + 5, k + 6]
    return cols


def _causal_mean3(x):
    return (x + np.concatenate([x[:1], x[:-1]]) + np.concatenate([x[:1], x[:1], x[:-2]])[:len(x)]) / 3


# 5 region-averaged landmarks of the CCDb-HG release (left eye, right eye, nose, left ear, right ear)
HEAD5_REGIONS = [
    [130, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25],
    [463, 414, 286, 258, 257, 259, 260, 467, 359, 255, 339, 254, 253, 252, 256, 341],
    [51, 5, 281, 45, 4, 275, 220, 134, 236, 3, 195, 248, 456, 363, 440],
    [234, 93, 227, 137],
    [454, 323, 447, 366],
]
_CANON5 = None


def canonical5():
    """The 5 regions on MediaPipe's canonical face mesh (cm, origin at the head centre, y up, z towards the camera);
    vertices extracted from geometry_pipeline_metadata_landmarks.binarypb in models/face_landmarker.task."""
    global _CANON5
    if _CANON5 is None:
        v = np.load(f"{ROOT}/work/canonical_face_vertices.npy").astype(np.float64)
        _CANON5 = np.stack([v[r].mean(0) for r in HEAD5_REGIONS])
    return _CANON5


def rot_from_euler(pose):
    """Inverse of euler_deg: R = Rx(pitch) Ry(yaw) Rz(roll), (n,3) degrees -> (n,3,3)."""
    p, y, r = np.radians(pose).T
    cp, sp, cy, sy, cr, sr = np.cos(p), np.sin(p), np.cos(y), np.sin(y), np.cos(r), np.sin(r)
    one, zero = np.ones_like(p), np.zeros_like(p)
    Rx = np.stack([one, zero, zero, zero, cp, -sp, zero, sp, cp], 1).reshape(-1, 3, 3)
    Ry = np.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], 1).reshape(-1, 3, 3)
    Rz = np.stack([cr, -sr, zero, sr, cr, zero, zero, zero, one], 1).reshape(-1, 3, 3)
    return Rx @ Ry @ Rz


def head_centre_fit(pose, pts, w=(1, 1, 1, 1, 1)):
    """Weak-perspective fit of the canonical 5 points, rotated by the head pose, to the observed image points:
    pts_xy = s * [Rq_x, -Rq_y] + t. Returns the head-centre position (t_x / s, t_y / s, -log s): the 3D head
    translation up to the camera focal length, computable from the CCDb-HG release (pose + 5 landmarks)."""
    rq = np.einsum("nij,kj->nki", rot_from_euler(pose), canonical5())
    a = np.stack([rq[..., 0], -rq[..., 1]], -1)
    pxy = pts[..., :2]
    w = np.asarray(w, np.float64)[None, :, None] / np.sum(w)  # per-point weights (ears are the least reliable)
    am, pm = (a * w).sum(1, keepdims=True), (pxy * w).sum(1, keepdims=True)
    ac, pc = a - am, pxy - pm
    s = np.clip((w * ac * pc).sum((1, 2)) / ((w * ac ** 2).sum((1, 2)) + 1e-9), 1e-6, None)[:, None]
    t = pm[:, 0] - s * am[:, 0]
    return np.concatenate([t / causal_ema(s), -np.log(s)], 1)


def head5_from_raw(pose, pts, valid, features=("head5",), fps=FPS, tr3=None, ts=None):
    """pose (n,3) deg [pitch, yaw, roll], pts (n,5,3), valid (n,) on the model grid -> (n, D) causal features."""
    c = pts.mean(1)
    scale = np.linalg.norm(pts[:, :, :2] - c[:, None, :2], axis=2).mean(1, keepdims=True) + 1e-6
    lmk = ((pts - c[:, None]) / scale[:, :, None]).reshape(len(pts), -1)
    tr = c / causal_ema(scale)
    if ts is not None:  # real time stamps of the sampled frames ("dt")
        d = lambda x: _dt_diff(x, ts)
    else:
        d = lambda x: np.diff(np.concatenate([x[:1], x]), axis=0) * fps
    vel, tvel = d(pose), d(tr)
    blocks = [pose - causal_ema(pose), vel, tr - causal_ema(tr), tvel, lmk - causal_ema(lmk)]
    acc = d(_causal_mean3(vel))
    if "acc" in features:
        blocks += [acc, d(_causal_mean3(tvel))]
    if "jerk" in features:
        blocks.append(d(_causal_mean3(acc)))
    if "depth" in features:
        ls = np.log(scale)
        blocks += [ls - causal_ema(ls), d(ls)]
    if "tr3dz" in features:
        blocks += [tr3[:, 2:] - causal_ema(tr3[:, 2:]), d(tr3[:, 2:])]
    if "tr3dxy" in features:
        blocks += [tr3[:, :2] - causal_ema(tr3[:, :2]), d(tr3[:, :2])]
    if "trfit" in features:
        tf = head_centre_fit(pose, pts, (1, 1, 1, .3, .3) if "earw" in features else (1, 1, 1, 1, 1))
        blocks += [tf - causal_ema(tf), d(tf)]
    if "tr3d" in features:
        blocks += [tr3 - causal_ema(tr3), d(tr3)]
    blocks.append(valid.astype(np.float32)[:, None])
    if "tr3aux" in features:  # target for the auxiliary translation regression (zeros where unavailable, e.g. CCDb)
        blocks += [tr3 - causal_ema(tr3), d(tr3)] if tr3 is not None else [np.zeros((len(pose), 6))]
    return np.nan_to_num(np.concatenate(blocks, 1)).astype(np.float32)


# frame height / width of the source videos (all Kyoto videos are 1920x1080, all Chiba videos 720x480).
# MediaPipe's normalised y is divided by the height and x by the width; "px" rescales y so that both axes are
# in the same (pixel) unit, as in the CCDb-HG release (pixels).
ASPECT_HW = {"kyoto": 1080 / 1920, "chiba": 480 / 720}


def head5_features(npz, n=None, features=("head5",)):
    """scripts/build_head5.py output (video fps) -> head5 block on the 25 Hz grid (last frame before each bin end)."""
    d = np.load(npz)
    t, det = d["t"], d["detected"].astype(bool)
    idx = np.where(det, np.arange(len(t)), 0)
    np.maximum.accumulate(idx, out=idx)
    if n is None:
        n = int(t[-1] * FPS)
    raw = bin_index(t, n)
    src = idx[raw]  # hold the last detected frame
    tr3 = None
    if any(f in features for f in ("tr3d", "tr3dz", "tr3dxy", "tr3aux")):  # matrix translation from the 19-landmark MediaPipe run (own time stamps)
        h = np.load(npz.replace("/head5/", "/head/"))
        hi = np.where(h["detected"], np.arange(len(h["t"])), 0)
        np.maximum.accumulate(hi, out=hi)
        tr3 = h["matrix"][:, :3, 3][hi[bin_index(h["t"], n)]].astype(np.float64)
    pts = d["pts5"][src].astype(np.float64)
    if "px" in features:
        pts[..., 1] *= ASPECT_HW["chiba" if "features_chiba" in npz else "kyoto"]
    return head5_from_raw(d["pose"][src], pts, det[raw], features, tr3=tr3,
                          ts=t[src] if "dt" in features else None)


def visual_features(sess, spk, features, n=None):
    """Visual input blocks concatenated, "head" first (VEL_COLS refer to it); None if the video is missing.
    "ofhead" in features: the head block comes from OpenFace instead of MediaPipe (same layout)."""
    if not os.path.exists(f"{HEAD_DIR}/{sess}_{spk}.npz"):
        return None
    if "ofhead" in features:
        x = openface_features(f"{OPENFACE_DIR}/{sess}_{spk}.npz", n)
    elif "head5" in features:
        x = head5_features(f"{HEAD5_DIR}/{sess}_{spk}.npz", n, features)
    else:
        x = ablate_head(head_features(f"{HEAD_DIR}/{sess}_{spk}.npz", n, dt="dt" in features), features)
    n = len(x)
    blocks = [x]
    if "flow" in features:
        blocks.append(flow_features(f"{FLOW_DIR}/{sess}_{spk}.npz", n, dt="dt" in features))
    if "flowhr" in features:
        blocks.append(flow_features(f"{FLOWHR_DIR}/{sess}_{spk}.npz", n, dt="dt" in features))
    if "lmk" in features:
        blocks.append(landmark_features(f"{HEAD_ALL_DIR}/{sess}_{spk}.npz", n))
    return np.concatenate(blocks, 1)


def read_eaf(sess):
    """{tier_id: [(start_s, end_s, value)]} of a Chiba3Party session."""
    import xml.etree.ElementTree as ET
    path = (glob.glob(f"{CHIBA}/elan/chiba{sess}.eaf") + glob.glob(f"{CHIBA}/elan#1#3/chiba{sess}.eaf"))[0]
    r = ET.parse(path).getroot()
    ts = {t.get("TIME_SLOT_ID"): int(t.get("TIME_VALUE")) for t in r.iter("TIME_SLOT") if t.get("TIME_VALUE")}
    return {t.get("TIER_ID"): [(ts[a.get("TIME_SLOT_REF1")] / 1e3, ts[a.get("TIME_SLOT_REF2")] / 1e3,
                                (a.findtext("ANNOTATION_VALUE") or "").strip())
                               for a in t.iter("ALIGNABLE_ANNOTATION")
                               if a.get("TIME_SLOT_REF1") in ts and a.get("TIME_SLOT_REF2") in ts]
            for t in r.iter("TIER")}


def clean_chiba_text(t):
    """CSJ-style transcript -> plain text: (I_うん) -> うん, (W_ウーン|うん) -> うん, drop <笑> and (0.34) pauses."""
    t = re.sub(r"<[^>]*>", "", t)
    t = re.sub(r"\(\d*\.?\d+\)", "", t)
    t = re.sub(r"\([A-Z]_(?:[^|()]*\|)?([^()]*)\)", r"\1", t)
    return t.replace(":", "ー").strip()


CHIBA_I_TAG = re.compile(r"\(I_[^()]*\)")


def chiba_is_backchannel(raw):
    """Chiba backchannel = a unit made only of (I_...) tags, apart from (D_...) fillers, pauses and <...> tags
    (user definition, 2026-11-16). (I_...) inside a longer utterance cannot be localised -> not a backchannel unit."""
    if not CHIBA_I_TAG.search(raw):
        return False
    rest = CHIBA_I_TAG.sub("", raw)
    rest = re.sub(r"\([A-Z]_[^()]*\)|<[^>]*>|\(\d*\.?\d+\)|\(\.\)|[\s、。:]", "", rest)
    return rest == ""


def chiba_targets(sessions):
    """(session, person) pairs of Chiba3Party sessions that have extracted head features."""
    return [(s, p) for s in sessions for p in "ABC" if os.path.exists(f"{CHIBA_FEAT}/head/{s}{p}.npz")]


def body_features(npz, n, dt=False):
    """MediaPipe Pose (scripts/extract_body.py) -> (n, 13) causal upper-body features on the 25 Hz grid:
    shoulder-mid position / ema(shoulder width) (rel 2 + vel 2), log shoulder width (rel 1 + vel 1, leaning),
    shoulder-line angle (rel 1 + vel 1), nose relative to the shoulder mid / ema(width) (rel 2 + vel 2: head
    motion with respect to the torso), mean shoulder visibility (1). Missing frames hold the last detection."""
    d = np.load(npz)
    t, det = d["t"], d["detected"].astype(bool)
    idx = np.where(det, np.arange(len(t)), 0)
    np.maximum.accumulate(idx, out=idx)
    src = idx[bin_index(t, n)]
    L = np.nan_to_num(d["lmk"][src].astype(np.float64))
    ls, rs, nose = L[:, 11, :2], L[:, 12, :2], L[:, 0, :2]
    mid = (ls + rs) / 2
    w = np.linalg.norm(ls - rs, axis=1, keepdims=True) + 1e-6
    ew = causal_ema(w)
    pos, rel = mid / ew, (nose - mid) / ew
    logw = np.log(w)
    ang = np.degrees(np.arctan2(ls[:, 1] - rs[:, 1], ls[:, 0] - rs[:, 0]))[:, None]
    if dt:
        ts = t[src]
        dd = lambda x: _dt_diff(x, ts)
    else:
        dd = lambda x: np.diff(np.concatenate([x[:1], x]), axis=0) * FPS
    vis = L[:, [11, 12], 3].mean(1, keepdims=True)
    out = [pos - causal_ema(pos), dd(pos), logw - causal_ema(logw), dd(logw), ang - causal_ema(ang), dd(ang),
           rel - causal_ema(rel), dd(rel), vis]
    return np.nan_to_num(np.concatenate(out, 1)).astype(np.float32)


GESTURES = ("shake", "tilt", "other")  # Chiba head-gesture classes besides nod (ELAN `<p>.head` values)


def load_chiba_item(sess, p, features=("head",), merge_gap=0.0):
    """Same fields as load_item. Nods: ELAN `<p>.head` values starting with "nod"; partner = both others."""
    name = f"{sess}{p}"
    x = (openface_features(f"{CHIBA_FEAT}/openface/{name}.npz") if "ofhead" in features
         else head5_features(f"{CHIBA_FEAT}/head5/{name}.npz", None, features) if "head5" in features
         else ablate_head(head_features(f"{CHIBA_FEAT}/head/{name}.npz", dt="dt" in features), features))
    n = len(x)
    blocks = [x] + [flow_features(f"{CHIBA_FEAT}/{f}/{name}.npz", n, dt="dt" in features)
                    for f in ("flow", "flowhr") if f in features]
    if "body" in features:
        blocks.append(body_features(f"{CHIBA_FEAT}/body/{name}.npz", n, dt="dt" in features))
    tiers = read_eaf(sess)
    dur = n * HOP  # the frontal videos end ~3.5 s before the annotations
    nods = sorted((s, min(e, dur)) for s, e, v in tiers.get(f"{p}.head", []) if v.startswith("nod") and s < dur)
    if merge_gap > 0:
        nods = merge_intervals(nods, merge_gap)
    if "anyg" in features:  # target = any head gesture (検出用モデル): each class merged on its own, then overlaps joined
        allg = list(nods)
        for g in GESTURES:
            iv = sorted((s, min(e, dur)) for s, e, v in tiers.get(f"{p}.head", []) if v.startswith(g) and s < dur)
            allg += merge_intervals(iv, merge_gap) if merge_gap > 0 else iv
        nods = merge_intervals(sorted(allg), 1e-9)
    events = nod_events(nods, n)
    start = np.zeros(n, np.float32)
    for fs, _ in events:
        start[fs:fs + START_WIDTH] = 1
    own = [(s, e, chiba_is_backchannel(v)) for s, e, v in tiers.get(f"{p}.luu", [])]
    self_cls = np.full(n, SELF_SILENT, np.int64)
    self_cls[intervals_to_frames([(s, e) for s, e, bc in own if not bc], n) > 0] = SELF_OTHER
    self_cls[intervals_to_frames([(s, e) for s, e, bc in own if bc], n) > 0] = SELF_BACKCHANNEL
    partner = intervals_to_frames([(s, e) for q in "ABC" if q != p for s, e, _ in tiers.get(f"{q}.luu", [])], n)

    def mimi(kind):
        m = np.load(f"{CHIBA_MIMI_DIR}/{name}_{kind}.npy")
        n_m = (n + 1) // 2
        return np.concatenate([m, np.zeros((max(0, n_m - len(m)), m.shape[1]), m.dtype)])[:n_m]

    vap_idx, bp = kato_targets(self_cls, partner)
    gest, gest_events = np.zeros((n, len(GESTURES)), np.float32), {}
    for c, g in enumerate(GESTURES):
        iv = sorted((s, min(e, dur)) for s, e, v in tiers.get(f"{p}.head", []) if v.startswith(g) and s < dur)
        if merge_gap > 0:
            iv = merge_intervals(iv, merge_gap)
        gest[:, c] = intervals_to_frames(iv, n)
        gest_events[g] = nod_events(iv, n)
    return dict(name=name, corpus="chiba", gest=gest, gest_events=gest_events, gest_mask=True, head=np.concatenate(blocks, 1), mimi_self=mimi("self"), mimi_partner=mimi("partner"),
                nod=intervals_to_frames(nods, n), start=start, nod_events=events, self_cls=self_cls,
                partner_vad=partner, dist=boundary_targets(events, n), vap_idx=vap_idx, bp=bp)


def load_item(sess, spk, features=("head",), merge_gap=0.0, dual=False):
    """dual: also load the partner's visual features, nods and VAP targets for both speakers."""
    x = visual_features(sess, spk, features)
    n = len(x)
    other = "s2" if spk == "s1" else "s1"
    nod, start, events, self_cls, partner_vad = make_labels(sess, spk, n, merge_gap)
    item = dict(
        name=f"{sess}_{spk}", head=x, mimi_self=load_mimi(sess, spk, n), mimi_partner=load_mimi(sess, other, n),
        nod=nod, start=start, nod_events=events, self_cls=self_cls, partner_vad=partner_vad,
        dist=boundary_targets(events, n), gest=np.zeros((n, len(GESTURES)), np.float32), gest_mask=False,
    )
    item["vap_idx"], item["bp"] = kato_targets(self_cls, partner_vad)
    if "face" in features:
        item["face"] = face_crops(f"{FACE_DIR}/{sess}_{spk}.npz", n)
    if dual:
        px = visual_features(sess, other, features, n)
        item["has_partner_head"] = px is not None
        item["partner_head"] = px if px is not None else np.zeros_like(x)
        if os.path.exists(f"{NOD_DIR}/{sess}_video_{other}.txt"):
            item["partner_nod"] = make_labels(sess, other, n, merge_gap)[0]
        else:
            item["partner_nod"] = np.full(n, -1.0, np.float32)  # unknown: masked in the loss
        item["vap"] = np.stack([vap_targets((self_cls > 0).astype(np.float32)), vap_targets(partner_vad)], 1)
    return item


class NodDataset(torch.utils.data.Dataset):
    """Random fixed-length crops from whole sessions (training) or whole sessions (eval)."""

    def __init__(self, sessions, crop=500, crops_per_epoch=None, stats=None, aug=False, aug_stretch=0.1,
                 aug_scale=0.2, aug_noise=0.05, features=("head",), merge_gap=0.0, dual=False, chiba_sessions=(),
                 chiba_weight=1.0, p_shrink=0.0, shrink_min=0.3, ccdb_videos=(), warp=0.0, warp_knot=25):
        """chiba_sessions: Chiba3Party sessions added to the items (not with dual).
        Crops are drawn with probability proportional to item length, x chiba_weight for Chiba items.
        p_shrink: probability of scaling all motion features of a training crop by U(shrink_min, 1)
        (in raw units), so small nods are seen more often."""
        self.aug, self.aug_stretch, self.aug_scale, self.aug_noise = aug, aug_stretch, aug_scale, aug_noise
        self.p_shrink, self.shrink_min = p_shrink, shrink_min
        # local time warp: log-rate is a smooth random curve (knots every warp_knot frames, std warp)
        self.warp, self.warp_knot = warp, warp_knot
        self.items = [load_item(s, k, features, merge_gap, dual) for s, k in targets() if s in set(sessions)]
        self.items += [load_chiba_item(s, p, features, merge_gap) for s, p in chiba_targets(chiba_sessions)]
        if ccdb_videos:  # CCDb-HG released cues (noddet/ccdb.py), 30 fps, own feature layout
            from .ccdb import load_ccdb_item
            self.items += [load_ccdb_item(v, features) for v in ccdb_videos]
        w = np.array([len(it["head"]) * (chiba_weight if it.get("corpus") == "chiba" else 1.0)
                      for it in self.items], np.float64)
        self.weights = w / w.sum()
        # velocity-like columns are rescaled by time-stretch augmentation: head velocities and the flow block
        n_flow = 20 * ("flow" in features) + 34 * ("flowhr" in features)  # flow blocks follow the head block
        self.vel_cols = VEL_COLS + list(range(HEAD_DIM, HEAD_DIM + n_flow))
        # motion columns: pose / translation / landmark deviations and velocities (not blendshapes, valid), flow
        self.motion_cols = np.array(list(range(MOTION_DIM)) + list(range(HEAD_DIM, HEAD_DIM + n_flow)))
        self.acc_cols, self.jerk_cols = [], []
        if "ccdb" in features:
            from .ccdb import CCDB_MOTION_COLS, CCDB_VEL_COLS
            self.vel_cols, self.motion_cols = CCDB_VEL_COLS, np.array(CCDB_MOTION_COLS)
        if "head5" in features:
            lay = head5_layout(features)
            self.vel_cols, self.acc_cols, self.jerk_cols = lay["vel"], lay["acc"], lay["jerk"]
            self.motion_cols = np.array(lay["motion"])
        if stats is None:
            allx = np.concatenate([it["head"] for it in self.items])
            stats = dict(mean=allx.mean(0), std=allx.std(0) + 1e-5)
        self.stats = stats
        for it in self.items:
            it["head"] = (it["head"] - stats["mean"]) / stats["std"]
            if "partner_head" in it:
                it["partner_head"] = ((it["partner_head"] - stats["mean"]) / stats["std"]).astype(np.float32)
                if not it["has_partner_head"]:
                    it["partner_head"][:] = 0
        self.crop = crop
        total = sum(len(it["head"]) for it in self.items)
        self.crops_per_epoch = crops_per_epoch or total // crop

    def __len__(self):
        return self.crops_per_epoch

    def __getitem__(self, i):
        it = self.items[np.random.choice(len(self.items), p=self.weights)]
        n = len(it["head"])
        if self.aug:
            return self._augmented_crop(it, n)
        s = 2 * np.random.randint(0, (n - self.crop) // 2)  # even start keeps the Mimi grid aligned
        e, ms, me = s + self.crop, s // 2, (s + self.crop) // 2
        face = {"face": torch.from_numpy(it["face"][s:e])} if "face" in it else {}
        face.update(self._dual(it, slice(s, e)))
        return dict(**face,
            head=torch.from_numpy(it["head"][s:e]),
            mimi_self=torch.from_numpy(it["mimi_self"][ms:me].astype(np.float32)),
            mimi_partner=torch.from_numpy(it["mimi_partner"][ms:me].astype(np.float32)),
            nod=torch.from_numpy(it["nod"][s:e]),
            start=torch.from_numpy(it["start"][s:e]),
            dist=torch.from_numpy(it["dist"][s:e]),
            self_cls=torch.from_numpy(it["self_cls"][s:e]),
            partner_vad=torch.from_numpy(it["partner_vad"][s:e]),
            vap_idx=torch.from_numpy(it["vap_idx"][s:e]),
            bp=torch.from_numpy(it["bp"][s:e]),
            gest=torch.from_numpy(it["gest"][s:e]), gest_mask=torch.tensor(bool(it["gest_mask"])),
        )

    def _dual(self, it, idx, rate=None):
        if "partner_head" not in it:
            return {}
        ph = it["partner_head"][idx]
        if rate is not None:  # same augmentation as the target stream
            ph = ph * np.random.uniform(1 - self.aug_scale, 1 + self.aug_scale)
            ph = ph + np.random.randn(*ph.shape).astype(np.float32) * self.aug_noise
            ph[:, self.vel_cols] *= rate
            if not it["has_partner_head"]:
                ph[:] = 0
        return dict(partner_head=torch.from_numpy(ph.astype(np.float32)),
                    has_partner_head=torch.tensor(it["has_partner_head"]),
                    partner_nod=torch.from_numpy(it["partner_nod"][idx]),
                    vap=torch.from_numpy(it["vap"][idx]))

    def _augmented_crop(self, it, n):
        """Time-stretch (nearest-frame resampling), per-sample amplitude scaling and additive noise.
        Velocity features are rescaled with the stretch so they stay consistent with the new timing."""
        g = np.exp(np.random.uniform(np.log(1 - self.aug_stretch), -np.log(1 - self.aug_stretch))) \
            if self.aug_stretch < 1 else 1.0  # global rate, log-uniform and symmetric (0.1 -> 0.9..1.11)
        rate = np.full(self.crop, g)  # source frames per output frame, per output frame
        if self.warp > 0:
            k = self.crop // self.warp_knot + 2
            rate = rate * np.exp(np.interp(np.arange(self.crop) / self.warp_knot, np.arange(k),
                                           np.random.randn(k) * self.warp))
        pos = np.concatenate([[0.0], np.cumsum(rate[:-1])])
        span = int(np.ceil(pos[-1])) + 2
        s = np.random.randint(0, max(1, n - span))
        src = np.minimum(s + np.round(pos).astype(int), n - 1)
        rate = rate.astype(np.float32)[:, None]
        head = it["head"][src] * np.random.uniform(1 - self.aug_scale, 1 + self.aug_scale)
        head = head + np.random.randn(*head.shape).astype(np.float32) * self.aug_noise
        head[:, self.vel_cols] *= rate
        head[:, self.acc_cols] *= rate ** 2  # derivatives scale with the stretch rate per order
        head[:, self.jerk_cols] *= rate ** 3
        if np.random.rand() < self.p_shrink:  # x -> k x in raw units, i.e. z -> k z + (k - 1) mean / std
            k = np.random.uniform(self.shrink_min, 1.0)
            c = self.motion_cols
            head[:, c] = k * head[:, c] + (k - 1) * self.stats["mean"][c] / self.stats["std"][c]
        msrc = np.minimum(src[::2] // 2, len(it["mimi_self"]) - 1)
        face = {"face": torch.from_numpy(it["face"][src])} if "face" in it else {}
        face.update(self._dual(it, src, rate))
        return dict(**face,
            head=torch.from_numpy(head.astype(np.float32)),
            mimi_self=torch.from_numpy(it["mimi_self"][msrc].astype(np.float32)),
            mimi_partner=torch.from_numpy(it["mimi_partner"][msrc].astype(np.float32)),
            nod=torch.from_numpy(it["nod"][src]),
            start=torch.from_numpy(it["start"][src]),
            # distances in output frames: source distances shrink/grow with the stretch rate
            dist=torch.from_numpy(np.where(it["dist"][src] >= 0, it["dist"][src] / rate, -1.0).astype(np.float32)),
            self_cls=torch.from_numpy(it["self_cls"][src]),
            partner_vad=torch.from_numpy(it["partner_vad"][src]),
            vap_idx=torch.from_numpy(it["vap_idx"][src]),
            bp=torch.from_numpy(it["bp"][src]),
            gest=torch.from_numpy(it["gest"][src]), gest_mask=torch.tensor(bool(it["gest_mask"])),
        )
