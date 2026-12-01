"""CCDb-HG (Vuillecard et al., FG 2024): English dyadic conversations, per-frame head-gesture labels at 30 fps.

Until the CCDb videos are available (EULA), we use the cues released with the official code
(idiap/ccdbhg-head-gesture-recognition, data/extraction/*.p): MediaPipe head pose (3, rad),
5 MediaPipe 3D landmarks (pixels) and XGaze gaze (2), per annotated frame. Nod vs everything else.

Splits: test subjects P2, P5, P10, P20 as in the paper (25 videos, 535 nods); val subjects (ours) from the
training subjects. The model runs at the native 30 fps (the item frame index is the CCDb-HG annotation frame).
"""
import importlib
import os
import pickle

import numpy as np
from scipy.signal import lfilter

from .data import START_WIDTH, SELF_SILENT, boundary_targets

SRC = "/n/work6/mori/Data/CCDb-HG/features/ccdbhg_extracted.p"
CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work", "features_ccdb")
CCDB_FPS = 30.0
TEST_SUBJECTS = {"P2", "P5", "P10", "P20"}
VAL_SUBJECTS = {"P3", "P12", "P16"}
EMA_TAU = 10.0

# feature layout (see ccdb_features): pose_rel 3, vel 3, tr_rel 3, tvel 3, lmk_rel 15, [gaze_rel 2, gvel 2], valid 1
CCDB_VEL_COLS = [3, 4, 5, 9, 10, 11]
CCDB_MOTION_COLS = list(range(27))


class _NumpyOnly(pickle.Unpickler):
    """The release pickle only needs numpy scalars / dtypes; refuse anything else."""

    def find_class(self, module, name):
        if module.startswith("numpy") and name in ("scalar", "dtype"):
            return getattr(importlib.import_module(module.replace("numpy.core", "numpy._core")), name)
        raise pickle.UnpicklingError(f"forbidden global {module}.{name}")


def build_cache():
    os.makedirs(CACHE, exist_ok=True)
    with open(SRC, "rb") as f:
        data = _NumpyOnly(f).load()
    for v in data:
        info = v["info"]
        names = [lab[1] for lab in v["label"]]
        np.savez(f"{CACHE}/{info['name']}.npz", head_pose=np.asarray(v["head_pose"], np.float32),
                 gaze=np.asarray(v["gaze"], np.float32), landmarks=np.asarray(v["landmarks"], np.float32),
                 error=np.asarray(v["errors_extraction"], bool), label=np.asarray(names),
                 subject=info["subject"], session=info["session"], first_frame=info["frames"][0])


def videos(split):
    if not os.path.exists(CACHE) or len(os.listdir(CACHE)) < 115:
        build_cache()
    out = []
    for fn in sorted(os.listdir(CACHE)):
        subj = str(np.load(f"{CACHE}/{fn}")["subject"])
        s = "test" if subj in TEST_SUBJECTS else "val" if subj in VAL_SUBJECTS else "train"
        if s == split:
            out.append(fn[:-4])
    return out


def _ema(x, tau=EMA_TAU):
    a = 1.0 / (CCDB_FPS * tau)
    return lfilter([a], [1, a - 1], x, axis=0, zi=(1 - a) * x[:1])[0]


def ccdb_features(d, gaze=False):
    """Causal per-person normalisation, as for our corpus: deviations from a running mean plus velocities."""
    ok = ~d["error"]
    idx = np.where(ok, np.arange(len(ok)), 0)
    np.maximum.accumulate(idx, out=idx)  # hold the last valid frame
    pose = np.degrees(d["head_pose"][idx])
    pts = d["landmarks"][idx].reshape(-1, 5, 3)
    c = pts.mean(1)
    scale = np.linalg.norm(pts[:, :, :2] - c[:, None, :2], axis=2).mean(1, keepdims=True) + 1e-6
    scale_s = _ema(scale)
    lmk = ((pts - c[:, None]) / scale[:, :, None]).reshape(len(pts), -1)
    tr = c / scale_s
    vel = np.diff(np.concatenate([pose[:1], pose]), axis=0) * CCDB_FPS
    tvel = np.diff(np.concatenate([tr[:1], tr]), axis=0) * CCDB_FPS
    blocks = [pose - _ema(pose), vel, tr - _ema(tr), tvel, lmk - _ema(lmk)]
    if gaze:
        g = np.degrees(d["gaze"][idx])
        blocks += [g - _ema(g), np.diff(np.concatenate([g[:1], g]), axis=0) * CCDB_FPS]
    blocks.append(ok[idx, None].astype(np.float32))
    return np.nan_to_num(np.concatenate(blocks, 1)).astype(np.float32)


def load_ccdb_item(name, features=("ccdb",)):
    d = np.load(f"{CACHE}/{name}.npz")
    x = ccdb_features(d, gaze="gaze" in features)
    n = len(x)
    nod = (d["label"] == "Nod").astype(np.float32)
    dd = np.diff(np.concatenate([[0], nod.astype(np.int8), [0]]))
    events = list(zip(np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)))
    start = np.zeros(n, np.float32)
    for fs, _ in events:
        start[fs:fs + START_WIDTH] = 1
    n_m = (n + 1) // 2
    return dict(name=name, corpus="ccdb", head=x, mimi_self=np.zeros((n_m, 512), np.float16),
                mimi_partner=np.zeros((n_m, 512), np.float16), nod=nod, start=start, nod_events=events,
                self_cls=np.full(n, SELF_SILENT, np.int64), partner_vad=np.zeros(n, np.float32),
                dist=boundary_targets(events, n), vap_idx=np.zeros(n, np.int64), bp=np.zeros(n, np.float32))
