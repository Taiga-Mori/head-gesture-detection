"""Nod detection on an arbitrary video with the KCreg model (Conformer + EMA + boundary regression).

Steps (same feature code as training, see noddet/data.py and scripts/extract_*.py):
  1. find people: MediaPipe faces on every 5th frame (full frame + tiles), linked into tracks;
  2. per person, a fixed square crop around the face (3.5 x face width, as in training) ->
     MediaPipe head features, optical flow and high-resolution optical flow of every frame;
  3. head + flow + flowhr features on the 25 Hz grid -> ensemble of KCreg checkpoints -> per-frame
     nod probability and regressed distances to the nod start / end;
  4. decoding (hysteresis, merge, boundary refinement) -> segments.
Audio is optional: a separate recording of a person's own voice (e.g. a headset channel) can be given per
person; the partner stream is then the sum of the other given channels. A mixed room microphone cannot be
assigned to speakers, so by default the model runs on head motion only.
"""
import glob
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from noddet.data import FPS, flow_features, head_features  # noqa: E402
from noddet.evaluate import decode, predict_session  # noqa: E402
from noddet.model import build_model  # noqa: E402
from noddet.usecase import valley_split  # noqa: E402

MODEL_DIR = os.environ.get("NODDET_MODEL_DIR", os.path.join(ROOT, "models", "kcreg"))
FACE_MODEL = os.path.join(ROOT, "models", "face_landmarker.task")
MIMI_DIM = 512
# Decoding presets (median of the values tuned on the validation sets of the 8 cross-validation runs):
#   detect   - maximise event F1 (a nod counts if a segment overlaps it); boundaries from the probability
#   boundary - maximise IoU>=0.5 F1; boundaries moved onto the regressed nod start / end
PRESETS = {"detect": dict(on=0.55, off=0.3, alpha=0.0), "boundary": dict(on=0.6, off=0.45, alpha=1.0)}
# training audio level (scripts/extract_mimi_chiba.py: median active level of the training channels)
AUDIO_TARGET_LEVEL = float(os.environ.get("NODDET_AUDIO_LEVEL", "0.0629"))


def load_models(model_dir=MODEL_DIR, device="cpu"):
    """Every <model_dir>/*/best.pt (with stats.npz beside it) -> list of (model, stats, merge_gap_frames)."""
    out = []
    for ck_path in sorted(glob.glob(os.path.join(model_dir, "*", "best.pt"))):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        feats = tuple(ck["features"])
        if feats != ("head", "flow", "flowhr", "dt"):
            raise ValueError(f"{ck_path}: features {feats}, expected head,flow,flowhr,dt")
        m = build_model(ck["cfg"]).to(device).eval()
        m.load_state_dict(ck["state"])
        stats = dict(np.load(os.path.join(os.path.dirname(ck_path), "stats.npz")))
        out.append((m, stats, int(round(ck.get("merge_gap", 0.0) * FPS))))
    if not out:
        raise FileNotFoundError(f"no checkpoints in {model_dir} (run scripts/bundle_model.py)")
    return out


def video_info(video):
    import av
    with av.open(video) as c:
        s = c.streams.video[0]
        dur = float(s.duration * s.time_base) if s.duration else float(c.duration / 1e6)
        return dict(width=s.codec_context.width, height=s.codec_context.height,
                    fps=float(s.average_rate or 0), duration=dur)


def find_people(video, num_faces=4, min_track_sec=2.0, max_seconds=None):
    """-> list of dict(crop=(x0, y0, side), first=sec, frames=n_samples), ordered left to right."""
    from detect_nods import crop_of, find_people as _find
    tracks, (H, W) = _find(video, FACE_MODEL, num_faces, max_seconds)
    fps = video_info(video)["fps"] or 30.0
    people = []
    for tr in tracks.values():
        if len(tr) * 5 < min_track_sec * fps:
            continue
        x0, y0, side = crop_of(tr, H, W)
        people.append(dict(crop=(x0, y0, side), first=min(tr) * 5 / fps, samples=len(tr)))
    people.sort(key=lambda p: p["crop"][0] + p["crop"][2] / 2)
    # the same face found twice (overlapping crops): keep the longer track
    kept = []
    for p in sorted(people, key=lambda p: -p["samples"]):
        cx, cy = p["crop"][0] + p["crop"][2] / 2, p["crop"][1] + p["crop"][2] / 2
        if all(np.hypot(cx - q["crop"][0] - q["crop"][2] / 2, cy - q["crop"][1] - q["crop"][2] / 2) > 0.3 * q["crop"][2]
               for q in kept):
            kept.append(p)
    return sorted(kept, key=lambda p: p["crop"][0] + p["crop"][2] / 2)


def thumbnail(video, crop, path, at=None):
    """JPEG of a person's crop (first decodable frame after `at` seconds)."""
    import av
    import cv2
    x0, y0, side = crop
    with av.open(video) as c:
        s = c.streams.video[0]
        if at:
            c.seek(int(at / s.time_base), stream=s, backward=True)
        for fr in c.decode(s):
            img = fr.to_ndarray(format="bgr24")[y0:y0 + side, x0:x0 + side]
            cv2.imwrite(path, cv2.resize(img, (160, 160)))
            return path


def _extract_person(args):
    """Worker: MediaPipe head features, flow and high-resolution flow for one person's crop -> npz paths."""
    video, crop, work, tag, max_seconds = args
    import cv2
    import extract_flow
    import extract_flowhr
    import extract_head
    cv2.setNumThreads(1)
    x0, y0, side = crop
    paths = {k: os.path.join(work, f"{tag}_{k}.npz") for k in ("head", "flow", "flowhr")}
    if not os.path.exists(paths["head"]):
        h = extract_head.extract(video, FACE_MODEL, max_seconds, crop=(x0 + side // 2, y0 + side // 2, side))
        np.savez_compressed(paths["head"], **h)
    n_frames = len(np.load(paths["head"])["t"])
    for k, mod in (("flow", extract_flow), ("flowhr", extract_flowhr)):
        if not os.path.exists(paths[k]):
            np.savez_compressed(paths[k], **mod.extract(video, paths["head"], n_frames if max_seconds else None))
    return paths


def extract_people(video, people, work, max_seconds=None, workers=None, progress=None):
    """Feature extraction for every person in parallel processes. progress(done, total) after each person."""
    os.makedirs(work, exist_ok=True)
    jobs = [(video, tuple(p["crop"]), work, f"p{i}", max_seconds) for i, p in enumerate(people)]
    out = [None] * len(jobs)
    if len(jobs) == 1 or workers == 1:
        for i, j in enumerate(jobs):
            out[i] = _extract_person(j)
            if progress:
                progress(i + 1, len(jobs))
        return out
    # spawn, not fork: the parent already runs torch / MediaPipe threads (fork would deadlock)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers or min(len(jobs), os.cpu_count() or 1), mp_context=ctx) as ex:
        futs = {ex.submit(_extract_person, j): i for i, j in enumerate(jobs)}
        for done, f in enumerate(_as_completed(futs), 1):
            out[futs[f]] = f.result()
            if progress:
                progress(done, len(jobs))
    return out


def _as_completed(futs):
    from concurrent.futures import as_completed
    return as_completed(futs)


def person_features(paths):
    """(n, 115) model input before normalisation and the fraction of frames with a detected face."""
    x = head_features(paths["head"], dt=True)
    n = len(x)
    x = np.concatenate([x, flow_features(paths["flow"], n, dt=True), flow_features(paths["flowhr"], n, dt=True)], 1)
    return x, float(np.load(paths["head"])["detected"].mean())


def mimi_features(wavs, n, device):
    """wavs: {person index: wav path}. -> {index: (self (n/2, 512), partner (n/2, 512))}."""
    import soundfile as sf
    from extract_mimi import encode
    from extract_mimi_chiba import active_level
    from huggingface_hub import hf_hub_download
    from moshi.models import loaders
    from scipy.signal import resample_poly
    if AUDIO_TARGET_LEVEL <= 0:
        raise RuntimeError("audio level of the training data unknown (NODDET_AUDIO_LEVEL)")
    ch = {}
    for i, p in wavs.items():
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        x = x.mean(1)
        x = resample_poly(x, 16000, sr).astype(np.float32) if sr != 16000 else x
        x = x * AUDIO_TARGET_LEVEL / max(active_level(x), 1e-6)  # level of the whole recording, as in training
        ch[i] = x[:int((n / FPS + 1) * 16000)]  # only the processed part of the video
    L = max(len(x) for x in ch.values())
    ch = {i: np.pad(x, (0, L - len(x))) for i, x in ch.items()}
    mimi = loaders.get_mimi(hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME), device=device).eval()
    n_m = (n + 1) // 2

    def enc(x):
        m = encode(mimi, resample_poly(x, 3, 2).astype(np.float32), device).astype(np.float32)
        return np.concatenate([m, np.zeros((max(0, n_m - len(m)), MIMI_DIM), np.float32)])[:n_m]

    out = {}
    for i in ch:
        others = [ch[j] for j in ch if j != i]
        out[i] = (enc(ch[i]), enc(np.sum(others, 0)) if others else None)
    return out


def predict(models, x, mimi=None, device="cpu"):
    """Ensemble-averaged per-frame output (n, 4): nod prob, start prob, log1p dist to start, to end."""
    n = len(x)
    ms, mp = (mimi if mimi else (None, None))
    item = dict(mimi_self=ms if ms is not None else np.zeros(((n + 1) // 2, MIMI_DIM), np.float32),
                mimi_partner=mp if mp is not None else np.zeros(((n + 1) // 2, MIMI_DIM), np.float32))
    acc = 0
    for m, stats, _ in models:
        item["head"] = ((x - stats["mean"]) / stats["std"]).astype(np.float32)
        with torch.no_grad():
            acc = acc + predict_session(m, item, None, ms is not None, mp is not None, device)
    return acc / len(models)


def segments(pred, on, off, alpha, merge, min_len=3):
    """Hysteresis segments of pred[:, 0]; boundaries moved by `alpha` towards the regressed start / end.
    -> list of (start_frame, end_frame, score)."""
    p = pred[:, 0]
    ev = valley_split(decode(p, on, min(off, on), None, min_len, merge), p, None)
    out = []
    for s, e, _ in ev:
        ns, ne = s, e
        if alpha > 0 and pred.shape[1] >= 4:
            t = np.arange(s, e)
            d = np.expm1(np.clip(pred[s:e, 2:4], 0, 6))
            ns = int(np.clip(round((1 - alpha) * s + alpha * np.median(t - d[:, 0])), 0, len(p) - 1))
            ne = int(np.clip(round((1 - alpha) * e + alpha * np.median(t + d[:, 1])), ns + 1, len(p)))
        out.append((ns, ne, float(p[s:e].max())))
    return out


def save_result(path, video, people, preds, merge):
    """Per-frame outputs + metadata (re-decoding with other thresholds needs only this file)."""
    np.savez_compressed(path, **{f"pred{i}": p for i, p in enumerate(preds)},
                        meta=json.dumps(dict(video=os.path.abspath(video), people=people, merge=merge, fps=FPS)))


def load_result(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    return meta, [d[f"pred{i}"] for i in range(len(meta["people"]))]


def detect(video, work, models, num_faces=4, min_track_sec=2.0, max_seconds=None, audio=None, device="cpu",
           people=None, workers=None, progress=lambda stage, frac: None):
    """Whole pipeline. audio: {person index: own-voice wav}. Writes <work>/result.npz and person thumbnails.
    -> (meta, preds) as load_result."""
    os.makedirs(work, exist_ok=True)
    if people is None:
        progress("finding people", 0.0)
        people = find_people(video, num_faces, min_track_sec, max_seconds)
    if not people:
        raise RuntimeError("no face found in the video")
    for i, p in enumerate(people):
        p.setdefault("name", f"P{i}")
        p["thumb"] = thumbnail(video, p["crop"], os.path.join(work, f"p{i}.jpg"), p.get("first"))
    progress("extracting features", 0.05)
    paths = extract_people(video, people, work, max_seconds, workers,
                           lambda d, t: progress("extracting features", 0.05 + 0.85 * d / t))
    progress("running the model", 0.9)
    feats = [person_features(pa) for pa in paths]
    n = min(len(x) for x, _ in feats)
    mimi = mimi_features(audio, n, device) if audio else {}
    preds = []
    for i, (x, det) in enumerate(feats):
        people[i]["face_found"] = det
        preds.append(predict(models, x[:n], mimi.get(i), device).astype(np.float32))
    merge = models[0][2]
    save_result(os.path.join(work, "result.npz"), video, people, preds, merge)
    progress("done", 1.0)
    return load_result(os.path.join(work, "result.npz"))


def to_rows(meta, preds, on, off, alpha, selected=None, names=None):
    """Segments of the selected people (indices) -> rows for export (times in seconds)."""
    rows = []
    for i, pred in enumerate(preds):
        if selected is not None and i not in selected:
            continue
        name = (names or {}).get(i) or meta["people"][i].get("name", f"P{i}")
        for s, e, sc in segments(pred, on, off, alpha, meta["merge"]):
            rows.append(dict(person=name, start=s / FPS, end=e / FPS, score=sc))
    return rows
