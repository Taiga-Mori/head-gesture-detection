"""Detect nods of every person in a video and write them as CSV.

    uv run python scripts/detect_nods.py VIDEO --threshold 0.5 [--out nods.csv] [--ckpt work/runs/<run>/best.pt]

Output columns: track_id, conf, startTime, endTime, label   (times in seconds, label is always "nod")
  conf = the highest per-frame nod probability inside the segment (0-1). It is a ranking score, not a
         calibrated probability: higher means the model is more certain; filter or sort by it when reviewing.

Pipeline: (1) MediaPipe Face Landmarker on every 5th frame of the full frame (up to --num-faces faces), faces
linked into tracks by position; (2) for each person a fixed square crop around the face (3.5 x face width, as in
the training features: MediaPipe's 3D translation depends on the framing) and Face Landmarker on every frame
of that crop -> head features of each track on the 25 Hz grid (same code as training) -> nod detector
(head only, no audio) -> segments: frames with p >= --off joined into a segment if it contains a frame
with p >= --threshold (hysteresis), segments closer than the training merge gap joined.
--online runs the detector causally (0 ms lookahead, what a real-time system sees); default is offline
(full context, more accurate, for annotation).

Only checkpoints whose input is MediaPipe-only ("head5" features, e.g. head5,tr3d[,dt]) are supported here;
models with optical-flow input need the flow extraction scripts first.
"""
import argparse
import csv
import os
import sys
import tempfile

import av
import mediapipe as mp
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from noddet.data import FPS, HEAD5_REGIONS, euler_deg, head5_features  # noqa: E402
from noddet.evaluate import decode, predict_session  # noqa: E402
from noddet.model import build_model  # noqa: E402

NAN_MAT = np.full((4, 4), np.nan, np.float32)
MIMI_DIM = 512
CROP_RATIO = 3.5  # crop side / face width in the training features (Kyoto 3.6, Chiba 3.4, median)


def make_landmarker(model_path, num_faces):
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=num_faces,
        output_facial_transformation_matrixes=True)
    return mp.tasks.vision.FaceLandmarker.create_from_options(opts)


def frames(video, max_seconds=None, stride=1):
    """(index, time, rgb) of every stride-th frame."""
    container = av.open(video)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    for k, frame in enumerate(container.decode(stream)):
        t = float(frame.pts * stream.time_base)
        if max_seconds is not None and t > max_seconds:
            break
        if k % stride == 0:
            yield k, t, frame.to_ndarray(format="rgb24")
    container.close()


def pts5_of(lm):
    pts = np.array([[p.x, p.y, p.z] for p in lm], np.float32)
    return np.stack([pts[r].mean(0) for r in HEAD5_REGIONS])


def link_tracks(faces, max_dist=0.08, max_gap=30):
    """Greedy nearest-centroid linking. Returns {track_id: {frame: (pts5, matrix)}}."""
    tracks, last = {}, {}  # last[tid] = (frame, centroid)
    for k, fr in enumerate(faces):
        cand = sorted((float(np.linalg.norm(p[:, :2].mean(0) - c)), tid, i)
                      for i, (p, _) in enumerate(fr) for tid, (kk, c) in last.items() if k - kk <= max_gap)
        used_t, used_f = set(), set()
        for d, tid, i in cand:
            if d <= max_dist and tid not in used_t and i not in used_f:
                used_t.add(tid)
                used_f.add(i)
                tracks[tid][k] = fr[i]
                last[tid] = (k, fr[i][0][:, :2].mean(0))
        for i, f in enumerate(fr):
            if i not in used_f:
                tid = len(tracks)
                tracks[tid] = {k: f}
                last[tid] = (k, f[0][:, :2].mean(0))
    return tracks


def tiles(H, W):
    """Full frame + overlapping squares of side min(H, W) / 2 (stride half a tile): small faces in wide shots
    are too small for the face detector at full frame (it runs at 128 px)."""
    out = [(0, 0, W, H)]
    S = min(H, W) // 2
    for y in range(0, H - S + 1, S // 2):
        for x in range(0, W - S + 1, S // 2):
            out.append((x, y, S, S))
    return out


def find_people(video, model_path, num_faces, max_seconds, stride=5):
    """Pass 1: landmarks on the full frame and on tiles of every stride-th frame (image mode), duplicates merged
    -> tracks {tid: {sample: (pts5, matrix)}}."""
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=num_faces,
        output_facial_transformation_matrixes=True)
    lmk = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
    faces, shape = [], None
    for k, t, rgb in frames(video, max_seconds, stride):
        H, W = shape = rgb.shape[:2]
        fr = []
        for x0, y0, w, h in tiles(H, W):
            res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[y0:y0 + h, x0:x0 + w])))
            for lm, m in zip(res.face_landmarks, res.facial_transformation_matrixes):
                p = pts5_of(lm)
                p[:, 0] = (p[:, 0] * w + x0) / W
                p[:, 1] = (p[:, 1] * h + y0) / H
                c, width = p[:, :2].mean(0), np.ptp(p[:, 0])
                if all(np.linalg.norm(c - q[:, :2].mean(0)) > 0.5 * max(width, np.ptp(q[:, 0])) for q, _ in fr):
                    fr.append((p, np.asarray(m, np.float32)))
        faces.append(fr)
    lmk.close()
    return link_tracks(faces, max_gap=max(1, int(150 / stride))), shape


def crop_of(track, H, W):
    """Fixed square around the person's face: side = CROP_RATIO x face width (ears), as in training."""
    p = np.stack([v[0] for v in track.values()])
    cx, cy = np.median(p[:, :, 0].mean(1)) * W, np.median(p[:, :, 1].mean(1)) * H
    side = int(np.clip(CROP_RATIO * np.median(np.ptp(p[:, :, 0], axis=1)) * W, 192, min(H, W)))
    x0 = int(np.clip(cx - side / 2, 0, W - side))
    y0 = int(np.clip(cy - side / 2, 0, H - side))
    return x0, y0, side


def landmarks_in_crops(video, model_path, crops, max_seconds=None):
    """Pass 2: one single-face landmarker per person on its crop, every frame.
    Returns t (N,), and per person: detected (N,), pts5 (N,5,3) full-frame normalised, matrix (N,4,4)."""
    lmks = [make_landmarker(model_path, 1) for _ in crops]
    t, out, last_ms = [], [dict(det=[], pts=[], mat=[]) for _ in crops], -1
    for k, tt, rgb in frames(video, max_seconds):
        ms = max(int(round(tt * 1000)), last_ms + 1)
        last_ms = ms
        H, W = rgb.shape[:2]
        t.append(tt)
        for lmk, (x0, y0, side), o in zip(lmks, crops, out):
            img = np.ascontiguousarray(rgb[y0:y0 + side, x0:x0 + side])
            res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img), ms)
            if res.face_landmarks:
                p = pts5_of(res.face_landmarks[0])
                p[:, 0] = (p[:, 0] * side + x0) / W
                p[:, 1] = (p[:, 1] * side + y0) / H
                o["det"].append(True)
                o["pts"].append(p)
                o["mat"].append(np.asarray(res.facial_transformation_matrixes[0], np.float32))
            else:
                o["det"].append(False)
                o["pts"].append(np.zeros((5, 3), np.float32))
                o["mat"].append(NAN_MAT)
    for lmk in lmks:
        lmk.close()
    return np.array(t), [(np.array(o["det"]), np.stack(o["pts"]), np.stack(o["mat"])) for o in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--threshold", type=float, default=0.5, help="a segment needs a frame with p >= this")
    ap.add_argument("--off", type=float, default=None, help="segment extent: frames with p >= this "
                    "(default 0.7 x threshold)")
    ap.add_argument("--out", default=None, help="CSV path (default: VIDEO basename + _nods.csv)")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "work/runs/h5v2_tr3d/best.pt"))
    ap.add_argument("--online", action="store_true", help="causal detector (0 ms lookahead)")
    ap.add_argument("--num-faces", type=int, default=4)
    ap.add_argument("--min-track-sec", type=float, default=2.0, help="drop tracks detected for less than this")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--face-model", default=os.path.join(ROOT, "models", "face_landmarker.task"))
    args = ap.parse_args()
    off = args.off if args.off is not None else 0.7 * args.threshold
    out = args.out or os.path.splitext(os.path.basename(args.video))[0] + "_nods.csv"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    feats = tuple(ck.get("features", ("head",)))
    if "head5" not in feats or {"flow", "flowhr", "face", "lmk"} & set(feats):
        sys.exit(f"checkpoint features {feats}: only MediaPipe-only (head5) models are supported")
    model = build_model(ck["cfg"]).eval()
    model.load_state_dict(ck["state"])
    stats = dict(np.load(os.path.join(os.path.dirname(args.ckpt), "stats.npz")))
    merge = int(round(ck.get("merge_gap", 0.0) * FPS))
    head_dim = ck["cfg"].get("head_dim", len(stats["mean"]))

    print(f"pass 1 (find people): {args.video}", flush=True)
    tracks, (H, W) = find_people(args.video, args.face_model, args.num_faces, args.max_seconds)
    tracks = [tr for tr in sorted(tracks.values(), key=lambda tr: min(tr)) if len(tr) * 5 >= args.min_track_sec * 30]
    crops = [crop_of(tr, H, W) for tr in tracks]
    print(f"{len(crops)} people, crops (x0, y0, side): {crops}", flush=True)
    print("pass 2 (landmarks per person)", flush=True)
    t, people = landmarks_in_crops(args.video, args.face_model, crops, args.max_seconds)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(f"{tmp}/head5")
        os.makedirs(f"{tmp}/head")
        for tid, (det, pts5, mats) in enumerate(people):
            pose = np.nan_to_num(euler_deg(mats[:, :3, :3].astype(np.float64))).astype(np.float32)
            np.savez(f"{tmp}/head5/x.npz", t=t, detected=det, pose=pose, pts5=pts5, matrix=mats)
            np.savez(f"{tmp}/head/x.npz", t=t, detected=det, matrix=mats)  # MediaPipe translation ("tr3d")
            x = head5_features(f"{tmp}/head5/x.npz", None, feats)
            x = ((x - stats["mean"]) / stats["std"]).astype(np.float32)[:, :head_dim]
            n = len(x)
            item = dict(head=x, mimi_self=np.zeros(((n + 1) // 2, MIMI_DIM), np.float32),
                        mimi_partner=np.zeros(((n + 1) // 2, MIMI_DIM), np.float32))
            with torch.no_grad():
                pred = predict_session(model, item, 1 if args.online else None, False, False, "cpu")
            p = pred if pred.ndim == 1 else pred[:, 0]
            k0 = len(rows)
            for s, e, _ in decode(p, args.threshold, min(off, args.threshold), None, 3, merge):
                rows.append((tid, float(p[s:e].max()), s / FPS, e / FPS))
            print(f"person {tid}: face found in {det.mean():.0%} of frames, {len(rows) - k0} nods", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "conf", "startTime", "endTime", "label"])
        for tid, conf, s, e in rows:
            w.writerow([tid, f"{conf:.3f}", f"{s:.2f}", f"{e:.2f}", "nod"])
    print(f"{len(rows)} nods -> {out}")


if __name__ == "__main__":
    main()
