"""Extract per-frame head features from a video with MediaPipe Face Landmarker.

Output (npz, one row per video frame):
  t           (N,)      frame timestamp [s]
  detected    (N,)      bool, face found
  matrix      (N,4,4)   facial transformation matrix (head pose in canonical face space)
  blendshapes (N,52)    MediaPipe blendshape scores
  landmarks   (N,K,3)   subset of landmarks (normalized image x, y, relative z), K = len(LANDMARK_IDS)
"""
import argparse
import os
import time

import sys

import av
import mediapipe as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from noddet.data import HEAD5_REGIONS, euler_deg  # noqa: E402

# nose tip, nose bridge, forehead, chin, eye corners (R out/in, L in/out), brows, mouth corners,
# upper/lower lip, cheeks, iris centers (R, L)
LANDMARK_IDS = [1, 6, 168, 10, 152, 33, 133, 362, 263, 70, 300, 61, 291, 13, 14, 234, 454, 468, 473]
NAN_MAT = np.full((4, 4), np.nan, np.float32)


def make_landmarker(model_path):
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(opts)


def extract(video_path, model_path, max_seconds=None, crop=None, all_landmarks=False, head5=False, upscale=1.0):
    """crop = (cx, cy, size) in pixels: run on a fixed square around the face. The full-frame face detector
    sees a 1080p frame at 128 px, where a seated person's face is too small to re-detect after tracking loss."""
    landmarker = make_landmarker(model_path)
    container = av.open(video_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    ts, det, mats, bss, lms = [], [], [], [], []
    last_ms = -1
    for frame in container.decode(stream):
        t = float(frame.pts * stream.time_base)
        if max_seconds is not None and t > max_seconds:
            break
        ms = max(int(round(t * 1000)), last_ms + 1)  # VIDEO mode needs strictly increasing timestamps
        last_ms = ms
        rgb = frame.to_ndarray(format="rgb24")
        H, W = rgb.shape[:2]
        if crop is not None:
            size = min(crop[2], H, W)
            x0 = int(np.clip(crop[0] - size // 2, 0, W - size))
            y0 = int(np.clip(crop[1] - size // 2, 0, H - size))
            rgb = np.ascontiguousarray(rgb[y0:y0 + size, x0:x0 + size])
        if upscale != 1.0:  # Lanczos upsampling before MediaPipe (normalised coordinates are unchanged)
            import cv2
            rgb = np.ascontiguousarray(cv2.resize(rgb, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_LANCZOS4))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect_for_video(img, ms)
        ts.append(t)
        if res.face_landmarks:
            lm = res.face_landmarks[0]
            det.append(True)
            mats.append(np.asarray(res.facial_transformation_matrixes[0], np.float32))
            bss.append(np.array([c.score for c in res.face_blendshapes[0]], np.float32))
            ids = range(len(lm)) if all_landmarks or head5 else LANDMARK_IDS
            pts = np.array([[lm[i].x, lm[i].y, lm[i].z] for i in ids], np.float32)
            if crop is not None:  # back to full-frame normalized coordinates
                pts[:, 0] = (pts[:, 0] * size + x0) / W
                pts[:, 1] = (pts[:, 1] * size + y0) / H
            if head5:  # the 5 CCDb-HG region means, kept in float32
                pts = np.stack([pts[r].mean(0) for r in HEAD5_REGIONS])
            lms.append(pts)
        else:
            det.append(False)
            mats.append(NAN_MAT)
            bss.append(np.full(52, np.nan, np.float32))
            lms.append(np.full((5 if head5 else 478 if all_landmarks else len(LANDMARK_IDS), 3), np.nan, np.float32))
    container.close()
    landmarker.close()
    if head5:  # scripts/build_head5.py format: t, detected, pose (deg), pts5 (float32)
        pts5, det = np.stack(lms), np.array(det)
        det &= np.isfinite(pts5).all((1, 2))
        pose = np.nan_to_num(euler_deg(np.stack(mats)[:, :3, :3].astype(np.float64))).astype(np.float32)
        return dict(t=np.array(ts, np.float64), detected=det, pose=pose, pts5=np.nan_to_num(pts5),
                    matrix=np.stack(mats), crop=np.array(crop if crop is not None else [-1, -1, -1]))
    return dict(
        t=np.array(ts, np.float64), detected=np.array(det), matrix=np.stack(mats),
        blendshapes=np.stack(bss), landmarks=np.stack(lms).astype(np.float16 if all_landmarks else np.float32),
        landmark_ids=np.arange(478) if all_landmarks else np.array(LANDMARK_IDS),
        crop=np.array(crop if crop is not None else [-1, -1, -1]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "..", "models", "face_landmarker.task"))
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--crop", type=int, nargs=3, metavar=("CX", "CY", "SIZE"), default=None)
    ap.add_argument("--all-landmarks", action="store_true", help="save all 478 landmarks (float16)")
    ap.add_argument("--head5", action="store_true", help="save the 5 CCDb-HG region points (float32) + pose")
    ap.add_argument("--upscale", type=float, default=1.0, help="resize the (cropped) frame by this factor first")
    args = ap.parse_args()

    if os.path.exists(args.out):
        print(f"skip {args.out}")
        return
    start = time.time()
    feats = extract(args.video, args.model, args.max_seconds, args.crop, args.all_landmarks, args.head5, args.upscale)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp.npz"
    np.savez_compressed(tmp, **feats)
    os.replace(tmp, args.out)
    n = len(feats["t"])
    print(f"{args.out}: {n} frames, detected {feats['detected'].mean():.3f}, "
          f"{n / (time.time() - start):.1f} fps")


if __name__ == "__main__":
    main()
