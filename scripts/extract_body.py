"""Upper-body landmarks with MediaPipe Pose Landmarker (full model), every video frame, full frame.

Output (npz, one row per video frame):
  t         (N,)       frame timestamp [s]
  detected  (N,)       bool, a person found
  lmk       (N, 33, 4) normalised image x, y, relative z, visibility (NaN where not detected)
"""
import argparse
import os
import time

import av
import mediapipe as mp
import numpy as np


def extract(video, model_path, max_seconds=None):
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)
    lm = mp.tasks.vision.PoseLandmarker.create_from_options(opts)
    container = av.open(video)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    ts, det, out, last_ms = [], [], [], -1
    for frame in container.decode(stream):
        t = float(frame.pts * stream.time_base)
        if max_seconds is not None and t > max_seconds:
            break
        ms = max(int(round(t * 1000)), last_ms + 1)
        last_ms = ms
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.to_ndarray(format="rgb24")), ms)
        ts.append(t)
        if res.pose_landmarks:
            det.append(True)
            out.append([[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks[0]])
        else:
            det.append(False)
            out.append(np.full((33, 4), np.nan))
    container.close()
    lm.close()
    return dict(t=np.array(ts), detected=np.array(det), lmk=np.array(out, np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "..", "models", "pose_landmarker_full.task"))
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args()
    if os.path.exists(args.out):
        return
    start = time.time()
    d = extract(args.video, args.model, args.max_seconds)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp.npz"
    np.savez_compressed(tmp, **d)
    os.replace(tmp, args.out)
    print(f"{args.out}: {len(d['t'])} frames, detected {d['detected'].mean():.3f}, {len(d['t']) / (time.time() - start):.1f} fps")


if __name__ == "__main__":
    main()
