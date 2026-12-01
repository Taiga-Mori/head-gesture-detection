"""Small grayscale face crops for a learned visual encoder.

The crop window follows the face slowly (causal running mean of the landmark box, ~2 s), so head motion
such as a nod stays visible as motion inside the crop instead of being cancelled by tracking.
Output (npz): t (N,) frame timestamps, crops (N, SIZE, SIZE) uint8.
"""
import argparse
import os
import time

import av
import cv2
import numpy as np
from scipy.signal import lfilter

SIZE = 96
MARGIN = 1.5  # crop side = MARGIN x face box height
TAU_FRAMES = 60  # ~2 s at 29.97 fps
FOREHEAD, CHIN, CHEEK_R, CHEEK_L = 3, 4, 15, 16  # indices into the saved landmark subset


def smooth_boxes(head_npz, W, H):
    """Per-frame (cx, cy, side) in full-frame pixels, causally smoothed; missed detections hold the last box."""
    d = np.load(head_npz)
    lm = d["landmarks"][:, :, :2].astype(np.float64)
    x = lm[:, [CHEEK_R, CHEEK_L], 0] * W
    y = lm[:, [FOREHEAD, CHIN], 1] * H
    box = np.stack([x.mean(1), y.mean(1), (y.max(1) - y.min(1)) * MARGIN], 1)
    det = d["detected"] & np.isfinite(box).all(1)
    first = np.argmax(det)
    idx = np.where(det, np.arange(len(det)), first)
    np.maximum.accumulate(idx, out=idx)
    box = box[idx]
    a = 1.0 / TAU_FRAMES
    return lfilter([a], [1, a - 1], box, axis=0, zi=(1 - a) * box[:1])[0], d["t"]


def extract(video_path, head_npz, max_frames=None):
    container = av.open(video_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    W, H = stream.codec_context.width, stream.codec_context.height
    boxes, t_head = smooth_boxes(head_npz, W, H)
    ts, crops = [], []
    for k, frame in enumerate(container.decode(stream)):
        if max_frames is not None and k >= max_frames:
            break
        cx, cy, side = boxes[min(k, len(boxes) - 1)]
        half = int(side / 2)
        x0, y0 = int(cx) - half, int(cy) - half
        gray = frame.to_ndarray(format="gray")
        pad = np.pad(gray, half, mode="edge") if (x0 < 0 or y0 < 0 or x0 + 2 * half > W or y0 + 2 * half > H) else None
        if pad is not None:
            patch = pad[y0 + half:y0 + 3 * half, x0 + half:x0 + 3 * half]
        else:
            patch = gray[y0:y0 + 2 * half, x0:x0 + 2 * half]
        crops.append(cv2.resize(patch, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
        ts.append(float(frame.pts * stream.time_base))
    container.close()
    assert max_frames is not None or len(ts) == len(t_head), (len(ts), len(t_head))
    return dict(t=np.array(ts), crops=np.stack(crops))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("head_npz")
    ap.add_argument("out")
    args = ap.parse_args()
    if os.path.exists(args.out):
        return
    cv2.setNumThreads(1)
    start = time.time()
    feats = extract(args.video, args.head_npz)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp.npz"
    np.savez(tmp, **feats)
    os.replace(tmp, args.out)
    print(f"{args.out}: {len(feats['t'])} frames, {len(feats['t']) / (time.time() - start):.1f} fps")


if __name__ == "__main__":
    main()
