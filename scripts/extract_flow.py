"""Dense optical-flow features of the face, to capture subtle head motion that landmark jitter hides.

Uses the same fixed crop as extract_head.py (stored in its npz) and the per-frame face box from its landmarks.
Output (npz, one row per video frame):
  t     (N,)     frame timestamp [s]
  flow  (N, 20)  mean (vx, vy) in a 3x3 grid over the face box (18), and the median flow of the whole crop (2);
                 in face-box heights per frame, flow from the previous frame to this one
"""
import argparse
import os
import time

import av
import cv2
import numpy as np

SIZE = 240  # crop is downscaled to SIZE x SIZE before computing flow
# indices into the saved landmark subset: forehead (10), chin (152), cheeks (234, 454)
FOREHEAD, CHIN, CHEEK_R, CHEEK_L = 3, 4, 15, 16


def face_boxes(head_npz, W, H, x0, y0, size):
    """Per-frame face box (x1, y1, x2, y2) in downscaled crop pixels; missed detections hold the last box."""
    d = np.load(head_npz)
    lm = d["landmarks"][:, :, :2].astype(np.float64)
    xs = lm[:, [CHEEK_R, CHEEK_L], 0] * W - x0
    ys = lm[:, [FOREHEAD, CHIN], 1] * H - y0
    box = np.stack([xs.min(1), ys.min(1), xs.max(1), ys.max(1)], 1) * SIZE / size
    det = d["detected"] & np.isfinite(box).all(1)
    idx = np.where(det, np.arange(len(det)), 0)
    np.maximum.accumulate(idx, out=idx)
    box = box[idx]
    box[~det[idx]] = [SIZE / 4, SIZE / 4, 3 * SIZE / 4, 3 * SIZE / 4]
    return d["t"], d["crop"], box


def extract(video_path, head_npz, max_frames=None):
    container = av.open(video_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    W, H = stream.codec_context.width, stream.codec_context.height
    crop = np.load(head_npz)["crop"]
    size = min(int(crop[2]), H, W)
    x0 = int(np.clip(crop[0] - size // 2, 0, W - size))
    y0 = int(np.clip(crop[1] - size // 2, 0, H - size))
    t_head, _, boxes = face_boxes(head_npz, W, H, x0, y0, size)

    ts, feats, prev = [], [], None
    for k, frame in enumerate(container.decode(stream)):
        if max_frames is not None and k >= max_frames:
            break
        gray = frame.to_ndarray(format="gray")[y0:y0 + size, x0:x0 + size]
        gray = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        f = np.zeros(20, np.float32)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 11, 3, 5, 1.1, 0)
            bx1, by1, bx2, by2 = boxes[min(k, len(boxes) - 1)]
            h = max(by2 - by1, 8.0)
            xe = np.linspace(bx1, bx2, 4).round().astype(int).clip(0, SIZE - 1)
            ye = np.linspace(by1, by2, 4).round().astype(int).clip(0, SIZE - 1)
            for i in range(3):
                for j in range(3):
                    cell = flow[ye[i]:max(ye[i + 1], ye[i] + 1), xe[j]:max(xe[j + 1], xe[j] + 1)]
                    f[2 * (3 * i + j):2 * (3 * i + j) + 2] = cell.reshape(-1, 2).mean(0) / h
            f[18:] = np.median(flow.reshape(-1, 2), 0) / h
        prev = gray
        ts.append(float(frame.pts * stream.time_base))
        feats.append(f)
    container.close()
    assert max_frames is not None or len(ts) == len(t_head), (len(ts), len(t_head))
    return dict(t=np.array(ts), flow=np.stack(feats))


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
    np.savez_compressed(tmp, **feats)
    os.replace(tmp, args.out)
    print(f"{args.out}: {len(feats['t'])} frames, {len(feats['t']) / (time.time() - start):.1f} fps")


if __name__ == "__main__":
    main()
