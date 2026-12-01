"""Higher-resolution optical flow of the face, for small nods.

The flow image is a crop that follows the face slowly (as in extract_facecrop.py, side = 1.5 x face height),
resized to SIZE, so the face is about twice as large as in extract_flow.py.
Output (npz, one row per video frame):
  t     (N,)     frame timestamp [s]
  flow  (N, 34)  mean (vx, vy) in a 4x4 grid over the face (32), and the median flow of the whole crop (2);
                 in face heights per frame, flow from the previous frame to this one
"""
import argparse
import os
import time

import av
import cv2
import numpy as np

from extract_facecrop import MARGIN, smooth_boxes

SIZE = 256
GRID = 4


def extract(video_path, head_npz, max_frames=None):
    container = av.open(video_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    W, H = stream.codec_context.width, stream.codec_context.height
    boxes, t_head = smooth_boxes(head_npz, W, H)
    face = SIZE / MARGIN  # face height in resized crop pixels
    edges = np.linspace((SIZE - face) / 2, (SIZE + face) / 2, GRID + 1).round().astype(int)
    ts, feats, prev = [], [], None
    for k, frame in enumerate(container.decode(stream)):
        if max_frames is not None and k >= max_frames:
            break
        cx, cy, side = boxes[min(k, len(boxes) - 1)]
        half = int(side / 2)
        x0, y0 = int(cx) - half, int(cy) - half
        gray = frame.to_ndarray(format="gray")
        if x0 < 0 or y0 < 0 or x0 + 2 * half > W or y0 + 2 * half > H:
            patch = np.pad(gray, half, mode="edge")[y0 + half:y0 + 3 * half, x0 + half:x0 + 3 * half]
        else:
            patch = gray[y0:y0 + 2 * half, x0:x0 + 2 * half]
        img = cv2.resize(patch, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        f = np.zeros(2 * GRID * GRID + 2, np.float32)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, img, None, 0.5, 3, 15, 3, 5, 1.1, 0)
            for i in range(GRID):
                for j in range(GRID):
                    cell = flow[edges[i]:edges[i + 1], edges[j]:edges[j + 1]]
                    f[2 * (GRID * i + j):2 * (GRID * i + j) + 2] = cell.reshape(-1, 2).mean(0) / face
            f[-2:] = np.median(flow.reshape(-1, 2), 0) / face
        prev = img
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
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    if os.path.exists(args.out):
        return
    cv2.setNumThreads(1)
    start = time.time()
    feats = extract(args.video, args.head_npz, args.max_frames)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp.npz"
    np.savez_compressed(tmp, **feats)
    os.replace(tmp, args.out)
    print(f"{args.out}: {len(feats['t'])} frames, {len(feats['t']) / (time.time() - start):.1f} fps")


if __name__ == "__main__":
    main()
