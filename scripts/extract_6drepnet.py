"""Head pose with 6DRepNet (an alternative to MediaPipe's pose), batched on GPU.

Faces are cropped with the same slowly-following window as extract_facecrop.py (from the MediaPipe landmark box,
smoothed over ~2 s), so MediaPipe landmark jitter does not leak into the crops.
Output (npz): t (N,), R (N, 3, 3) rotation matrices, euler (N, 3) pitch/yaw/roll in degrees (6DRepNet convention).
"""
import argparse
import os
import sys
import time

import av
import cv2
import numpy as np
import torch

import sixdrepnet

sys.path.insert(0, os.path.dirname(sixdrepnet.__file__))  # the package uses top-level imports internally
from model import SixDRepNet  # noqa: E402
import utils  # noqa: E402

from extract_facecrop import smooth_boxes  # noqa: E402

WEIGHTS = "https://cloud.ovgu.de/s/Q67RnLDy6JKLRWm/download/6DRepNet_300W_LP_AFLW2000.pth"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_model(device):
    m = SixDRepNet(backbone_name="RepVGG-B1g2", backbone_file="", deploy=True, pretrained=False)
    m.load_state_dict(torch.hub.load_state_dict_from_url(WEIGHTS, map_location="cpu"))
    return m.eval().to(device)


@torch.no_grad()
def run(model, batch, device):
    x = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2)
    R = model(x)
    return R.cpu().numpy(), (utils.compute_euler_angles_from_rotation_matrices(R) * 180 / np.pi).cpu().numpy()


def extract(video_path, head_npz, model, device, batch_size=256, max_frames=None):
    container = av.open(video_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    W, H = stream.codec_context.width, stream.codec_context.height
    boxes, t_head = smooth_boxes(head_npz, W, H)
    ts, Rs, eus, batch = [], [], [], []
    for k, frame in enumerate(container.decode(stream)):
        if max_frames is not None and k >= max_frames:
            break
        cx, cy, side = boxes[min(k, len(boxes) - 1)]
        half = int(side / 2)
        rgb = frame.to_ndarray(format="rgb24")
        x0, y0 = int(cx) - half, int(cy) - half
        if x0 < 0 or y0 < 0 or x0 + 2 * half > W or y0 + 2 * half > H:
            rgb = np.pad(rgb, ((half, half), (half, half), (0, 0)), mode="edge")
            x0, y0 = x0 + half, y0 + half
        patch = cv2.resize(rgb[y0:y0 + 2 * half, x0:x0 + 2 * half], (224, 224), interpolation=cv2.INTER_AREA)
        batch.append(((patch.astype(np.float32) / 255.0 - MEAN) / STD).astype(np.float32))
        ts.append(float(frame.pts * stream.time_base))
        if len(batch) == batch_size:
            R, e = run(model, batch, device)
            Rs.append(R); eus.append(e); batch = []
    if batch:
        R, e = run(model, batch, device)
        Rs.append(R); eus.append(e)
    container.close()
    assert max_frames is not None or len(ts) == len(t_head), (len(ts), len(t_head))
    return dict(t=np.array(ts), R=np.concatenate(Rs).astype(np.float32), euler=np.concatenate(eus).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("names", nargs="+", help="<session>_<s1|s2>")
    args = ap.parse_args()
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    data = "/n/work6/inoue/maai-data/maai-f2f-jp-2025/data"
    device = "cuda"
    model = load_model(device)
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.names:
        out = os.path.join(args.out_dir, name + ".npz")
        if os.path.exists(out):
            continue
        sess, spk = name.rsplit("_", 1)
        start = time.time()
        feats = extract(f"{data}/{sess[:8]}/{sess}/{sess}_video_{spk}.mp4",
                        f"{root}/work/features/head/{name}.npz", model, device)
        np.savez(out + ".tmp.npz", **feats)
        os.replace(out + ".tmp.npz", out)
        print(f"{out}: {len(feats['t'])} frames, {len(feats['t']) / (time.time() - start):.1f} fps", flush=True)


if __name__ == "__main__":
    main()
