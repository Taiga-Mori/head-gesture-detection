"""Head pose with alternative CPU estimators, for comparison with MediaPipe.

  3ddfa: 3DDFA_V2 (ONNX, MobileNet 120x120); frame-to-frame tracking from the previous frame's landmarks,
         initialised / re-initialised from the MediaPipe face box.
  osf:   OpenSeeFace tracker (ONNX), run on the same fixed crop as extract_head.py.
Output (npz): t (N,), euler (N, 3) in the estimator's own convention (NaN when no face), fps (CPU speed).
"""
import argparse
import os
import sys
import time

import av
import numpy as np
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TP = os.path.join(ROOT, "third_party")
FOREHEAD, CHIN, CHEEK_R, CHEEK_L = 3, 4, 15, 16  # indices into the saved MediaPipe landmark subset


def mp_boxes(head_npz, W, H):
    d = np.load(head_npz)
    lm = d["landmarks"][:, :, :2].astype(np.float64)
    x, y = lm[:, [CHEEK_R, CHEEK_L], 0] * W, lm[:, [FOREHEAD, CHIN], 1] * H
    return np.stack([x.min(1), y.min(1), x.max(1), y.max(1)], 1), d["detected"], d["crop"]


class ThreeDDFA:
    def __init__(self):
        import functools
        import torch
        # the repo's one-off .pth -> .onnx conversion uses the TorchScript exporter (torch >= 2.9 defaults to dynamo)
        torch.onnx.export = functools.partial(torch.onnx.export, dynamo=False)
        sys.path.insert(0, os.path.join(TP, "3DDFA_V2"))
        from TDDFA_ONNX import TDDFA_ONNX
        from utils.functions import parse_roi_box_from_landmark
        from utils.pose import calc_pose
        cfg = yaml.safe_load(open(os.path.join(TP, "3DDFA_V2/configs/mb1_120x120.yml")))
        for k in ["checkpoint_fp", "bfm_fp"]:
            cfg[k] = os.path.join(TP, "3DDFA_V2", cfg[k])
        self.model, self.roi_from_lmk, self.calc_pose = TDDFA_ONNX(**cfg), parse_roi_box_from_landmark, calc_pose
        self.prev = None

    def __call__(self, bgr, mp_box):
        if self.prev is None:
            if mp_box is None:
                return None
            params, rois = self.model(bgr, [list(mp_box) + [1.0]], crop_policy="box")
        else:
            params, rois = self.model(bgr, [self.prev], crop_policy="landmark")
            roi = rois[0]
            if not (40 < roi[2] - roi[0] < 1500):  # tracking lost: re-initialise from MediaPipe next frame
                self.prev = None
                return None
        ver = self.model.recon_vers(params, rois, dense_flag=False)[0]
        self.prev = ver
        _, pose = self.calc_pose(params[0])  # yaw, pitch, roll
        return np.array(pose, np.float32)


class OpenSeeFace:
    def __init__(self, size):
        sys.path.insert(0, os.path.join(TP, "OpenSeeFace"))
        from tracker import Tracker
        self.tracker = Tracker(size, size, model_type=3, max_faces=1, max_threads=1, silent=True, no_gaze=True,
                               model_dir=os.path.join(TP, "OpenSeeFace/models"))

    def __call__(self, bgr, mp_box):
        faces = self.tracker.predict(bgr)
        if faces and faces[0].success and faces[0].euler is not None:
            return np.asarray(faces[0].euler, np.float32)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["3ddfa", "osf"])
    ap.add_argument("out_dir")
    ap.add_argument("names", nargs="+", help="<session>_<s1|s2>")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    data = "/n/work6/inoue/maai-data/maai-f2f-jp-2025/data"
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.names:
        out = os.path.join(args.out_dir, name + ".npz")
        if os.path.exists(out):
            continue
        sess, spk = name.rsplit("_", 1)
        container = av.open(f"{data}/{sess[:8]}/{sess}/{sess}_video_{spk}.mp4")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        W, H = stream.codec_context.width, stream.codec_context.height
        boxes, det, crop = mp_boxes(f"{ROOT}/work/features/head/{name}.npz", W, H)
        size = min(int(crop[2]), H, W)
        x0 = int(np.clip(crop[0] - size // 2, 0, W - size))
        y0 = int(np.clip(crop[1] - size // 2, 0, H - size))
        est = ThreeDDFA() if args.method == "3ddfa" else OpenSeeFace(size)
        ts, eus, busy = [], [], 0.0
        for k, frame in enumerate(container.decode(stream)):
            if args.max_frames is not None and k >= args.max_frames:
                break
            bgr = np.ascontiguousarray(frame.to_ndarray(format="bgr24")[y0:y0 + size, x0:x0 + size])
            box = boxes[k] - [x0, y0, x0, y0] if k < len(det) and det[k] else None
            t0 = time.perf_counter()
            e = est(bgr, box)
            busy += time.perf_counter() - t0
            ts.append(float(frame.pts * stream.time_base))
            eus.append(e if e is not None else np.full(3, np.nan, np.float32))
        container.close()
        np.savez(out + ".tmp.npz", t=np.array(ts), euler=np.stack(eus), fps=len(ts) / busy)
        os.replace(out + ".tmp.npz", out)
        print(f"{out}: {len(ts)} frames, valid {np.isfinite(np.stack(eus)[:, 0]).mean():.3f}, "
              f"estimator {len(ts) / busy:.1f} fps (CPU)", flush=True)


if __name__ == "__main__":
    main()
