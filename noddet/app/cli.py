"""Nod detection on a video (KCreg model) -> CSV and ELAN .eaf, one tier per person.

  uv run python -m noddet.app.cli VIDEO [--out-dir DIR] [--preset detect|boundary] [--persons 0,2]
                                        [--names Alice,Bob] [--audio 0=a.wav --audio 1=b.wav]

Every person whose face is visible for at least --min-track-sec is processed (people are numbered left to
right: P0, P1, ...). Outputs <out-dir>/<video name>_nods.csv and _nods.eaf; <out-dir>/<video name>_work/
keeps the features and the per-frame model output, so --redecode re-thresholds without recomputing.
Presets: detect = most nods found (event F1), boundary = nod start / end as exact as possible (IoU F1).
"""
import argparse
import os
import sys
import time

import torch

from . import export, pipeline


def parse_audio(items):
    out = {}
    for it in items or []:
        k, _, path = it.partition("=")
        if not path or not k.isdigit():
            sys.exit(f"--audio expects PERSON_INDEX=WAV, got {it!r}")
        out[int(k)] = path
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out-dir", default=None, help="default: next to the video")
    ap.add_argument("--preset", choices=list(pipeline.PRESETS), default="detect")
    ap.add_argument("--on", type=float, default=None, help="segment needs a frame with p >= on (overrides preset)")
    ap.add_argument("--off", type=float, default=None, help="segment extent: frames with p >= off")
    ap.add_argument("--alpha", type=float, default=None, help="0 = boundaries from p, 1 = regressed boundaries")
    ap.add_argument("--persons", default=None, help="comma-separated person indices to output (default all)")
    ap.add_argument("--names", default=None, help="comma-separated names for P0, P1, ... (tier names)")
    ap.add_argument("--audio", action="append", help="PERSON=WAV: separate recording of that person's voice")
    ap.add_argument("--num-faces", type=int, default=4)
    ap.add_argument("--min-track-sec", type=float, default=2.0)
    ap.add_argument("--max-seconds", type=float, default=None, help="only the first N seconds")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--workers", type=int, default=None, help="parallel feature-extraction processes")
    ap.add_argument("--model-dir", default=pipeline.MODEL_DIR)
    ap.add_argument("--redecode", action="store_true", help="reuse the saved model output in the work dir")
    a = ap.parse_args(argv)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    base = os.path.splitext(os.path.basename(a.video))[0]
    out_dir = a.out_dir or os.path.dirname(os.path.abspath(a.video))
    work = os.path.join(out_dir, f"{base}_work")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    if a.redecode:
        meta, preds = pipeline.load_result(os.path.join(work, "result.npz"))
    else:
        models = pipeline.load_models(a.model_dir, device)
        print(f"{len(models)} checkpoints, device {device}", flush=True)
        last = [None]

        def progress(stage, frac):
            if stage != last[0]:
                print(f"[{time.time() - t0:6.0f}s] {stage}", flush=True)
                last[0] = stage

        meta, preds = pipeline.detect(a.video, work, models, a.num_faces, a.min_track_sec, a.max_seconds,
                                      parse_audio(a.audio), device, workers=a.workers, progress=progress)
    for i, p in enumerate(meta["people"]):
        print(f"P{i}: crop (x0, y0, side) {tuple(p['crop'])}, face found in {p.get('face_found', 0):.0%} of frames, "
              f"thumbnail {p.get('thumb')}")
    pr = dict(pipeline.PRESETS[a.preset])
    for k in ("on", "off", "alpha"):
        if getattr(a, k) is not None:
            pr[k] = getattr(a, k)
    sel = [int(s) for s in a.persons.split(",")] if a.persons else None
    names = dict(enumerate(a.names.split(","))) if a.names else None
    rows = pipeline.to_rows(meta, preds, pr["on"], pr["off"], pr["alpha"], sel, names)
    persons = [(names or {}).get(i) or f"P{i}" for i in range(len(preds)) if sel is None or i in sel]
    csv_path, eaf_path = os.path.join(out_dir, f"{base}_nods.csv"), os.path.join(out_dir, f"{base}_nods.eaf")
    export.write_csv(csv_path, rows)
    export.write_eaf(eaf_path, rows, persons, meta["video"])
    for p in persons:
        print(f"{p}: {sum(r['person'] == p for r in rows)} nods")
    print(f"-> {csv_path}\n-> {eaf_path}  ({time.time() - t0:.0f}s, on {pr['on']} off {pr['off']} alpha {pr['alpha']})")


if __name__ == "__main__":
    main()
