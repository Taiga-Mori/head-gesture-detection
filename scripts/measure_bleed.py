"""Measure partner bleed in per-speaker mic channels with the utterance annotations as ground truth.

Per channel, 20 ms frame levels (dB, 16 kHz) are pooled over sessions into three frame sets, using only frames at
least MARGIN s inside / outside annotated utterances:
  self-only (own speech, partner silent), partner-only (bleed), silence (neither).
Reported (medians over frames):
  SBR      = self-only - partner-only        (own speech over bleed; higher = less bleed)
  residual = partner-only - silence          (bleed above the noise floor; 0 dB = removed)
  AUC      = ROC AUC of the frame level for "own speech active" vs. "partner-only" frames
  self_dev = own-speech level change vs. the raw mic (distortion of own speech; ~0 is good)

uv run python scripts/measure_bleed.py --sessions 20251218_01 [...]
"""
import argparse
import glob
import os

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = "/n/work6/inoue/maai-data/maai-f2f-jp-2025"
VERSIONS = {
    "raw": lambda s, k: glob.glob(f"{C}/data/{s[:8]}/{s}/{s}_audio_{k}.wav")[0],
    "bleedfree_v1": lambda s, k: f"{C}/data/audio_bleedfree_16k/{s}_audio_{k}.wav",
    "bleedfree_v2": lambda s, k: f"{C}/data/audio_bleedfree_v2_16k/{s}_audio_{k}.wav",
    "maai_new": lambda s, k: f"{ROOT}/work/audio_bleed_new/{s}_{k}.wav",
}
CHIBA_VERSIONS = {
    "raw": lambda s, p: f"/n/work6/mori/Data/Chiba3Party/wav/chiba{s}-{p}.wav",
    "maai_new": lambda s, p: f"{ROOT}/work/chiba/audio_bleed_new/{s}_s{'ABC'.index(p) + 1}.wav",
}
HOP = 0.02
MARGIN = 0.1


def levels(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if sr != 16000:
        x = resample_poly(x, 160, sr // 100).astype(np.float32)
    n = len(x) // 320
    return 10 * np.log10(np.mean(x[: n * 320].reshape(n, 320) ** 2, 1) + 1e-10)


def masks(sess, spk, n):
    act = {"s1": np.zeros(n, bool), "s2": np.zeros(n, bool)}
    near = {"s1": np.zeros(n, bool), "s2": np.zeros(n, bool)}
    with open(f"{C}/annotation/trans/txt/{sess}_audio_stereo.txt") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3 or p[2][:2] not in act:
                continue
            s, e = int(p[0]) / 1000, int(p[1]) / 1000
            act[p[2][:2]][int((s + MARGIN) / HOP):max(int((s + MARGIN) / HOP), int((e - MARGIN) / HOP))] = True
            near[p[2][:2]][max(0, int((s - MARGIN) / HOP)):int((e + MARGIN) / HOP) + 1] = True
    o = "s2" if spk == "s1" else "s1"
    return dict(self_only=act[spk] & ~near[o], partner_only=act[o] & ~near[spk], silence=~near[spk] & ~near[o],
                self_any=act[spk])


def chiba_masks(sess, p, n):
    import sys
    sys.path.insert(0, ROOT)
    from noddet.data import read_eaf
    tiers = read_eaf(sess)
    act = {q: np.zeros(n, bool) for q in "ABC"}
    near = {q: np.zeros(n, bool) for q in "ABC"}
    for q in "ABC":
        for s, e, _ in tiers.get(f"{q}.luu", []):
            act[q][int((s + MARGIN) / HOP):max(int((s + MARGIN) / HOP), int((e - MARGIN) / HOP))] = True
            near[q][max(0, int((s - MARGIN) / HOP)):int((e + MARGIN) / HOP) + 1] = True
    o = [q for q in "ABC" if q != p]
    others_act, others_near = act[o[0]] | act[o[1]], near[o[0]] | near[o[1]]
    return dict(self_only=act[p] & ~others_near, partner_only=others_act & ~near[p], silence=~near[p] & ~others_near,
                self_any=act[p])


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    v = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(v)) + 1
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--versions", nargs="+", default=None)
    ap.add_argument("--chiba", action="store_true", help="sessions are Chiba3Party ids (3 mics A/B/C)")
    args = ap.parse_args()
    table = CHIBA_VERSIONS if args.chiba else VERSIONS
    args.versions = args.versions or list(table)
    pool = {v: {k: [] for k in ("self_only", "partner_only", "silence", "self_any", "self_dev")}
            for v in args.versions}
    for sess in args.sessions:
        for spk in ("ABC" if args.chiba else ("s1", "s2")):
            lv = {v: levels(table[v](sess, spk)) for v in args.versions}
            n = min(len(x) for x in lv.values())
            m = chiba_masks(sess, spk, n) if args.chiba else masks(sess, spk, n)
            ref = lv["raw"][:n] if "raw" in lv else None
            for v, x in lv.items():
                x = x[:n]
                for k in ("self_only", "partner_only", "silence", "self_any"):
                    pool[v][k].append(x[m[k][:n]])
                if ref is not None:
                    pool[v]["self_dev"].append((x - ref)[m["self_only"][:n]])
    print(f"{len(args.sessions)} sessions; frames self-only {sum(len(a) for a in pool[args.versions[0]]['self_only'])}"
          f", partner-only {sum(len(a) for a in pool[args.versions[0]]['partner_only'])}")
    print(f"{'version':14s} {'SBR dB':>8s} {'residual dB':>12s} {'AUC':>7s} {'self_dev dB':>12s}")
    for v in args.versions:
        p = {k: np.concatenate(a) if a else np.zeros(0) for k, a in pool[v].items()}
        sbr = np.median(p["self_only"]) - np.median(p["partner_only"])
        res = np.median(p["partner_only"]) - np.median(p["silence"])
        dev = np.median(p["self_dev"]) if len(p["self_dev"]) else float("nan")
        print(f"{v:14s} {sbr:8.1f} {res:12.1f} {auc(p['self_any'], p['partner_only']):7.3f} {dev:12.1f}", flush=True)


if __name__ == "__main__":
    main()
