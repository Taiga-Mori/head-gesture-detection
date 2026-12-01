"""Train the nod detector with modality dropout and dynamic chunk masking.

uv run python -m noddet.train --out work/runs/base
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import FPS, NodDataset, load_splits
from .evaluate import evaluate, predict_session, tune_thresholds
from .model import build_model

# (name, chunk, use_self, use_partner) evaluated on validation every epoch
VAL_CONDITIONS = [("offline_all", None, True, True), ("offline_head", None, False, False),
                  ("online1_all", 1, True, True), ("online1_head", 1, False, False)]
AUDIO_ONLY_CONDITION = ("offline_audio", None, True, True, False)


def sample_chunk(max_chunk, mode="both"):
    """Attention chunk for a training batch: None = full context (offline), k = k-frame chunks (online)."""
    if mode == "offline":
        return None
    if mode == "online":
        return 1
    return None if random.random() < 0.5 else random.randint(1, max_chunk)


def mil_loss(logits, nod):
    """Each annotated nod (contiguous run of nod frames in the crop) should reach p -> 1 at least once."""
    on = nod > 0.5
    first = on & ~F.pad(on, (1, 0))[:, :-1]
    seg = torch.cumsum(first.long(), 1) * on  # 1.. per nod, 0 outside
    T = seg.shape[1]
    idx = (torch.arange(seg.shape[0], device=seg.device)[:, None] * (T + 1) + seg)[on]
    if idx.numel() == 0:
        return logits.sum() * 0
    mx = torch.full((seg.shape[0] * (T + 1),), -1e4, device=logits.device, dtype=logits.dtype)
    mx = mx.scatter_reduce(0, idx, logits[on], reduce="amax")
    return F.binary_cross_entropy_with_logits(mx[torch.unique(idx)], torch.ones_like(mx[torch.unique(idx)]))


def run_validation(model, ds, device, conditions=VAL_CONDITIONS, merge=0):
    res = {}
    for name, chunk, us, up, *uh in conditions:
        preds = [predict_session(model, it, chunk, us, up, device, *uh) for it in ds.items]
        params, r = tune_thresholds(preds, ds.items, chunk, merge)
        res[name] = dict(**params, **{k: float(v) for k, v in r.items()})
    return res


SEL_GRID = [(on, off) for on in (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7) for off in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
            if off <= on]


def gesture_val_scores(model, ds, device, merge):
    """Overlap-matching (annotation aid) F1 per class on validation, thresholds tuned on a coarse grid."""
    from .gesture_eval import ClassView
    from .usecase import annotation
    res = {}
    for c, g in [(-1, "nod"), (0, "shake"), (1, "tilt")]:
        view = ClassView(model, c).eval()
        items = [dict(it, nod_events=it["nod_events"] if c < 0 else it["gest_events"][g]) for it in ds.items]
        with torch.no_grad():
            ps = [predict_session(view, it, None, False, False, device) for it in items]
        res[g] = max(annotation(ps, items, on, off, merge)["F1"] for on, off in SEL_GRID)
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", choices=["nod", "gest"], default="nod",
                    help="gest: checkpoint score = mean Chiba-val overlap F1 over nod / shake / tilt (offline, head only)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights (0 = off); validate / save the EMA")
    ap.add_argument("--winlstm", type=int, default=0, help="units of the 5-frame-window BiLSTM baseline (0 = off)")
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--lstm", choices=["bi", "uni"], default=None, help="simple LSTM baseline (model.LSTMDetector)")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--crop", type=int, default=500)
    ap.add_argument("--max-chunk", type=int, default=25)
    ap.add_argument("--mode", default="both", choices=["both", "online", "offline"],
                    help="train / select the model for both uses, real time only (0 ms lookahead) or offline only")
    ap.add_argument("--p-drop-audio", type=float, default=0.4)
    ap.add_argument("--p-drop-head", type=float, default=0.0,
                    help="drop head input (only for samples that keep some audio); 1.0 = audio-only model")
    ap.add_argument("--w-self", type=float, default=0.3)
    ap.add_argument("--w-partner", type=float, default=0.3)
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--w-gest", type=float, default=0.0,
                    help="> 0 adds shake / tilt / other detection (Chiba labels; masked on Kyoto)")
    ap.add_argument("--kato-aux", action="store_true",
                    help="add Kato et al. auxiliary heads (VAP / VAD / BP / BD) to the single-stream model; "
                         "weights --w-vap --w-vad --w-bp --w-bd")
    ap.add_argument("--aux-always", action="store_true",
                    help="train the Kato auxiliary heads on every sample, also when its audio was dropped")
    ap.add_argument("--no-kyoto", action="store_true", help="train and select on Chiba only (needs --chiba)")
    ap.add_argument("--w-mil", type=float, default=0.0,
                    help="> 0 adds a per-nod loss: BCE(max logit inside each annotated nod, 1), favours event recall")
    ap.add_argument("--w-start", type=float, default=0.0, help="> 0 adds the nod-onset head")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--fusion", default="add", choices=["add", "xattn"])
    ap.add_argument("--w-reg", type=float, default=0.0, help="> 0 adds start/end distance regression")
    ap.add_argument("--w-bound", type=float, default=0.0,
                    help="extra nod-BCE weight on frames within --bound-k frames of a nod boundary (0 = off)")
    ap.add_argument("--bound-k", type=int, default=2)
    ap.add_argument("--dual", action="store_true", help="VAP-style two-stream model with partner video + VAP target")
    ap.add_argument("--kato", action="store_true", help="Kato et al. dyadic audio model + head (model.KatoNodDetector)")
    ap.add_argument("--kato-self-layers", type=int, default=1)
    ap.add_argument("--kato-cross-layers", type=int, default=3)
    ap.add_argument("--block", default="transformer", choices=["transformer", "conformer"])
    ap.add_argument("--no-head", action="store_true", help="kato: audio only (Kato et al. as is)")
    ap.add_argument("--left-context", type=int, default=200, help="attention left context in frames (25 Hz)")
    ap.add_argument("--w-vad", type=float, default=1.0, help="kato: VAD of both speakers")
    ap.add_argument("--w-bp", type=float, default=1.0, help="kato: own backchannel prediction (500 ms ahead)")
    ap.add_argument("--w-bd", type=float, default=1.0, help="kato: own backchannel detection")
    ap.add_argument("--bc-pos-weight", type=float, default=3.0, help="kato: positive weight of BP / BD")
    ap.add_argument("--w-vap", type=float, default=0.5)
    ap.add_argument("--w-partner-nod", type=float, default=0.5)
    ap.add_argument("--p-drop-partner-head", type=float, default=0.3)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast in training (saves memory for face crops)")
    ap.add_argument("--merge-gap", type=float, default=0.0,
                    help="count nods separated by less than this many seconds as one event")
    ap.add_argument("--aug", action="store_true", help="time-stretch / amplitude / noise augmentation")
    ap.add_argument("--features", default="head", help="comma-separated visual feature blocks: head,flow,lmk")
    ap.add_argument("--init", default=None, help="checkpoint to initialise from (e.g. audio-only pretraining); "
                    "tensors whose shape differs are left as initialised")
    ap.add_argument("--chiba", action="store_true", help="also train / validate on Chiba3Party (3-party)")
    ap.add_argument("--chiba-weight", type=float, default=1.0, help="sampling weight of Chiba frames vs ours")
    ap.add_argument("--p-shrink", type=float, default=0.0, help="probability of shrinking head motion (with --aug)")
    ap.add_argument("--shrink-min", type=float, default=0.3)
    ap.add_argument("--aug-stretch", type=float, default=0.1, help="global time-stretch range (log-uniform, 1-x..1/(1-x))")
    ap.add_argument("--warp", type=float, default=0.0, help="std of the local log time-warp rate (0 = off)")
    ap.add_argument("--warp-knot", type=int, default=25, help="frames between time-warp knots")
    ap.add_argument("--ccdb", action="store_true", help="train / validate on CCDb-HG released cues only "
                    "(use with --features ccdb[,gaze] --p-drop-audio 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w-tr3", type=float, default=0.0,
                    help="auxiliary regression of MediaPipe's head translation (needs --features ...,tr3aux)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits = load_splits()
    t0 = time.time()
    features = tuple(args.features.split(","))
    if args.ccdb:
        from .ccdb import videos as ccdb_videos
        splits = dict(splits, train=[], val=[])
    train_ds = NodDataset([] if args.no_kyoto else splits["train"], crop=args.crop, aug=args.aug, features=features, merge_gap=args.merge_gap,
                          dual=args.dual, chiba_sessions=splits["chiba_train"] if args.chiba else (),
                          chiba_weight=args.chiba_weight, p_shrink=args.p_shrink, shrink_min=args.shrink_min,
                          aug_stretch=args.aug_stretch, warp=args.warp, warp_knot=args.warp_knot,
                          ccdb_videos=ccdb_videos("train") if args.ccdb else ())
    val_ds = NodDataset([] if args.no_kyoto else splits["val"], stats=train_ds.stats, features=features, merge_gap=args.merge_gap,
                        dual=args.dual, ccdb_videos=ccdb_videos("val") if args.ccdb else ())
    chiba_val = (NodDataset([], stats=train_ds.stats, features=features, merge_gap=args.merge_gap,
                            chiba_sessions=splits["chiba_val"]) if args.chiba else None)
    merge = int(round(args.merge_gap * FPS))
    np.savez(f"{args.out}/stats.npz", **train_ds.stats)
    print(f"loaded {len(train_ds.items)} train / {len(val_ds.items)} val items in {time.time() - t0:.0f}s", flush=True)

    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                         drop_last=True, persistent_workers=True,
                                         worker_init_fn=lambda i: np.random.seed(args.seed * 1000 + i + int(time.time())))
    head_dim = train_ds.items[0]["head"].shape[1]
    if "tr3aux" in features:  # the last 6 columns are the translation target, not model input
        head_dim -= 6
    if args.kato:
        cfg = dict(arch="kato", head_dim=head_dim, d=args.d, self_layers=args.kato_self_layers,
                   cross_layers=args.kato_cross_layers, ff=4 * args.d, dropout=args.dropout,
                   left_context=args.left_context, block=args.block, start_head=args.w_start > 0,
                   use_head=not args.no_head)
    elif args.winlstm:
        cfg = dict(arch="winlstm", head_dim=head_dim, window=args.window, units=args.winlstm, layers=2,
                   dropout=args.dropout, start_head=args.w_start > 0, n_gest=3 if args.w_gest > 0 else 0)
    elif args.lstm:
        cfg = dict(arch="lstm", head_dim=head_dim, d=args.d, layers=2, dropout=args.dropout,
                   bidirectional=args.lstm == "bi", start_head=args.w_start > 0, n_gest=3 if args.w_gest > 0 else 0)
    elif args.dual:
        cfg = dict(arch="dual", head_dim=head_dim, d=args.d, layers=args.layers, ff=4 * args.d,
                   start_head=args.w_start > 0, dropout=args.dropout)
    else:
        cfg = dict(head_dim=head_dim, d=args.d, layers=args.layers, ff=4 * args.d, start_head=args.w_start > 0,
                   left_context=args.left_context,
                   dropout=args.dropout, fusion=args.fusion,
                   face="face" in features, reg_head=args.w_reg > 0, tr3_head=args.w_tr3 > 0,
                   n_gest=3 if args.w_gest > 0 else 0, kato_aux=args.kato_aux)
    model = build_model(cfg).to(device)
    if args.init:
        own = model.state_dict()
        src = {k: v for k, v in torch.load(args.init, map_location=device, weights_only=False)["state"].items()
               if k in own and v.shape == own[k].shape}
        model.load_state_dict(src, strict=False)
        print(f"init from {args.init}: {len(src)}/{len(own)} tensors", flush=True)
    ema = (torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema),
                                                use_buffers=True) if args.ema > 0 else None)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    pos_weight = torch.tensor(args.pos_weight, device=device)

    best, history = -1.0, []
    for epoch in range(args.epochs):
        model.train()
        tot, nb, t0 = 0.0, 0, time.time()
        for b in loader:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            B = b["head"].shape[0]
            has_self = torch.rand(B, device=device) >= args.p_drop_audio
            has_partner = torch.rand(B, device=device) >= args.p_drop_audio
            if args.p_drop_head >= 1.0:  # audio-only: always give both streams
                has_self[:] = has_partner[:] = True
            has_head = ~((torch.rand(B, device=device) < args.p_drop_head) & (has_self | has_partner))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                extra = {}
                if args.dual:
                    hp = b["has_partner_head"] & (torch.rand(B, device=device) >= args.p_drop_partner_head)
                    extra = dict(partner_head=b["partner_head"], has_partner_head=hp)
                y = model(b["head"], b["mimi_self"], b["mimi_partner"], has_self, has_partner,
                          chunk=sample_chunk(args.max_chunk, args.mode), has_head=has_head, face=b.get("face"), **extra)
            y = {k: v.float() for k, v in y.items()}
            if args.w_bound > 0:  # up-weight frames next to label transitions (boundary precision)
                nb_ = b["nod"]
                edge = F.pad((nb_[:, 1:] != nb_[:, :-1]).float(), (0, 1)) + F.pad((nb_[:, 1:] != nb_[:, :-1]).float(), (1, 0))
                near = F.max_pool1d(edge.clamp(max=1)[:, None], 2 * args.bound_k - 1, 1, args.bound_k - 1)[:, 0]
                wt = 1 + args.w_bound * near
                loss = F.binary_cross_entropy_with_logits(y["nod"], nb_, weight=wt / wt.mean(), pos_weight=pos_weight)
            else:
                loss = F.binary_cross_entropy_with_logits(y["nod"], b["nod"], pos_weight=pos_weight)
            if args.w_mil > 0:
                loss = loss + args.w_mil * mil_loss(y["nod"], b["nod"])
            if args.w_gest > 0 and b["gest_mask"].any():
                gm = b["gest_mask"]
                loss = loss + args.w_gest * F.binary_cross_entropy_with_logits(y["gest"][gm], b["gest"][gm])
            if args.w_tr3 > 0 and has_head.any():  # MediaPipe translation from the CCDb-compatible head input
                loss = loss + args.w_tr3 * F.smooth_l1_loss(y["tr3"][has_head], b["head"][has_head][..., head_dim:])
            if args.dual:
                known = b["partner_nod"] >= 0
                if known.any():
                    loss = loss + args.w_partner_nod * F.binary_cross_entropy_with_logits(
                        y["partner_nod"][known], b["partner_nod"][known])
                loss = loss + args.w_vap * F.binary_cross_entropy_with_logits(y["vap"], b["vap"])
            if "dist" in y:
                inside = b["dist"][..., 0] >= 0
                if inside.any():
                    loss = loss + args.w_reg * F.smooth_l1_loss(y["dist"][inside], torch.log1p(b["dist"][inside]))
            if "vap256" in y:  # Kato et al. auxiliary tasks, only where the audio they describe was given
                hs, hp = (torch.ones_like(has_self),) * 2 if args.aux_always else (has_self, has_partner)
                both = hs & hp
                if both.any():
                    loss = loss + args.w_vap * F.cross_entropy(y["vap256"][both].flatten(0, 1),
                                                               b["vap_idx"][both].flatten())
                bcw = torch.tensor(args.bc_pos_weight, device=device)
                if hs.any():
                    loss = loss + args.w_vad * F.binary_cross_entropy_with_logits(
                        y["vad2"][..., 0][hs], (b["self_cls"][hs] > 0).float())
                    loss = loss + args.w_bp * F.binary_cross_entropy_with_logits(
                        y["bp"][hs], b["bp"][hs], pos_weight=bcw)
                    loss = loss + args.w_bd * F.binary_cross_entropy_with_logits(
                        y["bd"][hs], (b["self_cls"][hs] == 1).float(), pos_weight=bcw)
                if hp.any():
                    loss = loss + args.w_vad * F.binary_cross_entropy_with_logits(
                        y["vad2"][..., 1][hp], b["partner_vad"][hp])
            if "start" in y:
                loss = loss + args.w_start * F.binary_cross_entropy_with_logits(y["start"], b["start"])
            # auxiliary speech targets only where that audio stream was given
            if "self_cls" in y and has_self.any():
                loss = loss + args.w_self * F.cross_entropy(y["self_cls"][has_self].flatten(0, 1),
                                                            b["self_cls"][has_self].flatten())
            if "partner_vad" in y and has_partner.any():
                loss = loss + args.w_partner * F.binary_cross_entropy_with_logits(
                    y["partner_vad"][has_partner], b["partner_vad"][has_partner])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            tot += loss.item()
            nb += 1
        conds = VAL_CONDITIONS + ([AUDIO_ONLY_CONDITION] if args.p_drop_head > 0 else [])
        if args.p_drop_head >= 1.0:
            conds = [AUDIO_ONLY_CONDITION, ("online1_audio", 1, True, True, False)]
        if args.mode != "both":
            conds = [c for c in conds if (c[1] is None) == (args.mode == "offline")]
        net = ema.module if ema is not None else model
        val = run_validation(net, val_ds, device, conds, merge) if val_ds.items else {}
        score = float(np.mean([v["event_f1"] for v in val.values()])) if val else 0.0
        if chiba_val is not None:  # both corpora count equally
            cv = run_validation(net, chiba_val, device, conds, merge)
            cs = float(np.mean([v["event_f1"] for v in cv.values()]))
            score = cs if args.no_kyoto else (score + cs) / 2
            val.update({f"chiba_{k}": v for k, v in cv.items()})
            if args.select == "gest":
                ga = gesture_val_scores(net, chiba_val, device, merge)
                score = float(np.mean(list(ga.values())))
                val.update({f"annot_{k}": dict(event_f1=v, frame_f1=0.0) for k, v in ga.items()})
        history.append(dict(epoch=epoch, loss=tot / nb, val=val))
        print(f"ep {epoch:02d} loss {tot / nb:.4f} ({time.time() - t0:.0f}s) | " +
              " ".join(f"{k}: evF1 {v['event_f1']:.3f} frF1 {v['frame_f1']:.3f}" for k, v in val.items()), flush=True)
        if score > best:
            best = score
            torch.save(dict(cfg=cfg, state=net.state_dict(), epoch=epoch, val=val, features=features,
                            merge_gap=args.merge_gap, chiba=args.chiba),
                       f"{args.out}/best.pt")
        with open(f"{args.out}/history.json", "w") as f:
            json.dump(dict(args=vars(args), history=history), f, indent=1)


if __name__ == "__main__":
    main()
