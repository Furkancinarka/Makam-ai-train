"""Self-supervised pretraining of a CNN backbone on unlabelled pitch images (with lightly), one fold per run.

The network learns without labels to give similar outputs for two "views" that should mean the same thing:
  --pairs recording (default): two DIFFERENT 30 s segments of the same recording, each augmented. A recording has one
            makam, so this teaches what stays the same across a piece. Which segments belong to one recording is not
            a label (it is known for any audio file).
  --pairs segment: two augmentations of the same segment (classic SimCLR / VICReg setting).
Augmentations keep the pitch axis untouched (shifting it would change the intervals from the tonic, i.e. the makam):
circular time shift, random time crop (60-100% of the 30 s, resized back), frequency / time masking, gain, a little
noise.

Methods (losses and heads from lightly, https://github.com/lightly-ai/lightly):
  vicreg (default): variance-invariance-covariance loss, no negatives, works with small batches.
  byol: online network + predictor against a momentum (EMA) target network.

Only the training folds of --fold are used; labels are never used for training. At the start and at the end, the
frozen features are checked with a k-nearest-neighbour classifier (training-fold labels -> test fold), as a report
only (nothing is chosen with it). Starts from ImageNet weights for resnet18 / efficientnet_b0 (as the supervised runs).

Output: <out>/<model>_<data>_sslpre_fold<k>/
  backbone.pt   Net state_dict without the classification layer; train_cnn.py --approach ssl_sup / ssl_sup20 loads it
  result.json   kNN check after pretraining (test_acc, test_macro_f1, ...; "knn_before" = ImageNet features), history
Resumable (ckpt.pt after every epoch); with --deadline it stops after the epoch that passes it (exit code 3).

    python src/ssl_pretrain.py --model resnet18 --data pitch --fold 0 --data-dir kaggle_dataset_v2 \
        --folds kaggle_dataset_v2/folds.csv
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score

from train_cnn import CACHE, Net, batch, load_data, roll_time, spec_mask


def strip_head(net):
    """Replace the classification layer by Identity; returns the feature size."""
    m = net.net
    if net.name in ("resnet18", "resnet50"):
        d = m.fc.in_features; m.fc = nn.Identity()
    elif net.name == "efficientnet_b0":
        d = m.classifier[1].in_features; m.classifier = nn.Identity()
    elif net.name == "custom":
        d = m.head[-1].in_features; m.head[-1] = nn.Identity()
    else:
        raise ValueError(f"no self-supervised setup for {net.name}")
    return d


def time_crop(x, lo=0.6):
    """Per sample: keep a random 60-100% stretch of the time axis and resize it back to full length."""
    B, C, H, W = x.shape
    out = torch.empty_like(x)
    widths = torch.randint(max(2, int(lo * W)), W + 1, (B,)).tolist()
    for i, w in enumerate(widths):
        s = int(torch.randint(0, W - w + 1, (1,)))
        out[i] = F.interpolate(x[i:i + 1, :, :, s:s + w], size=(H, W), mode="bilinear", align_corners=False)[0]
    return out


def view(x):
    x = spec_mask(time_crop(roll_time(x)))
    x = x * torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    return (x + 0.02 * torch.randn_like(x)).clamp(0, 1)


@torch.no_grad()
def features(backbone, X, idx, dev, bs=256):
    backbone.eval()
    out = []
    for i in range(0, len(idx), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(F.normalize(backbone(batch(X, idx[i:i + bs], dev)).float(), dim=1))
    backbone.train()
    return torch.cat(out)


@torch.no_grad()
def knn_check(backbone, X, y, tr, te, dev, k=20, temp=0.07):
    """Weighted kNN on frozen, L2-normalised features: training-fold labels -> test-fold predictions."""
    ftr, fte = features(backbone, X, tr, dev), features(backbone, X, te, dev)
    ytr = y[tr].to(dev)
    n_cls = int(y.max()) + 1
    pred = []
    for i in range(0, len(te), 512):
        sim, j = (fte[i:i + 512] @ ftr.T).topk(k, dim=1)
        votes = torch.zeros(len(sim), n_cls, device=dev).scatter_add_(1, ytr[j], (sim / temp).exp())
        pred.append(votes.argmax(1))
    p, t = torch.cat(pred).cpu().numpy(), y[te].numpy()
    return {"test_acc": float((p == t).mean()), "test_macro_f1": float(f1_score(t, p, average="macro")),
            "test_macro_precision": float(precision_score(t, p, average="macro", zero_division=0)),
            "test_macro_recall": float(recall_score(t, p, average="macro", zero_division=0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["resnet18", "efficientnet_b0", "custom", "resnet50"])
    ap.add_argument("--data", required=True, choices=["mel", "linear", "pitch", "pitch3"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--method", default="vicreg", choices=["vicreg", "byol"])
    ap.add_argument("--pairs", default="recording", choices=["recording", "segment"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--no-pretrained", action="store_true", help="start from random weights instead of ImageNet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--data-dir", default=str(CACHE))
    ap.add_argument("--folds", default="splits/folds.csv")
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--bench", type=int, default=0, help="time N steps and exit")
    a = ap.parse_args()
    from lightly.loss import NegativeCosineSimilarity, VICRegLoss
    from lightly.models.modules.heads import BYOLPredictionHead, BYOLProjectionHead, VICRegProjectionHead
    from lightly.models.utils import update_momentum
    from lightly.utils.scheduler import cosine_schedule

    name = f"{a.model}_{a.data}_sslpre_fold{a.fold}"
    out = Path(a.out) / name
    if (out / "result.json").exists() and not a.bench:
        print("already done:", name)
        return
    torch.manual_seed(a.seed + a.fold)
    rng = np.random.RandomState(a.seed + a.fold)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    X, y, tr, te, rec = load_data(a.data, a.fold, a.data_dir, a.folds)
    pretrained = a.model != "custom" and not a.no_pretrained
    backbone = Net(a.model, int(y.max()) + 1, pretrained, a.img_size, in_hw=tuple(X.shape[-2:]),
                   in_ch=1 if X.dim() == 3 else X.shape[1])
    d = strip_head(backbone)
    backbone = backbone.to(dev)
    if a.method == "vicreg":
        proj = VICRegProjectionHead(d, 2048, 2048, 3).to(dev)
        pred_head, criterion, params = None, VICRegLoss(), list(backbone.parameters()) + list(proj.parameters())
    else:
        proj = BYOLProjectionHead(d, 2048, 256).to(dev)
        pred_head = BYOLPredictionHead(256, 2048, 256).to(dev)
        criterion = NegativeCosineSimilarity()
        params = list(backbone.parameters()) + list(proj.parameters()) + list(pred_head.parameters())
        backbone_t, proj_t = copy.deepcopy(backbone), copy.deepcopy(proj)
        for p in list(backbone_t.parameters()) + list(proj_t.parameters()):
            p.requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    steps = len(tr) // a.batch
    total = steps * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler()

    # segments of each training recording, for the positive pairs
    groups = {}
    for i in tr:
        groups.setdefault(rec[i], []).append(i)
    groups = {r: np.array(v) for r, v in groups.items()}

    def partners(idx):
        if a.pairs == "segment":
            return idx
        outp = []
        for i in idx:
            g = groups[rec[i]]
            outp.append(i if len(g) == 1 else rng.choice(g[g != i]))
        return np.array(outp)

    print(f"{name}: {a.method}, pairs={a.pairs}, train segments={len(tr)} ({len(groups)} recordings), "
          f"feature size {d}, pretrained={pretrained}, {steps} steps x {a.epochs} epochs", flush=True)
    hist, start_ep, spent, knn_before = [], 0, 0.0, None
    ckpt = out / "ckpt.pt"
    if ckpt.exists() and not a.bench:
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        backbone.load_state_dict(s["backbone"]); proj.load_state_dict(s["proj"]); opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"])
        if pred_head is not None:
            pred_head.load_state_dict(s["pred"]); backbone_t.load_state_dict(s["backbone_t"])
            proj_t.load_state_dict(s["proj_t"])
        hist, start_ep, spent, knn_before = s["hist"], s["epoch"], s["minutes"], s["knn_before"]
        rng.set_state(s["rng"]); torch.set_rng_state(s["torch_rng"])
        print(f"resumed at epoch {start_ep}", flush=True)
    elif not a.bench:
        knn_before = knn_check(backbone, X, y, tr, te, dev)
        print(f"kNN on the starting features: acc={knn_before['test_acc']:.4f} "
              f"macroF1={knn_before['test_macro_f1']:.4f}", flush=True)

    t0 = time.time()
    for ep in range(start_ep, a.epochs):
        perm = rng.permutation(tr)
        tot, n, stds = 0.0, 0, []
        for s_ in range(steps):
            i1 = perm[s_ * a.batch:(s_ + 1) * a.batch]
            i2 = partners(i1)
            x1, x2 = view(batch(X, i1, dev)), view(batch(X, i2, dev))
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                h1, h2 = backbone(x1), backbone(x2)
                z1, z2 = proj(h1), proj(h2)
                if a.method == "byol":
                    m = cosine_schedule(ep * steps + s_, total, 0.99, 1.0)
                    update_momentum(backbone, backbone_t, m); update_momentum(proj, proj_t, m)
                    p1, p2 = pred_head(z1), pred_head(z2)
                    with torch.no_grad():
                        t1, t2 = proj_t(backbone_t(x1)), proj_t(backbone_t(x2))
            if a.method == "vicreg":
                loss = criterion(z1.float(), z2.float())
            else:
                loss = 0.5 * (criterion(p1.float(), t2.float()) + criterion(p2.float(), t1.float()))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1
            stds.append(F.normalize(h1.detach().float(), dim=1).std(0).mean().item())
            if a.bench and n == a.bench:
                dt = time.time() - t0
                print(f"bench: {dt / n:.3f} s/step -> {dt / n * steps / 60:.1f} min/epoch", flush=True)
                return
        # healthy features: std per dimension of the normalised features near 1/sqrt(d); near 0 = collapse
        hist.append({"epoch": ep + 1, "loss": tot / n, "feature_std": float(np.mean(stds)),
                     "feature_std_if_spread": 1 / math.sqrt(d), "elapsed_min": spent + (time.time() - t0) / 60})
        print(f"epoch {ep + 1}/{a.epochs} loss={tot / n:.4f} feature_std={np.mean(stds):.4f} "
              f"(spread: {1 / math.sqrt(d):.4f})", flush=True)
        if not a.bench:
            out.mkdir(parents=True, exist_ok=True)
            s = {"backbone": backbone.state_dict(), "proj": proj.state_dict(), "opt": opt.state_dict(),
                 "sched": sched.state_dict(), "scaler": scaler.state_dict(), "hist": hist, "epoch": ep + 1,
                 "minutes": spent + (time.time() - t0) / 60, "knn_before": knn_before,
                 "rng": rng.get_state(), "torch_rng": torch.get_rng_state()}
            if pred_head is not None:
                s.update(pred=pred_head.state_dict(), backbone_t=backbone_t.state_dict(), proj_t=proj_t.state_dict())
            torch.save(s, out / "ckpt.tmp"); (out / "ckpt.tmp").replace(ckpt)
            if a.deadline and time.time() > a.deadline and ep + 1 < a.epochs:
                print("deadline reached, checkpoint saved", flush=True)
                raise SystemExit(3)

    knn = knn_check(backbone, X, y, tr, te, dev)
    minutes = spent + (time.time() - t0) / 60
    print(f"DONE {name}: kNN acc={knn['test_acc']:.4f} macroF1={knn['test_macro_f1']:.4f} "
          f"(before: {knn_before['test_acc']:.4f} / {knn_before['test_macro_f1']:.4f}) in {minutes:.1f} min", flush=True)
    torch.save(backbone.state_dict(), out / "backbone.pt")
    args = vars(a) | {"approach": "sslpre"}
    json.dump({"name": name, "args": args, **knn, "knn_before": knn_before, "history": hist, "minutes": minutes,
               "note": "test_* = kNN (k=20) on the frozen self-supervised features, not a trained classifier"},
              open(out / "result.json", "w"), indent=1)
    ckpt.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
