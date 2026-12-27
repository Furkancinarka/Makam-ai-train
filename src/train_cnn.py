"""CNN and ViT experiments: supervised and semi-supervised makam classification, one fold per run.

Methods: resnet50 (pretrained), efficientnet_b0 (pretrained), custom (trained from scratch);
         ViTs: ast (AST, ImageNet -> AudioSet) and deit (DeiT-B distilled 384, ImageNet). AST was initialised
         from these DeiT weights, so ast vs. deit isolates the effect of AudioSet pretraining. Both use
         non-overlapping 16x16 patches on the stored-size input (time padded to whole patches).
Data types (3): mel, linear, pitch  (224x224 images from features/cache/<type>.npy).
                pitch3 (added 3 Dec): the pitch image over 3 octaves around the tonic, one octave per channel
                (N, 3, 160, 30); the CNNs take the 3 channels directly (no channel replication).
Approaches (2): sup   = all training labels.
                semi  = only --label-frac of the training RECORDINGS keep labels, the rest is
                        unlabeled; FixMatch-style pseudo-labelling (confident weak-view
                        predictions supervise the strongly augmented view).
                semirec = semi, but each unlabelled RECORDING gets one pseudo-label: the teacher's class
                        probabilities are averaged over all its segments (they share one makam) once per epoch,
                        and only recordings above --rec-threshold are used, all their segments with that label.
                ssl_sup / ssl_sup20 (added 17 Dec) = sup / sup20, but the network starts from the
                        self-supervised weights of src/ssl_pretrain.py (<ssl-dir>/<model>_<data>_sslpre_fold<k>/
                        backbone.pt, trained without labels on the training folds) instead of ImageNet.
Folds (5): splits/folds.csv (recording-level, shared with the ViT experiments).

Example:
    python src/train_cnn.py --model resnet50 --data mel --approach semi --fold 0
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import f1_score

CACHE = Path("features/cache")


# ---------------------------------------------------------------- models
class CustomCNN(nn.Module):
    """Small VGG-style CNN trained from scratch (~2.4M parameters), 1-channel input (3 for pitch3)."""

    def __init__(self, n_cls, widths=(32, 64, 128, 256, 256), in_ch=1):
        super().__init__()
        layers, c = [], in_ch
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(True),
                       nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c, n_cls))

    def forward(self, x):
        return self.head(self.features(x))


VIT = ("ast", "deit")
SEMI = ("semi", "semirec")
SSL = ("ssl_sup", "ssl_sup20")      # fine-tuning from self-supervised weights (src/ssl_pretrain.py)
AST_CKPT = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEIT_CKPT = "deit_base_distilled_patch16_384.fb_in1k"


def build_ast(n_cls, hw, pretrained):
    """AST for an (H, W) = (freq, time) input with non-overlapping 16x16 patches.

    The AudioSet checkpoint uses overlapping patches (stride 10) on 128 x 1024 inputs. Its position embeddings
    are resampled to the new patch grid; all other weights carry over (the patch kernel is still 16x16)."""
    from transformers import ASTConfig, ASTForAudioClassification
    cfg = ASTConfig.from_pretrained(AST_CKPT, num_mel_bins=hw[0], max_length=hw[1], frequency_stride=16,
                                    time_stride=16, num_labels=n_cls)
    m = ASTForAudioClassification(cfg)
    if pretrained:
        from timm.layers import resample_abs_pos_embed
        src = ASTForAudioClassification.from_pretrained(AST_CKPT)
        old_grid = src.audio_spectrogram_transformer.embeddings.get_shape(src.config)       # (12, 101)
        new_grid = m.audio_spectrogram_transformer.embeddings.get_shape(cfg)
        sd = {k: v for k, v in src.state_dict().items() if not k.startswith("classifier.dense")}  # new 20-way layer
        k = "audio_spectrogram_transformer.embeddings.position_embeddings"
        sd[k] = resample_abs_pos_embed(sd[k], new_size=new_grid, old_size=old_grid, num_prefix_tokens=2)  # cls + dist
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) == {"classifier.dense.weight", "classifier.dense.bias"}, \
            (missing, unexpected)
        del src
    return m


def build_deit(n_cls, hw, pretrained):
    """DeiT-B distilled (ImageNet) for an (H, W) input; timm resamples the position embeddings itself."""
    import timm
    return timm.create_model(DEIT_CKPT, pretrained=pretrained, num_classes=n_cls, img_size=hw)


class Net(nn.Module):
    """Takes a (B,1,H,W) image in [0,1]; handles normalisation and channel replication.

    in_hw: stored input size, needed by the ViTs (position embeddings depend on it).
    in_stats: (mean, std) of the training inputs in [0,1]; AST normalises to mean 0, std 0.5 as in its pretraining."""

    def __init__(self, name, n_cls, pretrained, img_size, in_hw=None, in_stats=None, in_ch=1):
        super().__init__()
        if in_ch != 1 and name in VIT:
            raise ValueError("multi-channel input (pitch3) is only set up for the CNNs")
        self.name, self.img_size = name, img_size
        self.imagenet = name not in ("custom", "ast")
        self.vit = name in VIT
        if self.vit:
            h, w = (img_size, img_size) if img_size else in_hw
            self.vit_hw = (-(-h // 16) * 16, -(-w // 16) * 16)  # padded up to whole patches, e.g. 375 -> 384
        if name == "ast":  # only AST gets these buffers, so older CNN checkpoints still load
            self.register_buffer("in_mean", torch.tensor(float(in_stats[0])))
            self.register_buffer("in_std", torch.tensor(float(in_stats[1])))
        if name == "deit":
            m = build_deit(n_cls, self.vit_hw, pretrained)
        elif name == "ast":
            m = build_ast(n_cls, self.vit_hw, pretrained)
        elif name == "resnet50":
            m = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
            m.fc = nn.Linear(m.fc.in_features, n_cls)
        elif name == "resnet18":
            m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            m.fc = nn.Linear(m.fc.in_features, n_cls)
        elif name == "efficientnet_b0":
            m = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
            m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_cls)
        elif name == "custom":
            m = CustomCNN(n_cls, in_ch=in_ch)
        else:
            raise ValueError(name)
        self.net = m
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        if self.img_size and (x.shape[-2], x.shape[-1]) != (self.img_size, self.img_size):  # 0 = keep stored size
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        if self.vit:  # pad with 0 (= -80 dB, silence) at the high-frequency / late end
            x = F.pad(x, (0, self.vit_hw[1] - x.shape[-1], 0, self.vit_hw[0] - x.shape[-2]))
        if self.name == "ast":  # AST takes (B, time, freq)
            x = (x - self.in_mean) / (2 * self.in_std)
            return self.net(input_values=x[:, 0].transpose(1, 2)).logits
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std if self.imagenet else (x - 0.5) / 0.25
        return self.net(x)


# ---------------------------------------------------------------- augmentation (on GPU)
def roll_time(x):
    """Random circular time shift per sample (weak augmentation)."""
    B, _, H, W = x.shape
    shift = torch.randint(0, W, (B,), device=x.device)
    idx = (torch.arange(W, device=x.device)[None] + shift[:, None]) % W
    return x.gather(3, idx[:, None, None, :].expand(-1, x.shape[1], H, -1))


def spec_mask(x, n_f=2, max_f=None, n_t=2, max_t=None):
    """SpecAugment-style frequency / time masks (strong augmentation); sizes scale with the image."""
    B, _, H, W = x.shape
    max_f = max_f or max(1, int(0.11 * H))
    max_t = max_t or max(1, int(0.14 * W))
    fill = x.mean((1, 2, 3), keepdim=True)
    for n, mx, L, dim in ((n_f, max_f, H, 2), (n_t, max_t, W, 3)):
        for _ in range(n):
            w = torch.randint(0, mx + 1, (B,), device=x.device)
            s = (torch.rand(B, device=x.device) * (L - w)).long()
            ar = torch.arange(L, device=x.device)[None]
            m = (ar >= s[:, None]) & (ar < (s + w)[:, None])
            m = m[:, None, :, None] if dim == 2 else m[:, None, None, :]
            x = torch.where(m, fill, x)
    return x


weak = roll_time


def strong(x):
    return spec_mask(roll_time(x))


# ---------------------------------------------------------------- data
def load_data(data, fold, data_dir=CACHE, folds_csv="splits/folds.csv"):
    """X is float16 [0,1] (features/cache) or uint8 [0,255] (the Kaggle package)."""
    data_dir = Path(data_dir)
    X = torch.from_numpy(np.load(data_dir / f"{data}.npy"))
    y = np.load(data_dir / "labels.npy")
    import csv
    rows = list(csv.DictReader(open(folds_csv, encoding="utf-8")))
    fold_of = np.array([int(r["fold"]) for r in rows])
    rec = np.array([f"{r['makam']}/{r['recording']}" for r in rows])
    tr, te = np.where(fold_of != fold)[0], np.where(fold_of == fold)[0]
    return X, torch.from_numpy(y), tr, te, rec


def pick_labeled(tr, y, rec, frac, seed):
    """Keep labels for `frac` of the training recordings of every makam (at least 1)."""
    rng = np.random.RandomState(seed)
    keep = set()
    for c in np.unique(y[tr]):
        recs = np.unique(rec[tr][y[tr] == c])
        n = max(1, int(round(frac * len(recs))))
        keep |= set(rng.choice(recs, n, replace=False))
    return np.array([i for i in tr if rec[i] in keep])


def batch(X, idx, dev):
    x = X[idx].to(dev, non_blocking=True).float()
    x = x.unsqueeze(1) if x.dim() == 3 else x          # (B,H,W) -> (B,1,H,W); pitch3 is already (B,3,H,W)
    return x / 255.0 if X.dtype == torch.uint8 else x


def input_stats(X, idx, seed, n=1000):
    """Mean and std of the inputs in [0,1] over up to n training segments (AST normalises with them)."""
    sub = np.random.RandomState(seed).choice(idx, min(n, len(idx)), replace=False)
    s = s2 = cnt = 0.0
    for i in range(0, len(sub), 100):
        x = batch(X, sub[i:i + 100], "cpu").double()
        s, s2, cnt = s + float(x.sum()), s2 + float((x * x).sum()), cnt + x.numel()
    m = s / cnt
    return m, math.sqrt(max(s2 / cnt - m * m, 1e-12))


@torch.no_grad()
def recording_pseudo_labels(teacher, X, unl, rec, y, rec_prior, dev, threshold, bs=256):
    """semirec: one pseudo-label per unlabelled recording, from the teacher's average over its segments.

    Distribution alignment at recording level: the average prediction over all unlabelled recordings is scaled to
    the makam shares of the labelled recordings, so a few makams cannot take over. Returns the segments of the
    recordings whose vote reaches the threshold, their pseudo-labels, and (for the log only) how many recordings
    were used and how many of their pseudo-labels are right (y is never used for training)."""
    teacher.eval()
    probs = []
    for i in range(0, len(unl), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            probs.append(F.softmax(teacher(batch(X, unl[i:i + bs], dev)).float(), 1).cpu())
    P = torch.cat(probs).double().numpy()
    keys, inv = np.unique(rec[unl], return_inverse=True)
    R = np.zeros((len(keys), P.shape[1]))
    np.add.at(R, inv, P)
    R /= np.bincount(inv)[:, None]
    R *= rec_prior / np.maximum(R.mean(0), 1e-8)
    R /= R.sum(1, keepdims=True)
    conf, pl = R.max(1), R.argmax(1)
    ok = conf >= threshold
    true_rec = np.zeros(len(keys), dtype=np.int64)
    true_rec[inv] = y[unl]
    keep = ok[inv]
    info = {"pseudo_rec_used": float(ok.mean()),
            "pseudo_rec_precision": float((pl[ok] == true_rec[ok]).mean()) if ok.any() else float("nan")}
    return unl[keep], pl[inv][keep], info


@torch.no_grad()
def evaluate(model, X, y, idx, dev, bs=128):
    """Predicted classes, accuracy, macro F1 and the class probabilities (float16, for per-recording results)."""
    model.eval()
    probs = []
    for i in range(0, len(idx), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            probs.append(F.softmax(model(batch(X, idx[i:i + bs], dev)).float(), 1).cpu())
    prob = torch.cat(probs).numpy()
    p = prob.argmax(1)
    t = y[idx].numpy()
    return p, float((p == t).mean()), float(f1_score(t, p, average="macro")), prob.astype(np.float16)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["resnet50", "resnet18", "efficientnet_b0", "custom", *VIT])
    ap.add_argument("--data", required=True, choices=["mel", "linear", "pitch", "pitch3"])
    ap.add_argument("--approach", required=True, choices=["sup", "sup20", *SEMI, *SSL],
                    help="sup = all labels; sup20 = only the --label-frac labelled part (baseline for semi); "
                         "semi = labelled part + pseudo-labels on the rest, per segment; "
                         "semirec = the same, with one pseudo-label per unlabelled recording (vote of its segments)")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None,
                    help="default 3e-4 pretrained CNN, 5e-5 ViT (ast, deit), 1e-3 custom")
    ap.add_argument("--img-size", type=int, default=224, help="0 = train at the stored size, no resize")
    ap.add_argument("--accum", type=int, default=1, help="split each batch into N pieces to save GPU memory")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--label-frac", type=float, default=0.2, help="semi: fraction of recordings labeled")
    ap.add_argument("--threshold", type=float, default=0.95, help="semi: pseudo-label confidence")
    ap.add_argument("--warmup", type=int, default=3, help="semi: epochs of labeled-only training")
    ap.add_argument("--ramp", type=int, default=3, help="semi: epochs over which pseudo-label weight grows 0 -> 1")
    ap.add_argument("--ema", type=float, default=0.999, help="semi: teacher = moving average of the student")
    ap.add_argument("--rec-threshold", type=float, default=0.9,
                    help="semirec: a recording is pseudo-labelled when its averaged confidence reaches this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ssl-dir", default=None, help="ssl_sup / ssl_sup20: folder with the *_sslpre_fold* runs "
                                                    "(default: --out)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--bench", type=int, default=0, help="time N steps and exit")
    ap.add_argument("--data-dir", default=str(CACHE), help="folder with <type>.npy and labels.npy")
    ap.add_argument("--folds", default="splits/folds.csv")
    ap.add_argument("--deadline", type=float, default=0,
                    help="unix time; after the epoch that passes it, checkpoint and exit with code 3")
    a = ap.parse_args()

    name = f"{a.model}_{a.data}_{a.approach}_fold{a.fold}"
    out = Path(a.out) / name
    if (out / "result.json").exists() and not a.bench:
        print("already done:", name)
        return
    torch.manual_seed(a.seed + a.fold)
    np.random.seed(a.seed + a.fold)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # cpu only for quick tests
    torch.backends.cudnn.benchmark = True

    X, y, tr, te, rec = load_data(a.data, a.fold, a.data_dir, a.folds)
    n_cls = int(y.max()) + 1
    pretrained = a.model != "custom" and not a.no_pretrained
    stats = input_stats(X, tr, a.seed + a.fold) if a.model == "ast" else None  # training folds only
    model = Net(a.model, n_cls, pretrained, a.img_size, in_hw=tuple(X.shape[-2:]), in_stats=stats,
                in_ch=1 if X.dim() == 3 else X.shape[1])
    if a.approach in SSL:              # start from the self-supervised backbone, new classification layer
        src = Path(a.ssl_dir or a.out) / f"{a.model}_{a.data}_sslpre_fold{a.fold}" / "backbone.pt"
        if not src.exists():
            raise SystemExit(f"{src} not found: run src/ssl_pretrain.py for this model, input and fold first")
        missing, unexpected = model.load_state_dict(torch.load(src, map_location="cpu", weights_only=True),
                                                    strict=False)
        assert not unexpected and missing and all(k.startswith(("net.fc.", "net.classifier.", "net.head."))
                                                  for k in missing), (missing, unexpected)
        print(f"self-supervised weights loaded from {src} (new layer: {', '.join(missing)})", flush=True)
    model = model.to(dev).to(memory_format=torch.channels_last)
    lr = a.lr or (1e-3 if a.model == "custom" else 5e-5 if a.model in VIT else 3e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler()

    labeled = tr if a.approach in ("sup", "ssl_sup") else pick_labeled(tr, y.numpy(), rec, a.label_frac, a.seed + a.fold)
    # semi (v2): pseudo-labels come from a slowly moving average of the network (EMA "teacher"), which is
    # steadier than the network itself; distribution alignment keeps a few classes from taking over.
    teacher, prior, run_mean = None, None, None
    y_np = y.numpy()
    unl_rec = np.setdiff1d(tr, labeled)            # semirec: segments of the unlabelled training recordings
    lab_recs = np.unique(rec[labeled])
    rec_prior = np.bincount(y_np[[np.where(rec == r)[0][0] for r in lab_recs]], minlength=n_cls) / len(lab_recs) \
        if a.approach == "semirec" else None       # makam shares of the labelled recordings
    if a.approach in SEMI:
        import copy
        teacher = copy.deepcopy(model).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if a.approach == "semi":
            prior = torch.bincount(y[labeled], minlength=n_cls).float().to(dev)
            prior /= prior.sum()
            run_mean = prior.clone()
        if not a.bench:
            out.mkdir(parents=True, exist_ok=True)
            if a.approach == "semi":
                (out / "semi_v2.txt").write_text("semi-supervised v2: EMA teacher, threshold 0.95, warm-up + ramp, "
                                                 "distribution alignment")
            else:
                (out / "semi_v3.txt").write_text(f"semi-supervised v3 (semirec): EMA teacher, one pseudo-label per "
                                                 f"recording (vote of its segments), threshold {a.rec_threshold}, "
                                                 f"warm-up + ramp, distribution alignment per recording")
    steps_per_epoch = len(tr) // a.batch
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.1)
    print(f"{name}: train={len(tr)} labeled={len(labeled)} test={len(te)} "
          f"params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M pretrained={pretrained}", flush=True)

    hist, step, start_ep, spent = [], 0, 0, 0.0
    ckpt = out / "ckpt.pt"
    if ckpt.exists() and not a.bench:  # resume an interrupted run from its last finished epoch
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"])
        hist, start_ep, spent = s["hist"], s["epoch"], s["minutes"]
        if teacher is not None:
            teacher.load_state_dict(s["teacher"])
            run_mean = s["run_mean"].to(dev) if s["run_mean"] is not None else None
        print(f"resuming {name} from epoch {start_ep}", flush=True)
    t0 = time.time() - spent * 60
    for ep in range(start_ep, a.epochs):
        model.train()
        semi = a.approach in SEMI and ep >= a.warmup
        if teacher is not None and ep == a.warmup:  # teacher starts from the warmed-up network, not from scratch
            teacher.load_state_dict(model.state_dict())
        rec_pl, rec_info = None, {}
        if semi and a.approach == "semirec":       # pseudo-labels per recording, renewed at every epoch
            sel, sel_pl, rec_info = recording_pseudo_labels(teacher, X, unl_rec, rec, y_np, rec_prior, dev,
                                                            a.rec_threshold)
            rec_pl = (sel, torch.from_numpy(sel_pl))
            semi = len(sel) > 0                     # no confident recording yet: labelled-only epoch
        lab_perm = np.random.permutation(len(labeled))
        unl_perm = np.random.permutation(len(rec_pl[0]) if rec_pl is not None and semi else len(tr))
        loss_sum = mask_sum = pl_correct = 0.0
        lam = 0.0
        for s in range(steps_per_epoch):
            if semi:  # weight of the pseudo-label loss grows linearly over --ramp epochs after the warm-up
                lam = min(1.0, (ep - a.warmup + (s + 1) / steps_per_epoch) / max(a.ramp, 1))
            li_all = labeled[lab_perm[(s * a.batch + np.arange(a.batch)) % len(labeled)]]
            pl_all = None
            if semi and rec_pl is not None:        # semirec: cycle through the pseudo-labelled segments
                pos = unl_perm[(s * a.batch + np.arange(a.batch)) % len(unl_perm)]
                ui_all, pl_all = rec_pl[0][pos], rec_pl[1][pos]
            else:
                ui_all = tr[unl_perm[s * a.batch:(s + 1) * a.batch]] if semi else None
            opt.zero_grad(set_to_none=True)
            # --accum k splits the batch into k pieces: same effective batch, less GPU memory
            for c in range(a.accum):
                li = li_all[c::a.accum]
                xl, yl = batch(X, li, dev), y[li].to(dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    if not semi:
                        loss = F.cross_entropy(model(strong(xl)), yl)
                    else:
                        ui = ui_all[c::a.accum]
                        xu = batch(X, ui, dev)
                        if pl_all is not None:  # semirec: label of the recording, every chosen segment counts
                            pl = pl_all[c::a.accum].to(dev)
                            m = torch.ones(len(ui), device=dev)
                        else:
                            with torch.no_grad():  # teacher labels the lightly changed copy
                                q = F.softmax(teacher(weak(xu)).float(), 1)
                                run_mean.mul_(0.999).add_(q.mean(0), alpha=0.001)
                                q = q * (prior / run_mean)          # distribution alignment
                                q = q / q.sum(1, keepdim=True)
                            conf, pl = q.max(1)
                            m = (conf >= a.threshold).float()
                        logits = model(torch.cat([strong(xl), strong(xu)]))
                        ll, ls = logits.split([len(xl), len(xu)])
                        loss = F.cross_entropy(ll, yl) + lam * (F.cross_entropy(ls, pl, reduction="none") * m).mean()
                        mask_sum += float(m.mean()) / a.accum
                        pl_correct += float(((pl.cpu() == y[ui]) & (m.cpu() > 0)).sum()) / max(float(m.sum()), 1.0) / a.accum
                scaler.scale(loss / a.accum).backward()
                loss_sum += loss.item() / a.accum
            scaler.step(opt)
            scaler.update()
            sched.step()
            if teacher is not None:  # teacher follows the student slowly
                with torch.no_grad():
                    for pt_, ps in zip(teacher.parameters(), model.parameters()):
                        pt_.mul_(a.ema).add_(ps.detach(), alpha=1 - a.ema)
                    for bt, bs in zip(teacher.buffers(), model.buffers()):
                        bt.copy_(bs)
            step += 1
            if a.bench and step == 5:
                torch.cuda.synchronize(); tb = time.time()
            if a.bench and step == 5 + a.bench:
                torch.cuda.synchronize()
                dt = (time.time() - tb) / a.bench
                print(f"BENCH {name} semi={semi}: {dt * 1000:.0f} ms/step, "
                      f"est epoch {dt * steps_per_epoch / 60:.1f} min, "
                      f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
                return
        h = {"epoch": ep + 1, "loss": loss_sum / steps_per_epoch, "elapsed_min": (time.time() - t0) / 60}
        if semi:
            h["pseudo_mask_rate"] = mask_sum / steps_per_epoch
            h["pseudo_precision"] = pl_correct / steps_per_epoch
            h["pseudo_weight"] = lam
        h.update(rec_info)
        final_model = teacher if teacher is not None else model  # semi: the teacher is the result
        if (ep + 1) % 5 == 0 or ep + 1 == a.epochs:
            _, h["test_acc"], h["test_f1"], _ = evaluate(final_model, X, y, te, dev)
        hist.append(h)
        print(json.dumps(h), flush=True)
        if not a.bench:  # write progress after every epoch so nothing is lost on a cut-off
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "hist": hist, "epoch": ep + 1,
                        "teacher": teacher.state_dict() if teacher is not None else None, "run_mean": run_mean,
                        "minutes": (time.time() - t0) / 60}, out / "ckpt.tmp")
            (out / "ckpt.tmp").replace(ckpt)
            (out / "history.json").write_text(json.dumps(hist))
            if a.deadline and time.time() > a.deadline and ep + 1 < a.epochs:
                print(f"DEADLINE reached after epoch {ep + 1}; run is checkpointed", flush=True)
                raise SystemExit(3)

    final_model = teacher if teacher is not None else model
    pred, acc, f1, prob = evaluate(final_model, X, y, te, dev)  # last epoch, no test-based selection
    cm = np.zeros((n_cls, n_cls), dtype=int)
    np.add.at(cm, (y[te].numpy(), pred), 1)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "test_idx.npy", te)
    np.save(out / "test_pred.npy", pred)
    np.save(out / "test_prob.npy", prob)  # (n_test, n_cls) float16, rows in test_idx order
    torch.save(final_model.state_dict(), out / "model.pt")
    from sklearn.metrics import precision_score, recall_score
    t_true = y[te].numpy()
    json.dump({"name": name, "args": vars(a), "test_acc": acc, "test_macro_f1": f1,
               "test_macro_precision": float(precision_score(t_true, pred, average="macro", zero_division=0)),
               "test_macro_recall": float(recall_score(t_true, pred, average="macro", zero_division=0)),
               "confusion_matrix": cm.tolist(), "history": hist, "minutes": (time.time() - t0) / 60,
               "lr": lr, "params_m": sum(p.numel() for p in model.parameters()) / 1e6, "input_stats": stats,
               "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"},
              open(out / "result.json", "w"), indent=1)
    ckpt.unlink(missing_ok=True)
    print(f"DONE {name}: acc={acc:.4f} macroF1={f1:.4f} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
