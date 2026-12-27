"""Make the README figures from the result files in "results/cnn train/".

Usage: python src/make_figures.py      -> docs/figures/*.png
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("docs/figures")
RES = Path("results/cnn train")

# palette (reference data-viz palette, light mode); colour follows the model, never its rank
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
MODEL_COLOR = {"custom": "#2a78d6", "resnet18": "#eb6834", "efficientnet_b0": "#1baf7a"}
MODEL_NAME = {"custom": "Custom CNN (from scratch)", "resnet18": "ResNet-18 (pretrained)",
              "efficientnet_b0": "EfficientNet-B0 (pretrained)"}
BASELINE_GRAY = "#b5b3ab"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_mel_by_fold(s1):
    """Supervised mel: every fold as a dot, the mean as a short bar."""
    d = s1[(s1.data == "mel") & (s1.approach == "sup")]
    order = ["custom", "resnet18", "efficientnet_b0"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, m in enumerate(order):
        v = d[d.model == m].test_macro_f1.to_numpy()
        y = len(order) - 1 - i
        ax.scatter(v, np.full(len(v), y), s=60, color=MODEL_COLOR[m], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.plot([v.mean(), v.mean()], [y - 0.28, y + 0.28], color=INK, linewidth=2, zorder=4)
        ax.text(v.max() + 0.012, y, f"mean {v.mean():.2f}  ({len(v)} folds)", va="center", color=INK2, fontsize=9)
    ax.set_yticks(range(len(order)), [MODEL_NAME[m] for m in reversed(order)])
    ax.set_xlim(0.30, 0.70)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Macro F1 on the test fold (dot = one fold, line = mean)")
    ax.set_title("Mel spectrogram, supervised: the from-scratch CNN wins on every fold")
    save(fig, "mel_supervised_by_fold.png")


def fig_linear_size(s1):
    d = s1[(s1.data == "linear") & (s1.note == "linear size test")]
    labels = {"224x224": "Resized to 224 × 224", "512x375": "Stored size 512 × 375"}
    fig, ax = plt.subplots(figsize=(8, 2.4))
    for i, (_, r) in enumerate(d.iterrows()):
        y = 1 - i
        ax.barh(y, r.test_macro_f1, height=0.5, color=MODEL_COLOR["resnet18"])
        ax.text(r.test_macro_f1 + 0.01, y, f"{r.test_macro_f1:.2f}  ({r.minutes:.0f} min)", va="center",
                color=INK2, fontsize=9)
    ax.set_yticks([1, 0], [labels[s] for s in d.input_size])
    ax.set_xlim(0, 0.75)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Macro F1, ResNet-18, linear spectrogram, fold 0")
    ax.set_title("Shrinking the linear spectrogram to 224 × 224 costs 9 points")
    save(fig, "linear_input_size.png")


def fig_label_budget(s1, s2):
    """Fold 0, mel: all labels vs. 20% labels vs. the two semi-supervised methods, per model."""
    def f1(df, model, approach):
        v = df[(df.model == model) & (df.data == "mel") & (df.approach == approach) & (df.fold == 0)]
        return float(v.test_macro_f1.iloc[0]) if len(v) else np.nan

    cats = [("sup", "All labels", s1), ("sup20", "20% labels", s2),
            ("semi_v1", "20% + semi\n(first method)", s1), ("semi_v2", "20% + semi\n(fixed method)", s2)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, m in zip(axes, ["custom", "resnet18"]):
        vals = [f1(src, m, ap) for ap, _, src in cats]
        x = np.arange(len(cats))
        alphas = [1.0, 1.0, 0.45, 0.75]
        for xi, v, al in zip(x, vals, alphas):
            ax.bar(xi, v, width=0.6, color=MODEL_COLOR[m], alpha=al)
            ax.text(xi, v + 0.018, f"{v:.2f}", ha="center", color=INK2, fontsize=9, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.15", facecolor=SURFACE, edgecolor="none"))
        ax.axhline(vals[1], color=INK2, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
        ax.set_xticks(x, [c[1] for c in cats], fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(MODEL_NAME[m])
    axes[0].set_ylabel("Macro F1, mel, fold 0")
    axes[0].set_ylim(0, 0.65)
    fig.suptitle("Fewer labels: semi-supervised beats the 20% baseline (dashed) only for the custom CNN",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "label_budget_semi.png")


def fig_pseudo_labels(logs):
    """Two panels, one measure each (no dual axis)."""
    d = logs[logs.pseudo_used.notna()]
    series = [("resnet18", "semi_v1", "ResNet-18, first method", (0, (4, 3))),
              ("resnet18", "semi_v2", "ResNet-18, fixed method", "-"),
              ("custom", "semi_v2", "Custom CNN, fixed method", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for model, meth, label, ls in series:
        s = d[(d.model == model) & (d.method == meth)]
        for ax, col in zip(axes, ["pseudo_used", "pseudo_correct"]):
            ax.plot(s.epoch, s[col] * 100, color=MODEL_COLOR[model], linestyle=ls, label=label)
            ax.scatter(s.epoch.iloc[-1], s[col].iloc[-1] * 100, s=30, color=MODEL_COLOR[model], zorder=3)
    axes[0].set_title("Unlabelled segments the model labels itself")
    axes[0].set_ylabel("% of unlabelled segments")
    axes[1].set_title("…and how many of those labels are right")
    axes[1].set_ylabel("% correct")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 100)
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Semi-supervised, mel, fold 0: more self-made labels, fewer of them correct",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "pseudo_label_drift.png")


def fig_overfitting(logs):
    d = logs[logs.method == "sup"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for m in ["custom", "resnet18", "efficientnet_b0"]:
        s = d[d.model == m]
        axes[0].plot(s.epoch, s.train_loss, color=MODEL_COLOR[m], label=MODEL_NAME[m])
        t = s[s.test_f1.notna()]
        axes[1].plot(t.epoch, t.test_f1, color=MODEL_COLOR[m], marker="o", markersize=7,
                     markeredgecolor=SURFACE, markeredgewidth=2)
        axes[1].text(15.4, t.test_f1.iloc[-1], f"{t.test_f1.iloc[-1]:.2f}", va="center", color=INK2, fontsize=9)
    axes[0].set_title("Training loss (lower = fits the training data better)")
    axes[0].set_ylabel("Loss")
    axes[1].set_title("Test score on unseen recordings")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_ylim(0.2, 0.65)
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[0].legend(fontsize=8.5)
    fig.suptitle("Mel, fold 0: the pretrained models memorise the training data, the custom CNN generalises better",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "overfitting.png")


BASELINES = [("Mel, logistic regression (Denli)", 0.25, False),
             ("Linear, logistic regression (Denli)", 0.30, False),
             ("Pitch histogram PD, kNN (Denli)", 0.46, False),
             ("Pitch histogram PCD, kNN (Denli)", 0.50, False)]


def fig_baselines(s1):
    d = s1[(s1.data == "mel") & (s1.approach == "sup") & (s1.model == "custom")]
    rows = BASELINES + [("Mel, custom CNN (mean of 4 folds)", float(d.test_macro_f1.mean()), True),
                        ("Linear, ResNet-18 (fold 0)", 0.5656, True),
                        ("Pitch, ResNet-18 (mean of folds 0–1)", 0.6667, True)]
    baseline_bars(rows, "baselines_vs_cnn.png")


def fig_baselines_5fold(s3):
    """Same comparison, CNN bars = mean of all 5 folds of the complete grid (session 3)."""
    def f1(model, data):
        return float(s3[(s3.model == model) & (s3.data == data) & (s3.approach == "sup")].test_macro_f1.mean())
    rows = BASELINES + [("Mel, custom CNN (5 folds)", f1("custom", "mel"), True),
                        ("Linear, ResNet-18 (5 folds)", f1("resnet18", "linear"), True),
                        ("Pitch, ResNet-18 (5 folds)", f1("resnet18", "pitch"), True)]
    baseline_bars(rows, "baselines_vs_cnn_5fold.png")


def baseline_bars(rows, name):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, (lab, v, cnn) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, v, height=0.55, color=MODEL_COLOR["custom"] if cnn else BASELINE_GRAY)
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", color=INK2, fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=9)
    ax.set_xlim(0, 0.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Macro F1 per 30-second segment (5-fold, recording-grouped)")
    ax.set_title("CNNs (blue) vs. Denli's simple baselines (gray)")
    save(fig, name)


def fig_inputs(s, folds=(0, 1), name="inputs_compared.png",
               heading="Folds 0–1: pitch is the best input; the from-scratch CNN wins only on mel"):
    """Grid: mel vs. linear vs. pitch, per model, all labels and 20% labels. Dot = one fold."""
    g = s[s.approach.isin(["sup", "sup20"])]
    g = g[g.fold.isin(folds)]
    inputs, models = ["mel", "linear", "pitch"], ["custom", "resnet18", "efficientnet_b0"]
    in_name = {"mel": "Mel", "linear": "Linear", "pitch": "Pitch"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, ap, title in zip(axes, ["sup", "sup20"], ["All labels", "20% of the labels"]):
        for i, d in enumerate(inputs):
            for j, m in enumerate(models):
                v = g[(g.data == d) & (g.model == m) & (g.approach == ap)].test_macro_f1.to_numpy()
                if not len(v):
                    continue
                x = i + (j - 1) * 0.26
                ax.bar(x, v.mean(), width=0.24, color=MODEL_COLOR[m], label=MODEL_NAME[m] if i == 0 else None)
                ax.scatter(np.full(len(v), x), v, s=14, color=INK, zorder=3)
                ax.text(x, v.max() + 0.015, f"{v.mean():.2f}", ha="center", color=INK2, fontsize=8)
        ax.set_xticks(range(len(inputs)), [in_name[d] for d in inputs])
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0].set_ylabel("Macro F1 (bar = mean, dot = one fold)")
    axes[0].set_ylim(0, 0.75)
    axes[1].legend(loc="upper left", fontsize=8.5)
    fig.suptitle(heading, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, name)


def fig_per_recording(r):
    """5 folds: macro F1 per whole recording (soft vote, bar) vs. per 30-second segment (dash)."""
    inputs, models = ["mel", "linear", "pitch"], ["custom", "resnet18", "efficientnet_b0"]
    in_name = {"mel": "Mel", "linear": "Linear", "pitch": "Pitch"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, ap, title in zip(axes, ["sup", "sup20"], ["All labels", "20% of the labels"]):
        for i, d in enumerate(inputs):
            for j, m in enumerate(models):
                g = r[(r.data == d) & (r.model == m) & (r.approach == ap)]
                x = i + (j - 1) * 0.26
                rec, seg = g.rec_soft_macro_f1.mean(), g.seg_macro_f1.mean()
                ax.bar(x, rec, width=0.24, color=MODEL_COLOR[m], label=MODEL_NAME[m] if i == 0 else None)
                ax.plot([x - 0.1, x + 0.1], [seg, seg], color=INK, lw=2, solid_capstyle="butt",
                        label="Per 30-second segment" if (i == 0 and j == 0) else None)
                ax.text(x, rec + 0.015, f"{rec:.2f}", ha="center", color=INK2, fontsize=8)
        ax.set_xticks(range(len(inputs)), [in_name[d] for d in inputs])
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0].set_ylabel("Macro F1 per recording (mean of 5 folds)")
    axes[0].set_ylim(0, 0.9)
    axes[1].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Per whole recording: with all labels 7–15 points above the per-segment score (black dash)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "per_recording.png")


def fig_semi_5fold(r):
    """Pitch, 5 folds: change from the 20%-labels model (same fold) for the two semi-supervised methods.
    Left per 30-second segment, right per whole recording (soft vote). Dot = one fold, bar = mean."""
    p = r[r.data == "pitch"]
    models = ["custom", "resnet18", "efficientnet_b0"]
    meth = [("semi", "self-made label per segment"), ("semirec", "self-made label per recording")]
    rows = [(m, ap, lab) for m in models for ap, lab in meth]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, col, title in zip(axes, ["seg_macro_f1", "rec_soft_macro_f1"],
                              ["Per 30-second segment", "Per whole recording"]):
        piv = p.pivot_table(index=["model", "fold"], columns="approach", values=col)
        for i, (m, ap, _) in enumerate(rows):
            d = (piv.loc[m, ap] - piv.loc[m, "sup20"]).to_numpy() * 100
            y = len(rows) - 1 - i
            ax.barh(y, d.mean(), height=0.5, color=MODEL_COLOR[m], alpha=1.0 if ap == "semirec" else 0.55)
            ax.scatter(d, np.full(len(d), y), s=14, color=INK, zorder=3)
            ax.text(8.4, y, f"{d.mean():+.1f}", va="center", ha="right", color=INK2, fontsize=8.5)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_xlim(-11, 8.6)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        ax.set_xlabel("Macro F1 points vs. 20% labels only")
    axes[0].set_yticks(range(len(rows)), [f"{MODEL_NAME[m].split(' (')[0]}, {lab}" for m, _, lab in reversed(rows)],
                       fontsize=8.5)
    full = {}
    for col in ("seg_macro_f1", "rec_soft_macro_f1"):
        piv = p.pivot_table(index=["model", "fold"], columns="approach", values=col)
        g = ((piv["sup"] - piv["sup20"]) * 100).groupby("model").mean()
        lo, hi = f"{g.min():+.0f}", f"{g.max():+.0f}"
        full[col] = lo if lo == hi else f"{lo} to {hi}"
    fig.suptitle("Pitch, 5 folds: semi-supervised learning does not beat training on the 20% labels alone",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.text(0.01, -0.03, "Bar = mean of 5 folds, dot = one fold, number = mean; same folds and same labelled "
             f"recordings in every run. For comparison, all labels instead of 20%: {full['seg_macro_f1']} per "
             f"segment, {full['rec_soft_macro_f1']} per recording.", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    save(fig, "semi_pitch_5fold.png")


def fig_ssl_5fold(r):
    """Pitch, 5 folds: self-supervised start (ssl_sup / ssl_sup20) minus ImageNet start (sup / sup20), same fold and
    same labelled recordings. Left per 30-second segment, right per whole recording (soft vote)."""
    p = r[r.data == "pitch"]
    rows = [(m, ap, lab) for m in ["resnet18", "efficientnet_b0"]
            for ap, lab in (("sup", "all labels"), ("sup20", "20% of the labels"))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, col, title in zip(axes, ["seg_macro_f1", "rec_soft_macro_f1"],
                              ["Per 30-second segment", "Per whole recording"]):
        piv = p.pivot_table(index=["model", "fold"], columns="approach", values=col)
        for i, (m, ap, _) in enumerate(rows):
            d = (piv.loc[m, "ssl_" + ap] - piv.loc[m, ap]).to_numpy() * 100
            y = len(rows) - 1 - i
            ax.barh(y, d.mean(), height=0.5, color=MODEL_COLOR[m], alpha=1.0 if ap == "sup" else 0.55)
            ax.scatter(d, np.full(len(d), y), s=14, color=INK, zorder=3)
            ax.text(2.6, y, f"{d.mean():+.1f}", va="center", ha="right", color=INK2, fontsize=8.5)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_xlim(-14, 3)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        ax.set_xlabel("Macro F1 points vs. the ImageNet start")
    axes[0].set_yticks(range(len(rows)), [f"{MODEL_NAME[m].split(' (')[0]}, {lab}" for m, _, lab in reversed(rows)],
                       fontsize=8.5)
    fig.suptitle("Pitch, 5 folds: starting from self-supervised weights is worse than starting from ImageNet",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.text(0.01, -0.03, "Bar = mean of 5 folds, dot = one fold, number = mean. Same folds, same labelled recordings "
             "and same fine-tuning as the grid; only the starting weights differ.", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    save(fig, "ssl_pitch_5fold.png")


def fig_confusion_recordings(pr, run_prefix="resnet18_pitch_sup_fold"):
    """Confusion matrix per recording (soft vote), all 5 test folds together, rows = true makam, in %."""
    from matplotlib.colors import LinearSegmentedColormap
    b = pr[pr.name.str.startswith(run_prefix)]
    names = sorted(b.true.unique())
    cm = pd.crosstab(b.true, b.pred_soft).reindex(index=names, columns=names, fill_value=0).to_numpy()
    pct = cm / cm.sum(1, keepdims=True) * 100
    # one-hue sequential ramp (reference palette, blue), 0 % = the chart surface
    cmap = LinearSegmentedColormap.from_list("seq", [SURFACE, "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    im = ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
    for i in range(len(names)):
        for j in range(len(names)):
            v = pct[i, j]
            if i == j or v >= 8:      # selective labels: the diagonal and the larger confusions only
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v >= 55 else INK)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(names)), names, fontsize=8.5)
    ax.set_xlabel("Predicted makam")
    ax.set_ylabel("True makam")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("% of the true makam's recordings", color=INK2)
    cb.outline.set_visible(False)
    acc = np.trace(cm) / cm.sum()
    ax.set_title(f"ResNet-18 on pitch, per recording, all 5 test folds ({cm.sum()} recordings, "
                 f"accuracy {acc:.2f})")
    save(fig, "confusion_recordings_pitch.png")


if __name__ == "__main__":
    s1 = pd.read_csv(RES / "session1_kaggle.csv")
    s2 = pd.read_csv(RES / "session2_kaggle.csv")
    s3 = pd.read_csv(RES / "session3_kaggle.csv")   # the complete grid, all 5 folds
    logs = pd.read_csv(RES / "epoch_logs.csv")
    fig_mel_by_fold(s1)
    fig_linear_size(s1)
    fig_label_budget(s1, s2)
    fig_pseudo_labels(logs)
    fig_overfitting(logs)
    fig_baselines(s1)
    fig_inputs(s2)
    fig_inputs(s3, folds=(0, 1, 2, 3, 4), name="grid_5fold.png",
               heading="All 5 folds: pitch is the best input; the from-scratch CNN wins only on mel")
    fig_baselines_5fold(s3)
    if (RES / "per_recording.csv").exists():
        r = pd.read_csv(RES / "per_recording.csv")
        fig_per_recording(r)
        if r.approach.isin(["semi", "semirec"]).any():
            fig_semi_5fold(r)
        if r.approach.isin(["ssl_sup", "ssl_sup20"]).any():
            fig_ssl_5fold(r)
        fig_confusion_recordings(pd.read_csv(RES / "per_recording_predictions.csv"))
