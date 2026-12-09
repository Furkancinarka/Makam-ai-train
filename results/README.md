# Results

| Folder | Contents |
|---|---|
| `cnn train/` | Furkan's CNN runs: a copy of `results/` on the `furkan` branch as of 66e5296 (4 Dec 2026). Its README describes each file. |
| `vit train/` | AST and DeiT runs, with the per-recording scores. |
| `histogram train/` | Classical models on the pitch histograms. |

The files below put all three model families in one place. Every run uses the same segments and the same Kaggle
folds (`folds.csv` of the data package).

## `tum_sonuclar.csv`

One row per model × input × approach. Columns:

| Column | Meaning |
|---|---|
| `aile` | model family: CNN, ViT, Klasik (classical models on pitch histograms) |
| `girdi` | input: Mel, Lineer, Pitch 2B (160 × 30 image), or a histogram (PCD, PD, PCD+PD, PCD×3 dilim) |
| `yaklasim` | `sup` all labels; `sup20` 20% of the training recordings labelled; `semi` and `semirec` the two semi-supervised methods on the same 20% (see `cnn train/README.md`) |
| `etiket_orani` | share of labelled training recordings (%100 or %20) |
| `n_fold` | number of folds the model has run on |
| `seg_f1_5fold`, `seg_f1_std` | segment macro-F1, mean and standard deviation over the 5 folds |
| `kayit_f1_5fold`, `kayit_f1_std`, `kayit_acc_5fold` | the same per recording (soft vote: mean of the segments' class probabilities) |
| `seg_f1_fold01`, `kayit_f1_fold01` | mean of folds 0 and 1, for comparison with the early fold 0–1 numbers |

Every model has run on all 5 folds (the ViT pitch runs since 8 Dec 2026). The 5-fold columns stay empty for any
model that has not, in case one is added later.

For the classical models the scores here are means of the per-fold scores. `histogram train/sonuclar.csv` pools
the 5 folds instead, so its numbers can differ slightly.

## `tum_kosular_fold_bazinda.csv`

The same, one row per run and fold: `seg_f1`, `seg_acc`, `kayit_f1`, `kayit_acc`.

## `sinif_kayit_f1.csv`

Recording-level F1 per makam for a few models, all over 5 folds: ResNet-18, EfficientNet-B0, DeiT and AST on
pitch, CatBoost on PCD+PD, and the custom CNN on mel. Rows are sorted by the ResNet-18 column, hardest makam first.

## `kanal_analizi.csv`

The channel bias, for every supervised run with all labels.

- 194 of the 2,705 recordings come from one YouTube channel ("Nota Eşliğinde Karaoke/İcrâ"), and so do 116 of the
  120 nihavent recordings.
- 32 pieces have two or more videos on that channel (66 recordings). For 25 of them the videos fall in different
  folds, so the model may have trained on a video of the same piece.

| Column | Meaning |
|---|---|
| `kayit_acc_kanal_disi` | recording accuracy on recordings from other sources |
| `kayit_acc_kanal` | the same on the channel's recordings |
| `kayit_acc_kanal_ciftsiz`, `kayit_acc_kanal_ciftli` | the channel's recordings split into pieces with one video and pieces with several |
| `nihavent_recall`, `ort_recall` | recall of nihavent, and the mean recall over all makams |
| `yanlis_nihavent_kanaldan`, `yanlis_nihavent_kanal_disi` | recordings wrongly predicted as nihavent, from the channel and from other sources |

In short:
- **Spectrogram models.** Models on mel and linear spectrograms are 14–34 points more accurate on the channel's
  recordings than on the others. Their nihavent recall is 0.85–0.90, while their mean recall is 0.40–0.69. They
  partly recognise the channel's sound rather than the makam.
- **Pitch models.** Models on pitch show no such gap.

## Figure

`docs/figures/models_inputs_5fold.png` compares all models and inputs, as 5-fold means of segment and
recording macro-F1.

These tables were built from the `per_recording*.csv` files in `cnn train/` and `vit train/`, and from the
histogram models' class probabilities, which `kod/histogram_modeller.py --katlar kaggle` writes to
`~/makam_veri/histogram_ml/kaggle/` and which are not in git.
