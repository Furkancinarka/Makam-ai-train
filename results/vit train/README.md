# ViT results (AST and DeiT)

`vit_runs.csv` has one row per finished run, 60 runs in all:

- **All labels (`sup`):** AST and DeiT × mel, linear and pitch × folds 0–4, 30 runs. The pitch runs of folds 2–4
  were trained on 8 Dec 2026, with the same code and settings as folds 0–1 (`denli-vit` d266cd9, pitch resized to
  224 × 224, batch 32, 15 epochs).
- **20% labels, on pitch (9–11 Dec 2026):** AST and DeiT × `sup20`, `semi` and `semirec` × folds 0–4, 30 runs.
  - Same code as Furkan's semi-supervised CNN runs (`furkan` 66e5296) and the same settings: threshold 0.95, 3
    warm-up epochs, 3-epoch ramp, EMA teacher 0.999; `semirec` 0.9 per recording.
  - The labelled 20% of the training recordings are the same as in the CNN runs (`pick_labeled`, seed 0 + fold).

The scores come from each run's `result.json`. The recording-level scores are computed from `test_prob.npy`, as the
mean of a recording's segment probabilities.

Every run's `test_idx.npy` was checked against the Kaggle package's `folds.csv`, and all runs are on the right fold
(`fold_dogru`). Columns:

| Column | Meaning |
|---|---|
| `veri` | input |
| `yaklasim` | `sup` all labels, `sup20` 20% labels, `semi` 20% labels + pseudo-labels per segment, `semirec` the same with one pseudo-label per unlabelled recording |
| `seg_f1`, `seg_acc` | segment macro-F1 and accuracy |
| `kayit_f1`, `kayit_acc` | recording macro-F1 and accuracy |
| `son_egitim_kaybi` | training loss at the last epoch |
| `dk` | minutes per run on one T4 |

`per_recording.csv` and `per_recording_predictions.csv` are the same 60 runs scored per whole recording by
`src/per_recording.py` (Furkan's script, run unchanged on the ViT run folders), so their columns are the same as the
CNN files in `results/cnn train/`:

- `per_recording.csv`: one row per run. Segment scores (`seg_*`), recording scores with the soft vote
  (`rec_soft_*`, the mean class probability; this is `kayit_f1` / `kayit_acc` above) and with the majority vote
  (`rec_vote_*`).
- `per_recording_predictions.csv`: one row per run and test recording: true makam, both votes, number of segments,
  segments right, and the soft vote's confidence.

`pseudo_labels.csv` holds the self-made labels of the `semi` and `semirec` runs, per epoch, in the same columns as Furkan's
`session4_pseudo_labels.csv`:

- `pseudo_mask_rate`: the share of unlabelled segments in a batch that got a label.
- `pseudo_precision`: how many of those labels were right. It is checked against the true labels afterwards and
  never used in training.
- `pseudo_rec_used`, `pseudo_rec_precision` (`semirec` only): the share of unlabelled training recordings
  that got a label, and how many of those were right.

The full run folders (result.json, history.json, test_idx/test_pred/test_prob.npy) are in the Kaggle dataset
`makam-vit-results`. The local copy is `archive (11).zip` in this folder (all 60 runs). It is not in git: `*.zip`
under `results/` is ignored.

## All labels, 5-fold means

Segment / recording macro-F1:

| Model | Mel | Linear | Pitch |
|---|---|---|---|
| AST | 0.45 / 0.53 | 0.36 / 0.39 | 0.61 / 0.76 |
| DeiT | 0.46 / 0.53 | 0.38 / 0.42 | 0.63 / 0.78 |

For comparison, ResNet-18 and EfficientNet-B0 on pitch reach 0.66 / 0.80 and 0.65 / 0.80 on the same folds.

## 20% labels on pitch, 5-fold means

Segment / recording macro-F1. The CNN rows are Furkan's runs on the same folds and the same labelled recordings.

| Model | `sup20` | `semi` | `semirec` | `semi` − `sup20` | `sup` (all labels) |
|---|---|---|---|---|---|
| AST | 0.44 / 0.56 | 0.47 / 0.59 | 0.45 / 0.55 | +0.03 / +0.02 | 0.61 / 0.76 |
| DeiT | 0.50 / 0.62 | 0.53 / 0.64 | 0.51 / 0.61 | +0.03 / +0.02 | 0.63 / 0.78 |
| ResNet-18 | 0.52 / 0.66 | 0.52 / 0.63 | 0.52 / 0.62 | 0.00 / −0.02 | 0.66 / 0.80 |
| EfficientNet-B0 | 0.51 / 0.65 | 0.51 / 0.62 | 0.52 / 0.62 | 0.00 / −0.03 | 0.65 / 0.80 |
| Custom CNN | 0.48 / 0.58 | 0.49 / 0.59 | 0.48 / 0.56 | +0.02 / +0.02 | 0.61 / 0.75 |

**Pseudo-labelling helps the ViTs, unlike the pretrained CNNs.**
- **Per segment:** `semi` beats `sup20` in all 5 folds for both ViTs, by 2.5 to 3.7 points.
- **Per recording:** `semi` is ahead in 5 of 5 folds for AST and 4 of 5 for DeiT (fold 0: −1.3).
- **Pretrained CNNs:** `semi` is level with `sup20` per segment and 2–3 points below it per recording.
- **Size of the gain:** per recording it closes only about 12% of the gap to training with all labels, and DeiT
  with `semi` (0.64) is still below ResNet-18 with `sup20` (0.66).
- **The pseudo-labels themselves** are about as good as the CNNs'. In the last epoch 68–73% of the unlabelled
  segments get a label, and 74–77% of those labels are right; the CNNs label 58–65% and get 77–80% right.
- **`semirec` (one pseudo-label per recording) does not help, for the ViTs as for the CNNs.**
  - It is 1–2 points above `sup20` per segment but 1–2 points below it per recording (AST 0.55 against 0.56,
    DeiT 0.61 against 0.62).
  - By the last epoch it labels only 21–26% of the unlabelled recordings, 89–91% of them correctly (CNNs: 27–30%,
    86–87%).
