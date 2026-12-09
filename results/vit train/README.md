# ViT results (AST and DeiT)

`vit_runs.csv` has one row per finished run: AST and DeiT × mel, linear and pitch × folds 0–4, 30 runs in all. The
pitch runs of folds 2–4 were trained on 8 Dec 2026, with the same code and settings as folds 0–1 (`denli-vit`
d266cd9, pitch resized to 224 × 224, batch 32, 15 epochs).

All runs use the supervised setting with all labels. The scores come from each run's `result.json`. The
recording-level scores are computed from `test_prob.npy`, as the mean of a recording's segment probabilities.

Every run's `test_idx.npy` was checked against the Kaggle package's `folds.csv`, and all runs are on the right fold
(`fold_dogru`). Columns:

| Column | Meaning |
|---|---|
| `veri` | input |
| `seg_f1`, `seg_acc` | segment macro-F1 and accuracy |
| `kayit_f1`, `kayit_acc` | recording macro-F1 and accuracy |
| `son_egitim_kaybi` | training loss at the last epoch |
| `dk` | minutes per run on one T4 |

`per_recording.csv` and `per_recording_predictions.csv` are the same 30 runs scored per whole recording by
`src/per_recording.py` (Furkan's script, run unchanged on the ViT run folders), so their columns are the same as the
CNN files in `results/cnn train/`:

- `per_recording.csv`: one row per run. Segment scores (`seg_*`), recording scores with the soft vote
  (`rec_soft_*`, the mean class probability; this is `kayit_f1` / `kayit_acc` above) and with the majority vote
  (`rec_vote_*`).
- `per_recording_predictions.csv`: one row per run and test recording: true makam, both votes, number of segments,
  segments right, and the soft vote's confidence.

The full run folders (result.json, history.json, test_idx/test_pred/test_prob.npy) are in the Kaggle dataset
`makam-vit-results`. The local copy of all 30 is `archive (9).zip` in this folder. It is not in git: `*.zip` under
`results/` is ignored.

5-fold means, segment / recording macro-F1:

| Model | Mel | Linear | Pitch |
|---|---|---|---|
| AST | 0.45 / 0.53 | 0.36 / 0.39 | 0.61 / 0.76 |
| DeiT | 0.46 / 0.53 | 0.38 / 0.42 | 0.63 / 0.78 |

For comparison, ResNet-18 and EfficientNet-B0 on pitch reach 0.66 / 0.80 and 0.65 / 0.80 on the same folds.
