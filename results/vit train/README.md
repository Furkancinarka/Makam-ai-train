# ViT results (AST and DeiT)

`vit_runs.csv` has one row per finished run, 24 runs in all:

- mel and linear: AST and DeiT, folds 0–4.
- pitch: AST and DeiT, folds 0–1.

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

`per_recording.csv` and `per_recording_predictions.csv` are the same 24 runs scored per whole recording by
`src/per_recording.py` (Furkan's script, run unchanged on the ViT run folders), so their columns are the same as the
CNN files in `results/cnn train/`:

- `per_recording.csv`: one row per run. Segment scores (`seg_*`), recording scores with the soft vote
  (`rec_soft_*`, the mean class probability; this is `kayit_f1` / `kayit_acc` above) and with the majority vote
  (`rec_vote_*`).
- `per_recording_predictions.csv`: one row per run and test recording: true makam, both votes, number of segments,
  segments right, and the soft vote's confidence.

The full run folders (result.json, history.json, test_idx/test_pred/test_prob.npy) are in the Kaggle dataset
`makam-vit-results`. A local copy is `vit_histogram_sonuclar.zip` in this folder. It is not in git: `*.zip` under
`results/` is ignored.

Fold 0–1 means, segment / recording macro-F1:

| Model | Mel | Linear | Pitch |
|---|---|---|---|
| AST | 0.45 / 0.53 | 0.36 / 0.39 | 0.61 / 0.76 |
| DeiT | 0.45 / 0.53 | 0.39 / 0.44 | 0.64 / 0.78 |
