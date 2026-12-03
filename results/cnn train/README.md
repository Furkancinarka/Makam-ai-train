# Results

`session1_kaggle.csv` — first Kaggle session (22 Nov 2026), copied from the notebook log because the session's
files could not be downloaded. Scores are on the test fold after the last epoch (15). Per-segment predictions and
model weights of these runs were not kept; the supervised runs are cheap to redo.

Unfinished when the session stopped: `efficientnet_b0_mel_sup_fold4` (F1 0.41 at epoch 10) and
`custom_mel_semi_fold1` (old method). `semi_v1` = the first, broken semi-supervised method; kept for the report.

`session2_kaggle.csv` — second Kaggle session (23 Nov 2026), also copied from the notebook log. The first five rows
are the semi-supervised check (mel, fold 0). The rows marked `grid, session 2` are the grid runs finished in folds 0
and 1 (all labels and 20% labels, mel / linear / pitch). Mel runs that were already in session 1 were rerun; their
session-1 score is given in the note. Not finished when the log was copied: the custom CNN on linear and pitch,
fold 1. Precision and recall are in each run's `result.json` on Kaggle, not in the log, so they are not in this file.
