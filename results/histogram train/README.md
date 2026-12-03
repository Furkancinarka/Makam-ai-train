# Classical models on pitch histograms

Logistic regression, kNN (k=15), Random Forest, XGBoost, CatBoost and SVM (RBF) on the whole-segment pitch histograms.
Script: `kod/histogram_modeller.py`, run on 2–3 December 2026 with `--katlar kaggle`.

**Folds and data are the same as in the CNN/ViT runs.** The folds are the Kaggle package's `folds.csv`. They differ
from the `fold` column of `segmentler.csv`, which the first baselines in `kod/makam_veri.py` used; the segment order
and the labels are the same. Rows with an input code ending in `_kaggle` use the package's `pcd.npy`, `pd.npy` and
`pitch.npy`, which hold the same data the CNN and ViT models saw. The rows `pcd` and `pcd_pd` use the local CREPE run
(`~/makam_veri/perde_ozet.npz`). The two pitch extractions correlate at a median of 0.96 and give the same scores
within 1 point.

Inputs (`temsil_kod`):

| Code | Input | Features |
|---|---|---|
| `pcd`, `pcd_kaggle` | pitch-class distribution, 1 octave, 7.5-cent bins, relative to the tonic | 160 |
| `pd_kaggle` | pitch distribution, 3 octaves | 480 |
| `pcd_pd`, `pcd_pd_kaggle` | both concatenated | 640 |
| `pcd_3dilim_kaggle` | PCD of each 10 s third of the segment, from `pitch.npy` | 480 |

Protocol: fixed hyperparameters, no search. The number of trees for XGBoost and CatBoost is chosen by early stopping
on a validation split taken from the training folds (grouped by YouTube ID). The model is then refit on all training
folds. The test fold is never used for a choice.

Files:

- `sonuclar.csv`: one row per input × model. Columns:
  - Segment and recording accuracy and macro-F1, pooled over the 5 folds.
  - `segment_f1_fold01`: mean of folds 0 and 1, the folds that every CNN/ViT run has.
  - `segment_f1_katlar`: the per-fold segment F1.
  - Run time in minutes and the tree counts.

  A recording's prediction is the mean of its segments' class probabilities.
- `sinif_f1.csv`: segment and recording F1 per makam, for every input × model.

Best result: CatBoost on `pcd_pd_kaggle`, segment macro-F1 0.579 and recording 0.729 (pooled). For comparison,
ResNet-18 on the 2D pitch input scores 0.667 on folds 0–1.
