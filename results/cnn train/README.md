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

`session3_kaggle.csv` — third Kaggle session (2–3 Dec 2026), run with *Save & Run All*: the complete supervised grid,
3 models × mel / linear / pitch × all labels (`sup`) / 20% labels (`sup20`) × 5 folds = 90 runs, all trained in this
one session (the fold 0–1 runs of session 2 were redone, so all 90 come from the same code). This is the notebook's
`runs/results_log.csv`, copied from the version log; `finished` is the time the run ended (Kaggle clock, UTC). It
has accuracy, macro F1, macro precision and macro recall. Each run's folder in the version output also has the
confusion matrix, the training history, the predictions and the class probabilities per test segment
(`test_prob.npy`).

`per_recording.csv` and `per_recording_predictions.csv` — results per whole recording for the 90 runs of the third
session, made on 3 Dec by `src/per_recording.py` from that session's `results.zip` (the saved per-segment
predictions and class probabilities). `per_recording.csv` has one row per run: segment-level scores (`seg_*`, the
same as in `session3_kaggle.csv`), recording-level scores with the soft vote (`rec_soft_*`, mean class probability)
and with the majority vote (`rec_vote_*`). `per_recording_predictions.csv` has one row per run and test recording:
true makam, both votes, number of segments, segments right, and the soft vote's confidence.

`session4_kaggle.csv` — fourth Kaggle session (3 Dec 2026), the two semi-supervised methods on pitch, all 5 folds:
3 models × `semi` (one self-made label per segment, threshold 0.95) / `semirec` (one self-made label per whole
recording, threshold 0.9) × 5 folds = 30 runs, with the same 20% labelled recordings as `sup20`. This is the
notebook's `runs/results_log.csv`, same columns as `session3_kaggle.csv`. Their results per recording were added on
3 Dec to `per_recording.csv` (now 120 runs) and `per_recording_predictions.csv`; the 90 runs that were already there
did not change.

`session4_pseudo_labels.csv` — the self-made labels of those 30 runs, per epoch (from each run's `result.json`).
`pseudo_mask_rate`: share of the unlabelled segments in a batch that got a self-made label (always 1 for `semirec`,
which only trains on the recordings it picked); `pseudo_precision`: how many of those labels were right (checked
against the true labels afterwards, never used in training); `pseudo_rec_used` / `pseudo_rec_precision` (`semirec`
only): share of the unlabelled training recordings that got a label, and how many of those were right.

`app_clip_test.csv` — test of the prototype app (3 Dec): 60 random recordings of test fold 0, fold-0
EfficientNet-B0 on pitch, each whole and cut to 60-second clips (first, middle, last 60 s). Per row:
- `app`: whether the app's answer was right;
- `tonic_err`: the tonic error in cents against the recording's own tonic;
- `true_tonic`: whether the answer with the recording's own tonic was right;
- `search`, `search_tonic_err`: the same with a tonic search over 8 candidate pitch classes, choosing the one
  the model is most sure about (did not help).

See `app/README.md`.

`app_tonic_search.csv` — the app's tonic search (4 Dec), from the stored CREPE output. Every recording of test
fold 1 (where the settings were chosen) and fold 0 (check), with that fold's EfficientNet-B0 on pitch and makam
templates from the other folds. Each recording is scored whole, and cut (without its first and last 30-second
segment). Per row, whether the answer was right:
- `end`: with the tonic from the last ~4 s, as in training;
- `templates`: with the template search alone;
- `auto`: with the app's default;
- `true_tonic`: with the recording's own tonic.

`end_tonic_template_gap` is how much worse the end tonic matches the templates than the best tonic; `auto` uses the
end tonic when this is at most 0.02.

`app_tonic_clips.csv` — the same three methods through the app from the original mp3s (4 Dec). 60 recordings of
fold 0, each whole and as 60-second clips (first, middle, last 60 s), with the fold-0 model; all three methods on the
same CREPE output. Per method: right or not, makam in the top 3, tonic error in cents.

`session5_kaggle.csv` — fifth Kaggle session (16–17 Dec 2026), self-supervised pretraining on pitch (finding 14):
- `sslpre` rows: ResNet-18 and EfficientNet-B0, pretrained without labels (VICReg, 30 epochs), 5 folds. Their `test_*` columns are a kNN check on the frozen features, not a trained classifier.
- `ssl_sup` / `ssl_sup20` rows: the same models fine-tuned from those weights like `sup` / `sup20`.

Copied from the notebook log. Their results per recording are in `per_recording.csv` (now 140 runs; copied from the log). `per_recording_predictions.csv` does not have them, because the per-recording predictions file of that session was not downloaded.
