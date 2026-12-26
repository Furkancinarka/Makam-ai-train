# CNN experiments: lab notebook

Recognising the **makam** of Turkish music recordings with deep learning.
YTÜ Computer Engineering graduation project (BLM9000), Ahmet Furkan Çınarka and Muhammed Denli,
advisor Dr. Ahmet Elbir.

This is Ahmet Furkan Çınarka's record of the **CNN half** of the experiments; it was the README of the `furkan` branch.
For the whole project see the [main README](../README.md). Data preparation uses Muhammed Denli's pipeline
(`kod/makam_veri.py`). When the branches were merged, the CNN result files moved from `results/` to
`results/cnn train/`; the findings log at the end still shows the old paths.

## Status (3 December 2026, CNN grid, results per recording and semi-supervised on pitch done)

| Step | State |
|---|---|
| Audio converted to 16 kHz FLAC, cut into segments, 5 folds | done |
| Mel, linear and pitch (CREPE) exported for Kaggle | done |
| Linear size test (224 × 224 vs. stored size) | done: stored size wins |
| Semi-supervised: first method | failed (see findings), kept in `results/` for the report |
| Semi-supervised: fixed method, checked on fold 0 | slightly better than its baseline for the custom CNN only; not in the grid |
| CNN grid on Kaggle: 3 models × 3 inputs × (all labels, 20% labels) × 5 folds = 90 runs | **done** (third session, 2–3 Dec, all 90 runs in one go, 10.3 hours on two T4 GPUs) |
| Saving results permanently from Kaggle | done: the notebook writes `results_log.csv` and `summary.csv`, prints both in the log, and keeps them in the version's output; copy in `results/cnn train/session3_kaggle.csv` |
| Results per whole recording | **done** for all 90 runs (finding 12, `results/cnn train/per_recording.csv`) |
| Semi-supervised on pitch: 2 methods × 3 models × 5 folds = 30 runs | **done** (fourth session, 3 Dec, 3.7 hours on two T4 GPUs): no gain over 20% labels alone (finding 13, `results/cnn train/session4_kaggle.csv`) |
| Prototype app: upload or record a recording, get the 3 most likely makams | **first version** (3 Dec, `app/`, runs locally; see *How to run*, step 5) |
| App: tonic for audio that does not end on the karar | **done** (4 Dec): found by matching makam templates; clips cut mid-piece right about twice as often (*Next steps*, item 10) |
| 3-octave pitch input (`pitch3`), against the confusion of close makams | set up (3 Dec), to be run on Kaggle (*Next steps*, item 9) |
| Self-supervised pretraining of ResNet-18 and EfficientNet-B0 on pitch (lightly), then fine-tuning | **done** (fifth Kaggle session, 16–17 Dec, 30 runs, 4.3 hours): worse than the ImageNet start in every fold (finding 14, `results/cnn train/session5_kaggle.csv`) |
| Robustness analysis | later |

## Current outlook

![Per recording vs. per segment](figures/per_recording.png)

![Semi-supervised on pitch vs. 20% labels, all 5 folds](figures/semi_pitch_5fold.png)

In short, with all 5 folds of the grid and of the semi-supervised runs on pitch finished:

- **Per whole recording, the best models name the right makam for 4 out of 5 recordings:** macro F1 0.80
  (accuracy 0.80) for ResNet-18 and EfficientNet-B0 on pitch, against 0.68 for the best simple baseline (kNN on the
  tonic-aligned pitch histogram, per recording). Per 30-second segment the same models reach 0.66 and 0.65.
- **Pitch is the best input, for every model**, per segment and per recording. Chance with 20 makams is 0.05.
- **Which model wins depends on the input:** the custom CNN trained from scratch is best on mel (0.69 per
  recording); ResNet-18 is best on linear (0.64); on pitch ResNet-18 and EfficientNet-B0 are tied per recording.
- **The mistakes are musically close makams** (beyati and uşşak, suzinak and hicazkar, mahur and rast), and **the
  model knows when it is unsure:** above 0.9 average confidence it is right 99% of the time, below 0.3 only 23%.
- **Pitch suffers least from having fewer labels:** with 20% of the labels, 0.66 per recording (ResNet-18).
- **Semi-supervised learning does not help, on pitch either:** adding the 80% unlabelled training recordings with
  self-made labels leaves the per-segment score within about half a point of the 20%-label models on average, and
  lowers the per-recording score by 1–3 points. The gain seen on folds 0–1 did not hold on folds 2–4 (finding 13).
- **Still open:** how well the models do on recordings from other sources, and how many artists appear in both
  training and test folds.

All numbers are on recordings the model never saw during training, but from the same collection. How well this
carries over to recordings from other sources is not tested yet.

## The data

- **2,705 recordings** in **20 makams**, downloaded from YouTube. The audio is not in this repository.
- Each recording is converted to 16 kHz mono and silence at the edges is trimmed.
- Each recording gives **up to 10 segments of 30 seconds**, spread evenly through the recording. The last
  segment always ends at the end of the recording, where the final note (karar) is.
  Capping at 10 stops long recordings from dominating a makam. Total: **18,429 segments**.
- **5 folds, by recording.** All segments of a recording are in the same fold, so the model is never tested
  on a recording it has already heard. Segments per fold: 3,700 / 3,644 / 3,745 / 3,659 / 3,681.

| Makam | Recordings | Segments |
|---|---|---|
| beyati | 185 | 1,270 |
| acemkürdi | 180 | 1,208 |
| uşşak | 167 | 1,114 |
| mahur | 161 | 1,065 |
| hüseyni | 147 | 1,052 |
| suzinak | 154 | 1,005 |
| segah | 131 | 959 |
| karcığar | 145 | 951 |
| hicazkar | 148 | 930 |
| kürdilihicazkar | 125 | 878 |
| acemaşiran | 124 | 863 |
| neva | 124 | 862 |
| hüzzam | 118 | 836 |
| nihavent | 120 | 836 |
| saba | 114 | 834 |
| hicaz | 122 | 832 |
| muhayyer | 124 | 790 |
| rast | 117 | 766 |
| buselik | 115 | 738 |
| ferahnak | 84 | 640 |

## The three inputs

| Input | What it shows | Shape per segment |
|---|---|---|
| **Mel spectrogram** | loudness over time in 128 frequency bands (20 Hz–8 kHz), spaced like human hearing | 128 × 375 |
| **Linear spectrogram** | loudness over time with evenly spaced frequencies, 0–4 kHz | 512 × 375 |
| **Pitch** | which notes are played, measured from the recording's tonic, for each 1-second window | 160 × 30 |

Each column is 80 ms. All three are stored as 8-bit images (0–255). Mel and linear are trained at their
stored size (128 × 375 and 512 × 375). Pitch is enlarged to 224 × 224 (it is too small for the networks
otherwise). In the notebook this is `SIZES = ['mel=0', 'linear=0', 'pitch=224']` (0 = stored size).

The pitch input is the most important one for makam. The melody is tracked with **CREPE** (a neural pitch
tracker). The **tonic** (the karar note) is found from the end of each recording, and every note is measured
in cents above it. Two recordings of the same makam in different keys then look the same. The histogram has
160 bins of 7.5 cents (a third of a Holdrian comma) over one octave. The whole-segment histograms (`pcd.npy`,
one octave, and `pd.npy`, three octaves) are exported too.

## The CNN experiments

**3 models × 3 inputs × 2 label settings × 5 folds = 90 runs** (semi-supervised runs come on top once the method
is settled).

- **Models:** ResNet-18 and EfficientNet-B0 (pretrained on ImageNet, fine-tuned), and a small CNN trained from
  scratch (5 convolution blocks, ~2.4 M parameters).
- **All labels (`sup`):** every training segment comes with its makam.
- **20% labels (`sup20`):** only 20% of the training recordings keep their label, the rest is not used. This is the
  baseline that semi-supervised learning has to beat.
- **Semi-supervised (`semi`):** the same 20% labels, plus the other 80% of the training recordings without labels.
  The model labels those itself (*pseudo-labels*) and learns from the guesses it is very sure about.
- **Semi-supervised per recording (`semirec`, added 3 Dec):** the same, but each unlabelled recording gets one
  pseudo-label: the average of the model's guesses over all its segments (they share one makam), used only when that
  average is at least 90% sure. Renewed every epoch. Being tested on pitch (see *Next steps*, item 7).
  *After the run (3 Dec):* no gain over `sup20` on pitch (finding 13).
- **3-octave pitch (`pitch3`, added 3 Dec):** the pitch image keeps the octave instead of folding every note into
  one octave above the tonic: one octave per image channel (below the tonic, first and second octave above), same
  size, 3 × 160 × 30. Summed over the channels it is the `pitch` image. See *Next steps*, item 9.
- **Self-supervised (`sslpre`, then `ssl_sup` / `ssl_sup20`, added 17 Dec):** first the network learns without
  labels from the training folds (`src/ssl_pretrain.py`, VICReg from lightly), then it is trained exactly like
  `sup` / `sup20`, starting from those weights instead of the ImageNet ones. See *Next steps*, item 11.
- **Training:** 15 epochs, AdamW, mixed precision, time shifts and SpecAugment-style masking.
- **Results per run:** accuracy, macro precision, recall and F1, the confusion matrix, and every prediction
  (for later analysis by recording type). `summary.csv` collects all runs; copies are kept in `results/`.
  *Added 3 Dec:* since the third session each run also keeps the class probabilities of every test segment
  (`test_prob.npy`), so results per recording can be computed without retraining.

*Correction:* the 22 November setup (in the *Findings log*) gives the custom CNN as ~1.6 M parameters. That number
came from a wrong comment in the code. Every training log reports 2.4 M, so the model itself never changed.

## Main findings in short (3 December 2026, after the semi-supervised runs on pitch)

A summary of the findings below, after the complete grid (90 runs, 5 folds), the results per recording and the
semi-supervised runs on pitch (30 runs, 5 folds). The numbers in brackets point to the detailed findings. Macro F1;
chance with 20 makams is 0.05.

1. **Pitch is the best input for every model** (10). Per 30-second segment, all labels:

   | Model | Mel | Linear | Pitch |
   |---|---|---|---|
   | Custom CNN (from scratch) | **0.56** | 0.43 | 0.61 |
   | ResNet-18 (pretrained) | 0.43 | **0.55** | **0.66** |
   | EfficientNet-B0 (pretrained) | 0.40 | 0.44 | 0.65 |

   Pitch is also the most stable input (standard deviation over the folds below 1 point) and among the cheapest to
   train (5–9 minutes per run, against 15–35 for linear).
2. **Per whole recording, the best models get 4 out of 5 recordings right** (12): 0.80 on pitch for ResNet-18 and
   EfficientNet-B0, against 0.68 for the best simple baseline (kNN on the tonic-aligned pitch histogram). Combining
   a recording's segments adds 7–15 points over the per-segment score.
3. **Which model wins depends on the input** (8, 10, 12). The small CNN trained from scratch wins on mel, on every
   fold (0.69 per recording); the pretrained models memorise the mel training data (5). ResNet-18 wins on linear
   (0.64 per recording). On pitch, ResNet-18 and EfficientNet-B0 are tied per recording (0.800 vs. 0.799).
4. **Fewer labels hurt a lot, except on pitch** (9, 10, 11). With 20% of the labels, pitch still reaches 0.52 per
   segment and 0.66 per recording (ResNet-18), 79% of its all-label score; mel and linear fall to 0.17–0.29.
5. **The mistakes are between makams that are close in music theory** (12): beyati ↔ uşşak, suzinak → hicazkar,
   mahur ↔ rast, ferahnak → segah, neva and muhayyer → beyati. These pairs share most of their notes and often the
   tonic. Saba is recognised best (97% of its recordings), neva and muhayyer worst (57–60%).
6. **The model knows when it is unsure** (12): when it is more than 90% sure (about a quarter of the recordings) it
   is right 99% of the time; below 30%, only 23%. A prototype can answer "unsure" instead of guessing.
7. **Semi-supervised learning does not pay off** (6, 13). On pitch, all 5 folds, both methods (a self-made label per
   segment, `semi`, or per whole recording, `semirec`) stay within about half a point of the 20%-label models per
   segment (+0.5 and +0.2 on average, ahead in 8 of 15 runs each), and fall 1.1 and 2.9 points below them per
   recording. Only the custom CNN with `semi` gains a little (+1.6 per segment, +1.7 per recording). For comparison,
   all labels instead of 20% add 14–18 points. The models learn from their own wrong guesses (13–23% of the
   self-made labels are wrong).
   *Added 17 Dec:* self-supervised pretraining did not help either (finding 14): starting the two pretrained CNNs
   from self-supervised weights instead of ImageNet ones costs 2.5–4 points per segment and 4–8 per recording, in
   every fold.
8. **Smaller findings:** shrinking the linear spectrogram to 224 × 224 costs about 9 points (2); rerunning a model
   gives the same result within 2.5 points, 0.7 on average (11).

**Not known yet:** how well the models do on recordings from other sources, and how many artists appear in both
training and test folds. All results are on recordings the models never saw during training, but from the same
collection.

## Notes for Muhammed Denli (3 December 2026)

What has been done on the CNN side since your analysis of the remaining work, and what you need for the ViT
comparison and the prototype.

**1. Results per recording are done for all CNN runs.** No need to do them again for the CNNs: all 90 runs of the
grid are scored per whole recording (finding 12, `results/cnn train/per_recording.csv`, one row per run, and
`results/cnn train/per_recording_predictions.csv`, one row per run and test recording). Both the soft vote (average class
probability) and the majority vote are there.

**2. Getting comparable numbers for the ViTs.** `train_cnn.py` on `denli-vit` writes the same files per run
(`test_idx.npy`, `test_pred.npy`, `test_prob.npy`, `result.json`), so `src/per_recording.py` works on the ViT runs
without changes. Give it the run folders or the notebook's `results.zip`, and use your own output folder so the CNN
files in `results/` are not overwritten:

```
python src/per_recording.py --runs path/to/vit/results.zip --data-dir kaggle_dataset_v2 --out results_vit
```

So that CNN and ViT numbers can be put in one table, the CNN runs used:
- the same `folds.csv` (5 folds, grouped by recording) and the same 20% labelled recordings (`pick_labeled`, seed
  0 + fold);
- 15 epochs, batch 32, AdamW with OneCycle, and the score **after the last epoch** (the test fold is never used to
  pick an epoch);
- macro F1 per 30-second segment and per recording (soft vote) as the main measures, plus accuracy, macro precision
  and macro recall;
- input sizes: mel 128 × 375 and linear 512 × 375 at their stored size, pitch resized to 224 × 224.

The CNN numbers to compare against: finding 10 (per segment) and finding 12 (per recording).

**3. The trained CNN models.** Every run saved its weights as `model.pt`. They are not in git (about 2 GB for all
90): they are in the output of the third Kaggle session (`runs/<run name>/model.pt`), and Furkan has a copy of that
output. For the prototype, the pitch models trained with all labels are the useful ones:
`efficientnet_b0_pitch_sup_fold0…4` (15.7 MB each) or `resnet18_pitch_sup_fold0…4` (42.7 MB each); both reach 0.80
macro F1 per recording. Loading one:

```python
import sys, numpy as np, torch
sys.path.insert(0, "src")
from train_cnn import Net, batch
X = torch.from_numpy(np.load("kaggle_dataset_v2/pitch.npy"))           # uint8, (segments, 160, 30)
net = Net("efficientnet_b0", 20, pretrained=False, img_size=224, in_hw=tuple(X.shape[1:]))
net.load_state_dict(torch.load("runs/efficientnet_b0_pitch_sup_fold0/model.pt", map_location="cpu", weights_only=True))
net.eval()
with torch.no_grad():
    prob = torch.softmax(net(batch(X, np.arange(8), "cpu")), 1)       # class order: makams.txt
```

`Net` does the resizing and normalisation itself. Checked on 3 Dec: the fold-0 models of all three CNNs load and,
run on a CPU, give the same prediction as on Kaggle for 98.5–99.8% of the fold-0 test segments (accuracy within
0.13 points; Kaggle computed in half precision). About 15 ms per segment on a CPU, so the model is not the slow part
of an app; the CREPE pitch extraction and tonic detection are. An app has to prepare the audio exactly like
`kod/makam_veri.py` (16 kHz, 30-second segments, CREPE pitch, tonic-aligned 160 × 30 image).

**4. Your earlier points.**
- *Checking the old mel runs by their confusion-matrix sums* is no longer needed: the third session retrained all
  90 grid runs with the same code in one session, so no result from older sessions is used for the 5-fold numbers.
- *Furkan's results after 24 November:* the complete 5-fold grid (findings 10–11) and the results per recording
  (finding 12). The fold 0–1 numbers reported on 23 Nov held: every 5-fold mean is within 3 points of them.
- *Semi-supervised as method work:* a new method that gives one pseudo-label per unlabelled recording (`semirec`)
  is running on pitch now (3 models × 5 folds, together with the per-segment `semi` for comparison). Preliminary,
  folds 0–1 only (5 of 15 `semirec` runs): `semirec` is above the 20%-label baseline in all 5 cases, by 1.7 points
  on average (0.1 to 2.3), while `semi` gains 0.5 on average. The full result goes into the findings when the run
  is finished.
- *Mixup and the pitch window test* are not done yet (*Next steps*, items 4 and 5).

**5. Update, 3 Dec, after the semi-supervised run finished.** The preliminary `semirec` numbers in point 4 (folds
0–1) did not hold over all 5 folds. Per segment both methods are within about half a point of the 20%-label models
on average; per recording they are 1–3 points below them (finding 13). So for a ViT comparison with 20% of the
labels, the CNN number to compare against stays `sup20` (finding 10 per segment, finding 12 per recording). The 30
runs are in `results/cnn train/session4_kaggle.csv`, `results/cnn train/per_recording.csv` and `results/cnn train/session4_pseudo_labels.csv`;
their weights are in the fourth session's output (Furkan has a copy).

## Findings so far

**1. Measuring pitch from the tonic matters most.** With a simple classifier (kNN), the tonic-aligned pitch
histogram scores macro F1 0.68 per recording, against 0.43 for a histogram measured from a fixed pitch (details at
the end of this file).

**2. Shrinking the linear spectrogram to 224 × 224 loses a lot.**

![Linear input size](figures/linear_input_size.png)

ResNet-18, supervised, fold 0. The stored size was ahead at every check (epoch 5: 0.49 vs 0.37 F1, epoch 10: 0.55
vs 0.46). At 224 rows each row covers about 18 Hz, too coarse for the small intervals that separate makams. All
linear runs therefore use the stored size (512 × 375), at about three times the training time.

**3. The CNNs beat the simple baselines** (figure above, under *Current outlook*): 0.56–0.57 per segment, against
0.30 for logistic regression on the same inputs and 0.50 for kNN on the pitch histogram.

**4. Mel results (supervised, stored size 128 × 375), macro F1 on the test fold:**

| Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Time per run |
|---|---|---|---|---|---|---|---|
| Custom CNN (from scratch) | 0.55 | 0.55 | 0.54 | 0.57 | – | **0.56** | 8 min |
| ResNet-18 (pretrained) | 0.43 | 0.43 | 0.40 | 0.45 | 0.44 | 0.43 | 4 min |
| EfficientNet-B0 (pretrained) | 0.38 | 0.41 | 0.37 | 0.40 | – | 0.39 | 9 min |

(– = not finished in the first Kaggle session. Numbers: `results/cnn train/session1_kaggle.csv`.)

What a supervised run does: the network sees the ~14,700 training segments of four folds once per *epoch*, 15
epochs in total, adjusting its weights after every 32 segments to reduce its error (the *loss*). Every 5 epochs it
is tested on the fifth fold, which it never trains on. The reported number is the test score after epoch 15; the
test fold is never used to pick the best epoch.

- **The small CNN trained from scratch beats both pretrained models on every fold, by about 13 points.**
- The folds differ by at most 5 points (ResNet-18: 0.40–0.45), so the averages are stable.
- Rerunning ResNet-18 on fold 0 in the second session gave 0.430 instead of 0.428: the training is reproducible.
- Mel is weaker than linear (ResNet-18 on fold 0: 0.43 vs. 0.57), as in Denli's baselines.

**5. The pretrained models overfit.**

![Overfitting](figures/overfitting.png)

ResNet-18's training loss falls from 2.8 to 0.03: it gets almost every training segment right, while its test score
stops near 0.43. It memorises the training recordings instead of learning what makes a makam. EfficientNet does the
same. The custom CNN ends at a training loss of about 0.5 and does better on new recordings. ImageNet pretraining
(learnt on photos) does not help on these spectrograms as currently trained.

**6. Labels matter a lot; semi-supervised learning only helps a little, and only for the custom CNN.**

![Label budget and semi-supervised](figures/label_budget_semi.png)

Mel, fold 0. With 20% of the labels (`sup20`, dashed line) ResNet-18 falls from 0.43 to 0.17 and the custom CNN
from 0.55 to 0.26. Adding the other 80% of the recordings without labels (semi-supervised):

| Model | 20% labels | + semi, first method | + semi, fixed method |
|---|---|---|---|
| Custom CNN | 0.263 | 0.284 | **0.285** |
| ResNet-18 | **0.170** | 0.150 | 0.157 |

How semi-supervised training works here: the network first trains on the labelled 20% only. Then each unlabelled
segment is shown twice, almost unchanged and heavily altered (shifted in time, parts masked out). If the model is
very sure about the unchanged copy, that guess becomes a *pseudo-label* and the network learns to give the same
answer for the altered copy.

![Pseudo-label drift](figures/pseudo_label_drift.png)

What goes wrong: as training goes on, the model labels more and more of the unlabelled segments itself, while
fewer of those labels are right (*confirmation bias*: it learns from its own mistakes). The first method drifted
from the start (ResNet-18: 43% → 85% used, 56% → 38% correct). The fixed method (a slowly updated "teacher" copy of
the network makes the guesses, a stricter 95% threshold, a longer labelled-only start, and a correction that stops
a few makams from taking over) holds steady for several epochs, then drifts too, more slowly. The custom CNN, which
is less over-confident, keeps its guesses more accurate (up to 81% correct) and ends 2 points above its baseline.

*Correction:* the 22 November findings (kept in the *Findings log* below) said the first method ended "far below" what the same 20% labels
reach alone. Measured, it is about equal (0.15 vs. 0.17); it did not help, but did not do much harm either.

These are single-fold results; a ±2-point difference can be noise. The grid now runs `sup` and `sup20` for all
models and inputs; semi-supervised is left out until it clearly beats `sup20`.

**7. Pitch is the best input, for every model** (added 23 Nov, grid folds 0–1).

![Mel, linear and pitch compared](figures/inputs_compared.png)

Macro F1, all labels, mean of folds 0 and 1:

| Model | Mel | Linear | Pitch | Time per run (mel / linear / pitch) |
|---|---|---|---|---|
| Custom CNN (from scratch) | **0.56** | 0.44 (fold 0 only) | 0.61 (fold 0 only) | 8 / 36 / 8 min |
| ResNet-18 (pretrained) | 0.43 | **0.55** | **0.67** | 4 / 16 / 5 min |
| EfficientNet-B0 (pretrained) | 0.39 | 0.47 | 0.65 | 9 / 33 / 9 min |

- ResNet-18 on pitch scores 0.667 on both folds; the two folds agree within 2.5 points for every model.
- The CNN on pitch is 17 points above the kNN baseline on the pitch histogram (0.50). Both use the same tonic-aligned
  notes. The difference is likely that the histogram only counts how often each note occurs, while the CNN input
  (notes over 30 one-second windows) also keeps the order in which they are played, i.e. the path of the melody.
- Pitch is also cheap: 5–9 minutes per run against 16–37 minutes for linear.
- Numbers: `results/cnn train/session2_kaggle.csv`. The mel runs of folds 0 and 1 were rerun in this session; they agree with
  the first session within 1 point.

**8. Which model is best depends on the input.** The custom CNN trained from scratch wins only on mel. On linear and
pitch, ResNet-18 wins and EfficientNet-B0 is second. On pitch the pretrained models also memorise less than on mel:
ResNet-18's training loss ends at about 0.18 on pitch (fold 0) against 0.03 on mel.

*Correction to finding 5:* "ImageNet pretraining ... does not help on these spectrograms" holds for mel only. On
linear and pitch the pretrained models are ahead.

**9. With 20% of the labels, pitch holds up best.** Macro F1, mean of folds 0 and 1:

| Model | Mel | Linear | Pitch |
|---|---|---|---|
| Custom CNN (from scratch) | 0.28 | 0.22 (fold 0 only) | 0.46 (fold 0 only) |
| ResNet-18 (pretrained) | 0.16 | 0.26 | **0.52** |
| EfficientNet-B0 (pretrained) | 0.16 | 0.19 | 0.50 |

ResNet-18 keeps 78% of its all-label score on pitch (0.52 of 0.67), but only 46% on linear and 38% on mel. With 20%
labels, pitch is still close to the best all-label results on mel and linear (0.55–0.56). This makes pitch the most
promising input for the next semi-supervised attempt.

**10. The complete grid, all 5 folds** (added 3 Dec, third Kaggle session).

![Mel, linear and pitch compared, all 5 folds](figures/grid_5fold.png)

Macro F1, mean ± standard deviation over the 5 folds:

| Model | Mel | Linear | Pitch |
|---|---|---|---|
| **All labels** | | | |
| Custom CNN (from scratch) | **0.564 ± 0.020** | 0.432 ± 0.016 | 0.611 ± 0.009 |
| ResNet-18 (pretrained) | 0.429 ± 0.019 | **0.552 ± 0.020** | **0.657 ± 0.009** |
| EfficientNet-B0 (pretrained) | 0.401 ± 0.018 | 0.442 ± 0.024 | 0.646 ± 0.007 |
| **20% of the labels** | | | |
| Custom CNN (from scratch) | **0.294 ± 0.023** | 0.217 ± 0.013 | 0.475 ± 0.008 |
| ResNet-18 (pretrained) | 0.187 ± 0.017 | **0.263 ± 0.015** | **0.520 ± 0.014** |
| EfficientNet-B0 (pretrained) | 0.168 ± 0.013 | 0.194 ± 0.012 | 0.510 ± 0.009 |

- Accuracy, macro precision and macro recall are each within about 1–2 points of macro F1 in every run, so the
  models do not buy their score by favouring a few makams. All four numbers per run are in
  `results/cnn train/session3_kaggle.csv`.
- **Pitch is also the most stable input:** its folds differ by less than 1 point (standard deviation ≤ 0.009 with
  all labels), against about 2 points for mel and linear.
- **The rankings hold on every fold.** The custom CNN beats both pretrained models on mel in all 5 folds (all labels
  and 20% labels). ResNet-18 beats EfficientNet-B0 on linear and pitch in all 5 folds with all labels (on pitch by
  only about 1 point, but every time). On linear, EfficientNet-B0 and the custom CNN are about equal (0.44 vs. 0.43).
- **Time:** 4–9 minutes per run for mel and pitch, 15 (ResNet-18) to 35 (custom CNN) minutes for linear. The whole
  grid took 20.6 GPU-hours, 10.3 hours on Kaggle's two T4 GPUs.

**11. The fold 0–1 results (findings 7–9) are confirmed.** Findings 7–9 were based on folds 0 and 1 only and are
superseded by the 5-fold table above. No conclusion changes:

- Every 5-fold mean is within 3 points of the fold 0–1 number. The largest changes are ResNet-18 on mel with 20%
  labels (0.16 → 0.19) and EfficientNet-B0 on linear with all labels (0.47 → 0.44); ResNet-18 on pitch moved from
  0.67 to 0.66.
- The 29 runs of folds 0–1 that were trained in both the second and the third session agree within 2.4 points
  (0.7 on average). Since training is seeded the same way, this is the run-to-run noise of GPU training.

*Correction to finding 9:* with all 5 folds, ResNet-18 keeps 79% of its all-label score on pitch (0.520 of 0.657),
48% on linear and 44% on mel (fold 0–1 numbers: 78%, 46%, 38%). The mel number rose because ResNet-18 with 20%
labels on mel averages 0.19 over 5 folds instead of 0.16 on folds 0–1. The conclusion (pitch holds up best) stands.

**12. Results per whole recording** (added 3 Dec, from the saved predictions of all 90 runs, no retraining).

![Per recording vs. per segment](figures/per_recording.png)

A recording has one makam, but the models judge it in 30-second segments (about 7 per recording). Combining the
segments into one answer per recording: the class probabilities of all segments are averaged and the most likely
makam is taken (*soft vote*). Macro F1 per recording, mean ± standard deviation over the 5 folds (about 540 test
recordings per fold):

| Model | Mel | Linear | Pitch |
|---|---|---|---|
| **All labels** | | | |
| Custom CNN (from scratch) | **0.690 ± 0.027** | 0.522 ± 0.025 | 0.752 ± 0.019 |
| ResNet-18 (pretrained) | 0.507 ± 0.021 | **0.636 ± 0.026** | **0.800 ± 0.010** |
| EfficientNet-B0 (pretrained) | 0.479 ± 0.030 | 0.510 ± 0.038 | 0.799 ± 0.011 |
| **20% of the labels** | | | |
| Custom CNN (from scratch) | **0.333 ± 0.037** | 0.231 ± 0.015 | 0.576 ± 0.017 |
| ResNet-18 (pretrained) | 0.199 ± 0.021 | **0.292 ± 0.013** | **0.657 ± 0.019** |
| EfficientNet-B0 (pretrained) | 0.184 ± 0.009 | 0.210 ± 0.019 | 0.652 ± 0.019 |

- **Per recording is 7–15 points higher than per segment** with all labels; the gain is largest on pitch (14–15
  points). Accuracy per recording is within about 1 point of macro F1 (ResNet-18 on pitch: 0.803).
- **The CNNs are well above the simple baseline per recording too:** 0.80 on pitch against 0.68 for kNN on the
  tonic-aligned pitch histogram (finding 1). With only 20% of the labels, pitch still reaches 0.66 per recording.
- **On pitch, ResNet-18 and EfficientNet-B0 are tied per recording** (0.800 vs. 0.799; ResNet-18 is ahead on only 2
  of 5 folds). Per segment ResNet-18 was ahead on every fold by about 1 point (finding 10); that small lead does not
  survive the vote. The custom CNN still beats both pretrained models on mel in all 5 folds.
- **Soft vote vs. majority vote** (the makam predicted for most segments): nearly the same; the soft vote is ahead in
  64 of 90 runs, by 0.4 points on average.

![Confusion matrix per recording, ResNet-18 on pitch](figures/confusion_recordings_pitch.png)

ResNet-18 on pitch, all 5 test folds together (2,705 recordings, each tested once):

- **The confusions are between makams that are close in music theory.** The largest: beyati taken for uşşak (13% of
  beyati recordings) and the reverse (12%), suzinak for hicazkar (14%), rast for mahur (12%) and mahur for rast (9%),
  ferahnak for segah (13%), neva for beyati (11%), and muhayyer for beyati and for hüseyni (10% each). Such pairs share most of their
  notes and often the tonic; they differ mainly in how the melody moves (*seyir*), which a pitch input of 30
  one-second windows only partly shows.
- Per makam (F1): saba 0.97 is recognised best; neva 0.65, muhayyer 0.67 and beyati 0.69 worst.
- **Confidence is meaningful.** The average probability of the chosen makam says how likely the answer is right:
  above 0.9 (24% of the recordings) it is right 99% of the time, 0.7–0.9: 94%, 0.5–0.7: 80%, 0.3–0.5: 54%, below
  0.3: 23%. A prototype can answer "unsure" for low-confidence recordings.
- Recordings with only 1–3 segments (106 recordings) are right 71% of the time, longer ones about 80%.

Numbers: `results/cnn train/per_recording.csv` (one row per run) and `results/cnn train/per_recording_predictions.csv` (one row per run
and test recording), made by `src/per_recording.py` from the third session's `results.zip`.

**13. Semi-supervised learning on pitch, all 5 folds: no gain** (added 3 Dec; fourth Kaggle session, 30 runs,
3.7 hours on two T4 GPUs).

![Semi-supervised on pitch vs. 20% labels, all 5 folds](figures/semi_pitch_5fold.png)

Both methods start from the same 20% labelled recordings as `sup20` in the same fold (about 430 recordings), and add
the other 80% of the training recordings without their labels. The "teacher" (a slowly updated copy of the model)
labels them: `semi` gives each segment its own label when the teacher is at least 95% sure; `semirec` gives a whole
recording one label when the teacher's average over its segments is at least 90% sure. The settings were fixed
before the run (*Next steps*, item 7), not tuned on the test folds. Macro F1, mean ± standard deviation over the 5
folds:

| Model | 20% labels (`sup20`) | + `semi` | + `semirec` | All labels (`sup`) |
|---|---|---|---|---|
| **Per 30-second segment** | | | | |
| Custom CNN (from scratch) | 0.475 ± 0.008 | **0.491 ± 0.016** | 0.477 ± 0.015 | 0.611 ± 0.009 |
| ResNet-18 (pretrained) | **0.520 ± 0.014** | 0.517 ± 0.013 | 0.519 ± 0.020 | 0.657 ± 0.009 |
| EfficientNet-B0 (pretrained) | 0.510 ± 0.009 | 0.512 ± 0.017 | **0.515 ± 0.020** | 0.646 ± 0.007 |
| **Per whole recording (soft vote)** | | | | |
| Custom CNN (from scratch) | 0.576 ± 0.017 | **0.593 ± 0.012** | 0.564 ± 0.024 | 0.752 ± 0.019 |
| ResNet-18 (pretrained) | **0.657 ± 0.019** | 0.634 ± 0.008 | 0.618 ± 0.032 | 0.800 ± 0.010 |
| EfficientNet-B0 (pretrained) | **0.652 ± 0.019** | 0.624 ± 0.031 | 0.616 ± 0.024 | 0.799 ± 0.011 |

(Bold: best of the three 20%-label columns.)

- **Per segment, no clear change.** Compared with `sup20` on the same fold: +0.5 points on average for `semi` and
  +0.2 for `semirec`, each ahead in 8 of 15 runs. The differences per fold go from −2.7 to +3.7 points, about the
  size of the run-to-run noise (up to 2.4 points, finding 11). Only the custom CNN with `semi` is ahead by more than
  a point on average (+1.6, in 4 of 5 folds). Accuracy per segment rises a little more (+0.8 and +1.1 points, ahead
  in 10 of 15 runs each).
- **Per recording, worse.** −1.1 points on average for `semi` (ahead in 6 of 15 runs) and −2.9 for `semirec` (ahead
  in 2 of 15). ResNet-18 and EfficientNet-B0 lose 2–4 points with either method; only the custom CNN with `semi`
  gains (+1.7).
- **Combining the segments helps less after semi-supervised training.** For the pretrained models with 20% labels,
  going from segments to whole recordings adds 13.7–14.2 points; after `semi` 11.3–11.7, after `semirec` 9.9–10.0.
  A likely reason: the self-made labels make the model's mistakes on a recording more alike. With `semirec` every
  segment of a chosen recording gets the same label, right or wrong, so a test recording's segments tend to be
  wrong together and the vote cannot correct them. This fits the numbers but was not tested separately.
- **The gain on folds 0–1 did not hold.** On folds 0–1, `semirec` was ahead of `sup20` in all 6 runs (+1.8 points
  on average); on folds 2–4 it was 0.8 points behind on average. The preliminary number in the notes for Muhammed
  Denli (+1.7, 5 runs) came from folds 0–1.
- **The self-made labels.** By the last epoch, `semirec` labels 27–30% of the unlabelled recordings, 86–87% of them
  correctly; `semi` labels 58–65% of the unlabelled segments, 77–80% correctly (checked against the true labels
  afterwards; never used in training). The model then learns the 13–23% wrong ones as if they were true. Right
  after the labelled-only epochs only a few recordings pass the 90% bar (2.5% at epoch 5), so those few are repeated
  for a whole epoch and a wrong one among them weighs heavily.
- The test scores logged in the middle of training (epochs 5 and 10, 0.15–0.46) are not comparable with the final
  ones; as everywhere in this project, only the score after the last epoch is used.

So with this data, self-training on the model's own guesses does not replace labels: all labels instead of 20% add
14–18 points (per segment and per recording), the semi-supervised methods −4 to +2. Numbers: `results/cnn train/session4_kaggle.csv`
(per segment), the `semi` and `semirec` rows of `results/cnn train/per_recording.csv` (per recording) and
`results/cnn train/session4_pseudo_labels.csv` (self-made labels per epoch).

**14. Self-supervised pretraining on pitch, all 5 folds: worse than the ImageNet start** (added 17 Dec; fifth
Kaggle session, 16–17 Dec, 10 pretraining + 20 fine-tuning runs, 4.3 hours on two T4 GPUs).

![Self-supervised start vs. ImageNet start, pitch, all 5 folds](figures/ssl_pitch_5fold.png)

**Step 1, pretraining.** First, ResNet-18 and EfficientNet-B0 learned from the training-fold segments without any
labels (*Next steps*, item 11):
- method: VICReg from lightly;
- pairs: two segments of the same recording;
- start: the ImageNet weights;
- length: 30 epochs.

**Step 2, fine-tuning.** Then they were trained exactly like `sup` and `sup20` of the grid: same folds, same 20%
labelled recordings, same 15 epochs. The only difference is the starting weights.

Macro F1, mean ± standard deviation over the 5 folds:

| Model, labels | ImageNet start (grid) | Self-supervised start | Difference, per fold |
|---|---|---|---|
| **Per 30-second segment** | | | |
| ResNet-18, all labels | **0.657 ± 0.009** | 0.628 ± 0.016 | −1.9 to −4.4 |
| EfficientNet-B0, all labels | **0.646 ± 0.007** | 0.621 ± 0.006 | −2.0 to −2.9 |
| ResNet-18, 20% labels | **0.520 ± 0.014** | 0.479 ± 0.012 | −1.8 to −6.5 |
| EfficientNet-B0, 20% labels | **0.510 ± 0.009** | 0.483 ± 0.011 | −1.4 to −4.3 |
| **Per whole recording (soft vote)** | | | |
| ResNet-18, all labels | **0.800 ± 0.010** | 0.761 ± 0.021 | −1.7 to −6.8 |
| EfficientNet-B0, all labels | **0.799 ± 0.011** | 0.753 ± 0.017 | −3.1 to −7.5 |
| ResNet-18, 20% labels | **0.657 ± 0.019** | 0.578 ± 0.016 | −5.0 to −12.3 |
| EfficientNet-B0, 20% labels | **0.652 ± 0.019** | 0.581 ± 0.016 | −2.9 to −10.0 |

- **Worse in every fold.** The self-supervised start was behind the ImageNet start in all 20 paired comparisons
  (2 models × 2 label settings × 5 folds), per segment and per recording. On average it lost 2.5–3.0 points per
  segment and 3.8–4.7 per recording with all labels, and 2.7–4.1 and 7.1–7.8 points with 20% of the labels.
- **With 20% labels it is also below the semi-supervised runs** (finding 13): 0.58 per recording vs. 0.62–0.63.
- **The pretraining itself did learn something about makams.** A k-nearest-neighbour classifier on the frozen
  features (training-fold labels → test fold; a check only, not used to choose anything) went for ResNet-18 from
  0.16 macro F1 with ImageNet features to 0.52 ± 0.02 after pretraining. For EfficientNet-B0 it rose only from
  0.13 to 0.27 ± 0.09, and it varied a lot between folds (0.18–0.43). The pretraining loss fell steadily, and the
  features did not collapse.
- **Combining a recording's segments helps less after this pretraining.** Going from segments to whole
  recordings adds 13.7–14.2 points with the ImageNet start and 20% labels, but only 9.8–9.9 with the
  self-supervised start (all labels: 14.3–15.3 vs. 13.2–13.3). It is the same pattern as with `semirec`
  (finding 13).
- **A likely reason**, which fits the numbers but was not tested separately:
  - the pairs teach the network to give the segments of one recording the same features;
  - those features then also hold what is constant within a recording besides the makam, such as the performer,
    the instruments and the recording;
  - the segments of a test recording are then wrong together, and the vote cannot correct them.

  Fine-tuning for 15 epochs with the settings of the grid, which were chosen for the ImageNet start, does not undo
  this. With only about 14,700 training segments, the ImageNet weights are the better starting point here.

So, like the semi-supervised methods (finding 13), self-supervised pretraining on our own unlabelled segments does
not improve the CNNs: the ImageNet start trained with labels stays the best. Numbers: `results/cnn train/session5_kaggle.csv`
(per segment; the `sslpre` rows are the kNN check) and the `ssl_sup` / `ssl_sup20` rows of
`results/cnn train/per_recording.csv` (per recording). The app keeps the ImageNet-start models.

## Next steps

1. **Finish the grid** (all models × mel, linear, pitch × all labels / 20% labels × 5 folds) on Kaggle.
   *Done on 3 December (finding 10).*
2. **Results per recording** (vote over a recording's segments), from the saved predictions, no retraining.
   *Done on 3 December (finding 12).*
3. **Semi-supervised, next try:** vote the pseudo-label over all segments of an unlabelled recording (they share
   one makam, and knowing which segments belong together is not a label), and/or raise the labelled share. Then run
   it for all folds, at least for the custom CNN.
   *Done as `semirec` (item 7) on 3 December: no gain (finding 13).*
4. **Reduce overfitting of the pretrained models:** mixup, label smoothing, more weight decay, a lower learning rate
   for the pretrained layers. Any choice of epochs is made on a validation split inside the training folds.
5. **Pitch input size test** (1-second vs. half-second windows) on one fold.
6. **Robustness:** check how many artists appear in both training and test folds, and test on recordings from
   other sources.
7. **Semi-supervised on pitch** (added 23 Nov): pitch loses the least with 20% labels (finding 9), so the next
   semi-supervised try starts there.
   *Set up on 3 Dec, to be run on Kaggle:* 3 models × 5 folds with two methods, compared with `sup20` (same
   labelled recordings) and `sup` of the grid:
   - `semirec` (new): one pseudo-label per unlabelled recording, from the "teacher" network's average over all its
     segments, used only when that average is at least 90% sure; every segment of the recording then gets that
     label. Two reasons to expect this to work better than per-segment pseudo-labels: per recording the 20%-label
     models are much more accurate (0.66 vs. 0.52 macro F1 on pitch, finding 12), and their confidence is
     meaningful (above 0.9 the supervised model is right 99% of the time). The settings (90%, 3 labelled-only
     epochs, 3 epochs ramp) are fixed in advance, not tuned on the test folds.
   - `semi`: the per-segment method of finding 6 (so far only tested on mel), as a comparison.
   *Run on 3 Dec (fourth session, 30 runs): neither method beats `sup20`; per recording both are below it
   (finding 13).*
8. **If semi-supervised learning is taken further** (added 3 Dec, not started): weight the self-made labels' loss
   by how many recordings pass the bar, so that a few early ones cannot dominate an epoch; or label fewer
   recordings but only the most certain ones per makam. Any new variant gets its own approach name, so the 30 runs
   of finding 13 stay comparable. Otherwise finding 13 is reported as a negative result.
9. **3-octave pitch input** (added 3 Dec, set up, to be run on Kaggle). The models confuse makams that share most
   of their notes (finding 12). On held-out recordings (EfficientNet-B0, pitch, all labels, 5 folds):
   - the first guess is right for only 51% of muhayyer and 57% of neva recordings, which are mostly taken for
     hüseyni and beyati;
   - it is right for 71–75% of hüseyni, uşşak and beyati;
   - nihavent and buselik are taken for each other in 5–8% of cases;
   - the right makam is in the top 3 for 82–93% of all of them.

   **Why the octave might help.** The `pitch` image folds every note into one octave above the tonic, so the
   register is lost; muhayyer and neva, for example, move higher than hüseyni and beyati. `pitch3` keeps it, one
   octave per channel. The exported images show the expected difference: muhayyer and neva put more of their
   melody in the upper octave (17–18%) than hüseyni and beyati (14%), and nihavent puts more below the tonic than
   buselik (22% vs. 17%).

   **The run:** 3 models × all labels / 20% labels × 5 folds = 30 runs, same settings as the grid, compared with
   `pitch`.

   **Checked so far:** the 30 runs ran on a small fake dataset. The old 1-channel runs go through unchanged code,
   and the old models still give the same predictions. The outcome is still open: for kNN, the 3-octave
   whole-segment histogram was not better than the one-octave one (finding 1).
10. **Tonic for audio that does not end on the karar** (added 3 Dec, found while testing the prototype app). The
   tonic is taken from the last ~4 seconds of the audio. Tested on 60-second clips cut from held-out recordings:
   - for clips cut from the start or the middle, the tonic was right only 18–30% of the time;
   - accuracy then fell to 30–33%; with the right tonic it would have been 68–75%;
   - whole recordings and clips that end on the karar are not affected;
   - a first try, picking the tonic candidate the model is most sure about, did not help (31–55%).

   Details: `app/README.md` and `results/cnn train/app_clip_test.csv`.

   *Done in the app, 4 Dec.* The app now finds the tonic by matching the clip's pitch-class distribution against
   the 20 makam templates at every possible tonic, keeps the 12 best and averages the models' answers over them. It
   keeps the tonic from the end only when that one matches the templates almost as well as the best. Settings were
   chosen on test fold 1 and checked on fold 0. Accuracy per recording, from the stored pitch:
   - recordings without their first and last segment: 35% → 69% (fold 0) and 33% → 75% (fold 1); with the
     recording's own tonic it would be 78–79%;
   - whole recordings: 80% → 78% (fold 0) and 82% → 82% (fold 1).

   Through the app from the original mp3s, 60-second clips from the start or middle are right 58–65% of the time
   instead of 28–33%, and the right makam is in the top 3 for 77–86%. The trained models are unchanged; this is only
   how the app finds the tonic. Details: `app/README.md`, `results/cnn train/app_tonic_search.csv`,
   `results/cnn train/app_tonic_clips.csv`.
11. **Self-supervised pretraining** (added 17 Dec, set up, to be run on Kaggle), for ResNet-18 and EfficientNet-B0
   on pitch.

   **Library.** [lightly](https://github.com/lightly-ai/lightly): MIT licence, `pip install lightly`, many methods
   (VICReg, BYOL, SimCLR, SimSiam, ...). Only its loss functions and projection heads are used, inside our own
   training loop, so the data, folds and models stay the same as in the grid. Two alternatives were checked and
   not used: solo-learn is heavy to adapt (PyTorch Lightning, DALI, ImageNet-style configs), and BYOL-A is built
   for log-mel input with its own encoder.

   **Step 1, `sslpre`** (`src/ssl_pretrain.py`). Per fold, only the training-fold segments are used, and no
   labels.
   - *Pairs:* two different 30-second segments of the same recording. A recording has one makam, and which
     segments belong to a recording is known for any audio, so it is not a label.
   - *Augmentations:* each segment gets time shift, time crop, masking, gain and a little noise. The pitch axis is
     never shifted, because that would change the intervals from the tonic, and so the makam.
   - *Training:* VICReg loss (works with small batches, no negatives), 30 epochs, batch 128, starting from the
     ImageNet weights. BYOL is available as `--method byol`.
   - *Check, as a report only:* the frozen features are tested with a kNN (training-fold labels → test fold),
     before and after pretraining.

   **Step 2, `ssl_sup` / `ssl_sup20`.** The same as `sup` / `sup20` (15 epochs, same 20% labelled recordings),
   but starting from the step-1 weights, with a new classification layer. They compare directly with the grid
   (findings 10, 12) and with the semi-supervised runs (finding 13).

   **Size:** 10 pretraining runs + 20 fine-tuning runs, estimated at 3.5–4.5 hours on Kaggle's two T4s.

   **Checked so far:** the whole chain on a small fake dataset, for VICReg and BYOL, `pitch` and `pitch3`.
   Expectation: the semi-supervised runs gave no gain (finding 13), so a large gain is not expected here either;
   the most likely place for one is with 20% of the labels.
   *Run on 16–17 Dec (fifth session, 30 runs): worse than the ImageNet start in every fold, also with 20% of the
   labels (finding 14).*

## How to run

**1. Prepare the data** (needs the mp3s in `Veri Seti/Makamlar/<makam>/` and a CUDA GPU):

```
cd kod
python makam_veri.py on-isleme     # mp3 -> 16 kHz FLAC
python makam_veri.py segment       # segments + folds
python makam_veri.py perde         # CREPE pitch + tonic + histograms (the slow step)
cd ..
python src/export_features.py --stage all --out kaggle_dataset_v2
```

`--stage spectro` exports only mel and linear (no pitch needed), `--stage pitch` adds the pitch files later.

**2. Train on Kaggle.** Upload `kaggle_dataset_v2/` as a private dataset. Import `notebooks/kaggle_cnn.ipynb`,
attach the dataset, choose **GPU T4 x2**, turn **Internet on** (pretrained weights), then
**Save Version → Save & Run All**. The notebook restores earlier results (attach the previous version's output),
keeps old results in `archive/`, checks the semi-supervised method on fold 0, runs the grid and stops itself
before Kaggle's 12-hour limit. Run it again to continue; finished runs are skipped and an interrupted run
continues from its last finished epoch.

*Saving (added 23 Nov):* a run in the interactive editor loses `/kaggle/working` when the session ends, so the
notebook now also uploads `runs/` and `archive/` to a private Kaggle dataset, `makam-cnn-results`. This happens
at the start, about every 10 minutes after a run finishes, and at the end. The end-of-session upload includes the
checkpoints of runs that were cut off. Each upload is a new dataset version, so nothing is overwritten. This
needs a one-time `KAGGLE_API_TOKEN` secret in the notebook (*Add-ons → Secrets*). To continue in a later
session, attach `makam-cnn-results` as an input.

*Whole grid and CSV results (added 3 Dec):* the notebook now carries its own copy of `train_cnn.py` and
`run_grid.py` (written by its first two cells; `python src/sync_notebook.py` copies them in after a change), so on
Kaggle only the notebook and the data are needed. It runs all 90 supervised runs, all pitch runs first, then mel,
then linear. Both GPUs share one job list. Every finished run is appended to `runs/results_log.csv` and printed in
the log as a `RESULT_CSV,...` line. The last cell prints `summary.csv` and `results_log.csv` in full. Use *Save
Version → Save & Run All*, so that `/kaggle/working` is kept as the version's output. The training script is now
Denli's version from `denli-vit`: CNN training is unchanged, but it also saves the class probabilities
(`test_prob.npy`) for per-recording results.

*Self-supervised (added 17 Dec):* the notebook's `RUN_SSL` cell installs `lightly` (Internet on), pretrains
ResNet-18 and EfficientNet-B0 on pitch for all 5 folds, then fine-tunes them (`ssl_sup`, `ssl_sup20`). Locally:
`python src/ssl_pretrain.py --model resnet18 --data pitch --fold 0 --data-dir kaggle_dataset_v2 --folds
kaggle_dataset_v2/folds.csv`, then `python src/train_cnn.py ... --approach ssl_sup`.

*3-octave pitch (added 3 Dec):* `python src/export_features.py --stage pitch3 --out kaggle_dataset_v2` writes
`pitch3.npy` (265 MB) from the stored CREPE output in a few minutes, without running CREPE again. Add it to the
`bitirme2` dataset on Kaggle (*New Version*, keep the other files). The notebook's `pitch3` cell then runs the 30
runs; the semi-supervised cell is switched off.

**3. Figures.** `python src/make_figures.py` draws the figures in `docs/figures/` from the files in `results/cnn train/`.

*Semi-supervised on pitch (added 3 Dec):* the notebook's semi-supervised cell now runs `semirec` and `semi` on
pitch for all folds (30 runs, about 3–4 hours); the finished supervised grid is switched off
(`RUN_SUPERVISED_GRID = False`), so nothing besides the `bitirme2` dataset has to be attached.

**4. Results per recording (added 3 Dec).** `src/per_recording.py` combines the segments of each test recording
into one answer, in two ways: the average of the segments' class probabilities (*soft vote*), and the makam
predicted for most segments (*majority vote*). It needs no retraining, only the saved `test_idx.npy`,
`test_prob.npy` and `test_pred.npy` of each run. Download `results.zip` from the Output tab of the Kaggle version
and run, without unpacking:

```
python src/per_recording.py --runs path/to/results.zip --data-dir kaggle_dataset_v2 --out "results/cnn train"
```

It writes `results/cnn train/per_recording.csv` (one row per run: segment and recording accuracy, macro F1, precision and
recall) and `results/cnn train/per_recording_predictions.csv` (one row per run and test recording). Runs in `archive/` are
skipped. From now on the notebook's last cell also runs it and prints `per_recording.csv` in the log.

**5. Prototype app (added 3 Dec).** `python app/server.py`, then open <http://localhost:8000>: upload a recording
or record one with the microphone, and the page shows the 3 most likely makams with their confidence. It prepares
the audio exactly like the training data (it imports `kod/makam_veri.py`) and averages the five EfficientNet-B0
pitch models. It needs the trained weights in `runs_session3/runs/` (not in git). On 60 test recordings it gave
the same accuracy as the Kaggle runs. Details, checks and limits: [`app/README.md`](../app/README.md).
*Added 17 Dec:* the five EfficientNet-B0 pitch models are now in git (`weights/`, 79 MB), and the app uses them by
default, so it runs right after cloning; `runs_session3/runs/` is only needed for the ResNet-18 and custom CNN models.

## Repository layout

```
kod/makam_veri.py           data pipeline (Muhammed Denli)
src/export_features.py      turns the pipeline output into compact arrays for Kaggle (no audio)
src/train_cnn.py            one training run (model, input, approach, fold)
src/run_grid.py             runs the grid, with a time limit and resume
src/sync_notebook.py        copies train_cnn.py, run_grid.py and per_recording.py into the Kaggle notebook
src/ssl_pretrain.py         self-supervised pretraining of a CNN on unlabelled segments (lightly, VICReg / BYOL)
src/per_recording.py        results per whole recording (vote over its segments), from saved predictions
src/make_figures.py         README figures from results/
app/                        prototype web app: predict.py (audio -> top 3 makams), server.py, index.html
weights/                    the five EfficientNet-B0 pitch models (all labels) used by the app, 16 MB each
notebooks/kaggle_cnn.ipynb  the Kaggle notebook
results/                    result tables and training logs copied from Kaggle
docs/figures/               the figures in this README
```

## Findings log

Earlier findings are kept here exactly as they were written, so the history of the project stays visible. Newer results and corrections are in the sections above; where they differ, the newer section says so.

### Status on 22 November 2026

| Step | State |
|---|---|
| Audio converted to 16 kHz FLAC, cut into segments, 5 folds | done |
| Mel and linear spectrograms exported for Kaggle | done |
| Pitch (CREPE) for all 18,429 segments | running on a local GPU, ~5 h |
| Linear size test (224 × 224 vs. stored size) | done, stored size wins |
| CNN training on Kaggle, mel + linear, supervised | running |
| Semi-supervised method | not working yet (see findings), fix planned |
| CNN training on Kaggle, pitch | waits for the pitch step |
| Comparison of results, prototype app | later |

### Experiment setup as described on 22 November 2026

**3 models × 3 inputs × 2 approaches × 5 folds = 90 runs.**

- **Models:** ResNet-18 and EfficientNet-B0 (pretrained on ImageNet, fine-tuned), and a small CNN trained from
  scratch (5 convolution blocks, ~1.6 M parameters).
- **Supervised:** all training labels are used.
- **Semi-supervised:** only 20% of the training recordings keep their labels; the rest are treated as
  unlabelled. The model labels them itself and learns from the labels it is confident about (≥ 90%),
  using a FixMatch-style setup (a lightly changed copy gives the label, a heavily changed copy learns it).
- **Training:** 15 epochs, AdamW, mixed precision, time shifts and SpecAugment-style masking.
- **Results per run:** accuracy, macro precision, recall and F1, the confusion matrix, and every prediction
  (for later analysis by recording type). `summary.csv` collects all runs.

### Kaggle instructions as written on 22 November 2026

**2. Train on Kaggle.** Upload `kaggle_dataset_v2/` as a private dataset. Open `notebooks/kaggle_cnn.ipynb`,
attach the dataset, choose **GPU T4 x2**, turn **Internet on** (pretrained weights) and run all cells.
Set `DATA_TYPES` in the third cell to choose which inputs to train.

Kaggle stops a session after 12 hours. The runner stops itself after 11 hours and saves the run it is in
after every epoch. To continue, save the notebook version, add that version's output as an input to a new
session and run all cells again. Finished runs are skipped and the stopped run continues where it left off.

### Findings as recorded on 22 November 2026

**1. Measuring pitch from the tonic matters most.** With a simple classifier (kNN), the tonic-aligned pitch
histogram scores macro F1 0.68 per recording, against 0.43 for a histogram measured from a fixed pitch (details at
the end of this file).

**2. Shrinking the linear spectrogram to 224 × 224 loses a lot.** ResNet-18, supervised, fold 0, linear input:

| Linear input | Accuracy | Macro F1 | Training time (Kaggle T4) |
|---|---|---|---|
| 224 × 224 (standard image size) | 0.48 | 0.48 | 5 min |
| 512 × 375 (stored size) | 0.57 | 0.57 | 15 min |

The stored size was ahead at every check (epoch 5: 0.49 vs 0.37 F1, epoch 10: 0.55 vs 0.46). At 224 rows each
row covers about 18 Hz, too coarse for the small intervals that separate makams. All linear runs therefore use
the stored size, at about three times the training time.

**3. The CNN already beats the simple baselines.** 0.57 per segment on linear, against 0.30 for logistic regression
on the same input and 0.50 for kNN on the pitch histogram (Denli's baselines, per segment).

**4. Mel results (supervised, stored size 128 × 375), macro F1 on the test fold:**

| Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Time per run |
|---|---|---|---|---|---|---|---|
| Custom CNN (from scratch) | 0.55 | 0.55 | 0.54 | 0.57 | – | **0.56** | 8 min |
| ResNet-18 (pretrained) | 0.43 | 0.43 | 0.40 | 0.45 | 0.44 | 0.43 | 4 min |
| EfficientNet-B0 (pretrained) | 0.38 | 0.41 | 0.37 | 0.40 | – | 0.39 | 9 min |

(– = not finished in the first Kaggle session. All numbers: `results/session1_kaggle.csv`.)

What a supervised run does: the network sees the 14,700 or so training segments of four folds once per *epoch*,
15 epochs in total, adjusting its weights after every 32 segments to reduce its error (the *loss*). Every 5 epochs it
is tested on the fifth fold, which it never trains on. The number reported is the test score after epoch 15; the test
fold is never used to pick the best epoch.

- **The small CNN trained from scratch beats both pretrained models on every fold, by about 13 points.** It is not
  a lucky fold.
- The folds differ by at most 5 points (ResNet-18: 0.40–0.45).
- Mel is weaker than linear (ResNet-18 on fold 0: 0.43 vs. 0.57), as in Denli's baselines.

**5. The pretrained models overfit.** In the log, ResNet-18's training loss falls from 2.8 to 0.03 over 15 epochs:
it gets almost every training segment right. Its test score meanwhile stops near 0.42. The network has memorised the
training recordings instead of learning what makes a makam. EfficientNet behaves the same way (training loss
0.14–0.15). The custom CNN ends at a training loss of about 0.5–0.6: it fits the training data less tightly and does
better on new recordings. ImageNet pretraining (learnt on photos) does not help on these spectrograms as currently
trained.

**6. The semi-supervised method does not work yet.** Macro F1 on the test fold (mel):

| Model | Fold 0 | Fold 1 | Supervised, all labels (mean) |
|---|---|---|---|
| Custom CNN | 0.28 | not finished | 0.56 |
| ResNet-18 | 0.15 | 0.15 | 0.43 |
| EfficientNet-B0 | 0.14 | 0.16 | 0.39 |

What a semi-supervised run does, step by step:

1. Only 20% of the training recordings keep their makam label (about 2,950 segments). The other 80% are treated as
   if nobody knew their makam.
2. **Epochs 1–2:** the network trains on the labelled 20% only. It learns them almost perfectly (ResNet-18's loss
   drops from 2.2 to 0.4 in two epochs): it already starts memorising them.
3. **From epoch 3:** each unlabelled segment is shown to the network twice, once almost unchanged and once heavily
   altered (shifted in time, parts masked out). If the network is at least 90% sure about the unchanged copy, that
   guess becomes a *pseudo-label*, and the network is trained to give the same answer for the altered copy.

What went wrong, from the log (ResNet-18, fold 0):

| Epoch | Unlabelled segments used | Of those, guessed correctly |
|---|---|---|
| 3 | 43% | 56% |
| 5 | 56% | 49% |
| 10 | 75% | 41% |
| 15 | 85% | 38% |

The network becomes more confident (it uses more and more of its own guesses) while the guesses get worse. Every
wrong guess it trains on makes the next guesses more wrong. By the end it mostly learns its own mistakes, and the
test score falls to 0.15, far below what it reached with the same 20% alone. This is called *confirmation bias*.
The custom CNN suffers less (its guesses stay about 55–60% correct and it ends at 0.28) because it learns more
slowly and is less over-confident, but it is still far below its supervised 0.55.

These results are not usable and will be rerun after the fix.

These are runs on one to five folds. The final comparison uses the average over all five folds.

### Plan made on 22 November 2026

1. **Fix semi-supervised training:** take pseudo-labels from a slowly updated copy of the model (EMA teacher),
   raise the confidence threshold to 0.95, train longer on the labelled data first and raise the weight of the
   pseudo-labels gradually, and stop a few classes from taking over.
2. **Add a "supervised on the same 20%" baseline.** Comparing semi-supervised (20% labels) with supervised (100%)
   mostly shows the cost of fewer labels. The fair question is what semi-supervised adds over the same 20%.
3. **Reduce overfitting of the pretrained models:** mixup, label smoothing, more weight decay and a lower learning
   rate for the pretrained layers. Any choice of epochs is made on a validation split inside the training folds,
   never on the test fold.
4. **Report results per recording as well as per segment** (vote over a recording's segments). This needs no
   retraining, and it matches how the prototype will be used.
5. **Test the pitch input size** on one fold (1-second vs. half-second windows), as was done for linear.

Changes 1 and 3 change training, so the affected runs will be redone. Each is tested on one fold before using
Kaggle time. The data, folds and mel/linear input sizes stay as they are.

### What became of the 22 November plan

| Planned change | Outcome (23 November) |
|---|---|
| 1. Fix semi-supervised training | Done (EMA teacher, 0.95 threshold, longer start, ramp, distribution alignment). Better behaved, but still only +2 points for the custom CNN and −1 for ResNet-18 on fold 0; see finding 6 above. |
| 2. Supervised-on-20% baseline | Done (`sup20`), now part of the grid. It showed the first semi method was about equal to the baseline, not far below it. |
| 3. Reduce overfitting of the pretrained models | Not started. |
| 4. Results per recording | Not started (needs the grid's saved predictions). |
| 5. Pitch input size test | Not started (pitch data is ready). |

### Status on 23 November 2026, before the pitch results

| Step | State |
|---|---|
| Audio converted to 16 kHz FLAC, cut into segments, 5 folds | done |
| Mel, linear and pitch (CREPE) exported for Kaggle | done |
| Linear size test (224 × 224 vs. stored size) | done: stored size wins |
| Semi-supervised: first method | failed (see findings), kept in `results/` for the report |
| Semi-supervised: fixed method, checked on fold 0 | slightly better than its baseline for the custom CNN only; not in the grid yet |
| CNN grid on Kaggle: 3 models × 3 inputs × (all labels, 20% labels) × 5 folds = 90 runs | running (second session) |
| Per-recording results, robustness analysis, prototype app | later |

### Outlook as written on 23 November 2026, before the pitch results

![Mel results per fold](figures/mel_supervised_by_fold.png)

![CNNs vs. simple baselines](figures/baselines_vs_cnn.png)

In short, after the first two Kaggle sessions:

- **The CNNs beat every simple baseline.** About 0.56 macro F1 per 30-second segment, against 0.25–0.50 for
  Denli's logistic-regression and kNN baselines. Chance with 20 makams is 0.05.
- **A small CNN trained from scratch beats the ImageNet-pretrained models** on mel, on every fold (0.56 vs. 0.43
  and 0.39). The pretrained models memorise the training recordings (see *overfitting* below).
- **Input size matters for the linear spectrogram:** keeping its full stored size is worth 9 points.
- **Labels matter a lot, and semi-supervised learning has not made up for it yet.** With only 20% of the labels the
  scores fall to 0.17–0.26; the semi-supervised method adds 2 points for the custom CNN and nothing for ResNet-18.
- **Still open:** the pitch input (being trained now; it was the strongest input for the simple baselines), the
  five-fold averages for every model and input, and results per whole recording, which should be clearly higher.

All numbers are on recordings the model never saw during training, but from the same collection. How well this
carries over to recordings from other sources is not tested yet.

### Status on 23 November 2026, folds 0–1 of the grid

| Step | State |
|---|---|
| Audio converted to 16 kHz FLAC, cut into segments, 5 folds | done |
| Mel, linear and pitch (CREPE) exported for Kaggle | done |
| Linear size test (224 × 224 vs. stored size) | done: stored size wins |
| Semi-supervised: first method | failed (see findings), kept in `results/` for the report |
| Semi-supervised: fixed method, checked on fold 0 | slightly better than its baseline for the custom CNN only; not in the grid yet |
| CNN grid on Kaggle: 3 models × 3 inputs × (all labels, 20% labels) × 5 folds = 90 runs | 32 runs finished (fold 0 complete, fold 1 nearly), second session still running |
| Saving results permanently from Kaggle | notebook fixed on 23 Nov (uploads to a private Kaggle dataset); the numbers below were copied from the session log |
| Per-recording results, robustness analysis, prototype app | later |

### Outlook as written on 23 November 2026, after folds 0–1 of the grid

![Mel, linear and pitch compared](figures/inputs_compared.png)

![CNNs vs. simple baselines](figures/baselines_vs_cnn.png)

In short, after folds 0 and 1 of the grid:

- **Pitch is the best input, for every model.** ResNet-18 reaches 0.67 macro F1 per 30-second segment on both
  folds (accuracy 0.67–0.68), EfficientNet-B0 0.65, the custom CNN 0.61. The best simple baseline (kNN on the pitch
  histogram) reaches 0.50. Chance with 20 makams is 0.05.
- **Which model wins depends on the input.** The custom CNN trained from scratch is best only on mel (0.56 vs. 0.43
  and 0.39). On linear and pitch the ImageNet-pretrained ResNet-18 is best.
- **Pitch suffers least from having fewer labels.** With 20% of the labels it still reaches 0.52 (ResNet-18); mel
  and linear fall to 0.16–0.29.
- **Semi-supervised learning has not paid off yet:** +2 points for the custom CNN on mel, nothing for ResNet-18.
- **Still open:** folds 2–4 (folds 0 and 1 agree within 5 points, so the averages should not move much), results
  per whole recording, which should be clearly higher, and how well the models do on recordings from other sources.

All numbers are on recordings the model never saw during training, but from the same collection. How well this
carries over to recordings from other sources is not tested yet.

### Status on 3 December 2026, grid complete, before the results per recording

| Step | State |
|---|---|
| Audio converted to 16 kHz FLAC, cut into segments, 5 folds | done |
| Mel, linear and pitch (CREPE) exported for Kaggle | done |
| Linear size test (224 × 224 vs. stored size) | done: stored size wins |
| Semi-supervised: first method | failed (see findings), kept in `results/` for the report |
| Semi-supervised: fixed method, checked on fold 0 | slightly better than its baseline for the custom CNN only; not in the grid |
| CNN grid on Kaggle: 3 models × 3 inputs × (all labels, 20% labels) × 5 folds = 90 runs | **done** (third session, 2–3 Dec, all 90 runs in one go, 10.3 hours on two T4 GPUs) |
| Saving results permanently from Kaggle | done: the notebook writes `results_log.csv` and `summary.csv`, prints both in the log, and keeps them in the version's output; copy in `results/session3_kaggle.csv` |
| Per-recording results | next; every run now keeps its class probabilities per segment (`test_prob.npy`) |
| Robustness analysis, prototype app | later |

### Outlook as written on 3 December 2026, before the results per recording

![Mel, linear and pitch compared, all 5 folds](figures/grid_5fold.png)

![CNNs vs. simple baselines, all 5 folds](figures/baselines_vs_cnn_5fold.png)

In short, with all 5 folds of the grid finished:

- **Pitch is the best input, for every model.** ResNet-18 reaches 0.66 macro F1 per 30-second segment (accuracy
  0.66), EfficientNet-B0 0.65, the custom CNN 0.61. The best simple baseline (kNN on the pitch histogram) reaches
  0.50. Chance with 20 makams is 0.05.
- **Which model wins depends on the input,** on every fold: the custom CNN trained from scratch is best on mel (0.56
  vs. 0.43 and 0.40); ResNet-18 is best on linear (0.55) and pitch (0.66).
- **Pitch suffers least from having fewer labels.** With 20% of the labels it still reaches 0.52 (ResNet-18); mel
  and linear fall to 0.17–0.29.
- **The fold 0–1 picture holds.** Every 5-fold mean is within 3 points of the fold 0–1 number reported on 23 Nov,
  and the folds of one setting differ by only about 1–2 points (standard deviation 0.01–0.02).
- **Semi-supervised learning has not paid off yet** (+2 points for the custom CNN on mel, fold 0 only).
- **Still open:** results per whole recording, which should be clearly higher; a semi-supervised method that beats
  the 20% baseline (pitch is the place to try); how well the models do on recordings from other sources.

All numbers are on recordings the model never saw during training, but from the same collection. How well this
carries over to recordings from other sources is not tested yet.

### Status on 3 December 2026, results per recording, before the semi-supervised runs on pitch

| Step | State |
|---|---|
| Audio converted to 16 kHz FLAC, cut into segments, 5 folds | done |
| Mel, linear and pitch (CREPE) exported for Kaggle | done |
| Linear size test (224 × 224 vs. stored size) | done: stored size wins |
| Semi-supervised: first method | failed (see findings), kept in `results/` for the report |
| Semi-supervised: fixed method, checked on fold 0 | slightly better than its baseline for the custom CNN only; not in the grid |
| CNN grid on Kaggle: 3 models × 3 inputs × (all labels, 20% labels) × 5 folds = 90 runs | **done** (third session, 2–3 Dec, all 90 runs in one go, 10.3 hours on two T4 GPUs) |
| Saving results permanently from Kaggle | done: the notebook writes `results_log.csv` and `summary.csv`, prints both in the log, and keeps them in the version's output; copy in `results/session3_kaggle.csv` |
| Results per whole recording | **done** for all 90 runs (finding 12, `results/per_recording.csv`) |
| Robustness analysis, prototype app | later |

### Outlook as written on 3 December 2026, after the results per recording, before the semi-supervised runs on pitch

![Per recording vs. per segment](figures/per_recording.png)

![Confusion matrix per recording, ResNet-18 on pitch](figures/confusion_recordings_pitch.png)

In short, with all 5 folds of the grid finished:

- **Per whole recording, the best models name the right makam for 4 out of 5 recordings:** macro F1 0.80
  (accuracy 0.80) for ResNet-18 and EfficientNet-B0 on pitch, against 0.68 for the best simple baseline (kNN on the
  tonic-aligned pitch histogram, per recording). Per 30-second segment the same models reach 0.66 and 0.65.
- **Pitch is the best input, for every model**, per segment and per recording. Chance with 20 makams is 0.05.
- **Which model wins depends on the input:** the custom CNN trained from scratch is best on mel (0.69 per
  recording); ResNet-18 is best on linear (0.64); on pitch ResNet-18 and EfficientNet-B0 are tied per recording.
- **The mistakes are musically close makams:** beyati and uşşak, suzinak and hicazkar, mahur and rast, neva and
  muhayyer with beyati. Neva and muhayyer are recognised least often (57% and 60% of their recordings), saba most
  often (97%).
- **The model knows when it is unsure:** when its average confidence is above 0.9, it is right 99% of the time;
  below 0.3, only 23%. A prototype can show "unsure" instead of a wrong answer.
- **Pitch suffers least from having fewer labels:** with 20% of the labels, 0.66 per recording (ResNet-18).
- **Still open:** a semi-supervised method that beats the 20% baseline (pitch is the place to try), and how well the
  models do on recordings from other sources.

All numbers are on recordings the model never saw during training, but from the same collection. How well this
carries over to recordings from other sources is not tested yet.

### Main findings in short as written on 3 December 2026, before the semi-supervised runs on pitch

A summary of the findings below, after the complete grid (90 runs, 5 folds) and the results per recording. The
numbers in brackets point to the detailed findings. Macro F1; chance with 20 makams is 0.05.

1. **Pitch is the best input for every model** (10). Per 30-second segment, all labels:

   | Model | Mel | Linear | Pitch |
   |---|---|---|---|
   | Custom CNN (from scratch) | **0.56** | 0.43 | 0.61 |
   | ResNet-18 (pretrained) | 0.43 | **0.55** | **0.66** |
   | EfficientNet-B0 (pretrained) | 0.40 | 0.44 | 0.65 |

   Pitch is also the most stable input (standard deviation over the folds below 1 point) and among the cheapest to
   train (5–9 minutes per run, against 15–35 for linear).
2. **Per whole recording, the best models get 4 out of 5 recordings right** (12): 0.80 on pitch for ResNet-18 and
   EfficientNet-B0, against 0.68 for the best simple baseline (kNN on the tonic-aligned pitch histogram). Combining
   a recording's segments adds 7–15 points over the per-segment score.
3. **Which model wins depends on the input** (8, 10, 12). The small CNN trained from scratch wins on mel, on every
   fold (0.69 per recording); the pretrained models memorise the mel training data (5). ResNet-18 wins on linear
   (0.64 per recording). On pitch, ResNet-18 and EfficientNet-B0 are tied per recording (0.800 vs. 0.799).
4. **Fewer labels hurt a lot, except on pitch** (9, 10, 11). With 20% of the labels, pitch still reaches 0.52 per
   segment and 0.66 per recording (ResNet-18), 79% of its all-label score; mel and linear fall to 0.17–0.29.
5. **The mistakes are between makams that are close in music theory** (12): beyati ↔ uşşak, suzinak → hicazkar,
   mahur ↔ rast, ferahnak → segah, neva and muhayyer → beyati. These pairs share most of their notes and often the
   tonic. Saba is recognised best (97% of its recordings), neva and muhayyer worst (57–60%).
6. **The model knows when it is unsure** (12): when it is more than 90% sure (about a quarter of the recordings) it
   is right 99% of the time; below 30%, only 23%. A prototype can answer "unsure" instead of guessing.
7. **Semi-supervised learning has not paid off yet** (6): tested on mel, fold 0 only, +2 points for the custom CNN
   and −1 for ResNet-18 over the same 20% labels. The models learn from their own wrong guesses. A new method with
   one pseudo-label per recording (`semirec`) is set up for pitch (*Next steps*, item 7).
8. **Smaller findings:** shrinking the linear spectrogram to 224 × 224 costs about 9 points (2); rerunning a model
   gives the same result within 2.5 points, 0.7 on average (11).

**Not known yet:** whether `semirec` beats the 20% baseline on pitch, and how well the models do on recordings from
other sources. All results are on recordings the models never saw during training, but from the same collection.

## What changed along the way

The first version of this branch used its own features: 22 kHz audio, every 30-second segment (21,677), pitch
from the YIN algorithm measured from a fixed 65 Hz, and all inputs squeezed to 224 × 224. It was replaced
because Denli's pipeline handles makam better. Scored the same way (kNN, k = 15, 5 folds, macro F1):

| Pitch histogram | Per segment | Per recording |
|---|---|---|
| First version, YIN, not tonic-aligned | 0.29 | 0.43 |
| Same, folded to one octave | 0.35 | 0.51 |
| Denli's, CREPE, tonic-aligned, one octave (PCD) | 0.50 | 0.68 |

Measuring notes from the tonic is what makes the difference. Notes:

- The first version's features, pictures and folds have been deleted.
- `kod/makam_veri.py` has one small change: `torchcrepe.filter.median(per.float(), 3)`. Older PyTorch versions
  fail on that line in half precision. The results are the same.
- A pilot run on the first version's data (ResNet-18, mel, fold 0) reached 44% accuracy after 5 of 15 epochs.
  It is not comparable with the new folds and is not used.
