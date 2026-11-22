# Makam-ai-train

Recognising the **makam** of Turkish music recordings with deep learning.
YTÜ Computer Engineering graduation project (BLM9000), Ahmet Furkan Çınarka and Muhammed Denli,
advisor Dr. Ahmet Elbir.

This branch (`furkan`) holds the **CNN half** of the experiments. The ViT half is done separately.
Data preparation uses Muhammed Denli's pipeline (`kod/makam_veri.py`, from the `test` branch).

## Status (23 November 2026)

| Step | State |
|---|---|
| Audio converted to 16 kHz FLAC, cut into segments, 5 folds | done |
| Mel, linear and pitch (CREPE) exported for Kaggle | done |
| Linear size test (224 × 224 vs. stored size) | done: stored size wins |
| Semi-supervised: first method | failed (see findings), kept in `results/` for the report |
| Semi-supervised: fixed method, checked on fold 0 | slightly better than its baseline for the custom CNN only; not in the grid yet |
| CNN grid on Kaggle: 3 models × 3 inputs × (all labels, 20% labels) × 5 folds = 90 runs | running (second session) |
| Per-recording results, robustness analysis, prototype app | later |

## Current outlook

![Mel results per fold](docs/figures/mel_supervised_by_fold.png)

![CNNs vs. simple baselines](docs/figures/baselines_vs_cnn.png)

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
- **Training:** 15 epochs, AdamW, mixed precision, time shifts and SpecAugment-style masking.
- **Results per run:** accuracy, macro precision, recall and F1, the confusion matrix, and every prediction
  (for later analysis by recording type). `summary.csv` collects all runs; copies are kept in `results/`.

## Findings so far

**1. Measuring pitch from the tonic matters most.** With a simple classifier (kNN), the tonic-aligned pitch
histogram scores macro F1 0.68 per recording, against 0.43 for a histogram measured from a fixed pitch (details at
the end of this file).

**2. Shrinking the linear spectrogram to 224 × 224 loses a lot.**

![Linear input size](docs/figures/linear_input_size.png)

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

(– = not finished in the first Kaggle session. Numbers: `results/session1_kaggle.csv`.)

What a supervised run does: the network sees the ~14,700 training segments of four folds once per *epoch*, 15
epochs in total, adjusting its weights after every 32 segments to reduce its error (the *loss*). Every 5 epochs it
is tested on the fifth fold, which it never trains on. The reported number is the test score after epoch 15; the
test fold is never used to pick the best epoch.

- **The small CNN trained from scratch beats both pretrained models on every fold, by about 13 points.**
- The folds differ by at most 5 points (ResNet-18: 0.40–0.45), so the averages are stable.
- Rerunning ResNet-18 on fold 0 in the second session gave 0.430 instead of 0.428: the training is reproducible.
- Mel is weaker than linear (ResNet-18 on fold 0: 0.43 vs. 0.57), as in Denli's baselines.

**5. The pretrained models overfit.**

![Overfitting](docs/figures/overfitting.png)

ResNet-18's training loss falls from 2.8 to 0.03: it gets almost every training segment right, while its test score
stops near 0.43. It memorises the training recordings instead of learning what makes a makam. EfficientNet does the
same. The custom CNN ends at a training loss of about 0.5 and does better on new recordings. ImageNet pretraining
(learnt on photos) does not help on these spectrograms as currently trained.

**6. Labels matter a lot; semi-supervised learning only helps a little, and only for the custom CNN.**

![Label budget and semi-supervised](docs/figures/label_budget_semi.png)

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

![Pseudo-label drift](docs/figures/pseudo_label_drift.png)

What goes wrong: as training goes on, the model labels more and more of the unlabelled segments itself, while
fewer of those labels are right (*confirmation bias*: it learns from its own mistakes). The first method drifted
from the start (ResNet-18: 43% → 85% used, 56% → 38% correct). The fixed method (a slowly updated "teacher" copy of
the network makes the guesses, a stricter 95% threshold, a longer labelled-only start, and a correction that stops
a few makams from taking over) holds steady for several epochs, then drifts too, more slowly. The custom CNN, which
is less over-confident, keeps its guesses more accurate (up to 81% correct) and ends 2 points above its baseline.

*Correction:* an earlier version of this README said the first method ended "far below" what the same 20% labels
reach alone. Measured, it is about equal (0.15 vs. 0.17); it did not help, but did not do much harm either.

These are single-fold results; a ±2-point difference can be noise. The grid now runs `sup` and `sup20` for all
models and inputs; semi-supervised is left out until it clearly beats `sup20`.

## Next steps

1. **Finish the grid** (all models × mel, linear, pitch × all labels / 20% labels × 5 folds) on Kaggle.
2. **Results per recording** (vote over a recording's segments), from the saved predictions, no retraining.
3. **Semi-supervised, next try:** vote the pseudo-label over all segments of an unlabelled recording (they share
   one makam, and knowing which segments belong together is not a label), and/or raise the labelled share. Then run
   it for all folds, at least for the custom CNN.
4. **Reduce overfitting of the pretrained models:** mixup, label smoothing, more weight decay, a lower learning rate
   for the pretrained layers. Any choice of epochs is made on a validation split inside the training folds.
5. **Pitch input size test** (1-second vs. half-second windows) on one fold.
6. **Robustness:** check how many artists appear in both training and test folds, and test on recordings from
   other sources.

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

**3. Figures.** `python src/make_figures.py` draws the figures in `docs/figures/` from the files in `results/`.

## Repository layout

```
kod/makam_veri.py           data pipeline (Muhammed Denli)
src/export_features.py      turns the pipeline output into compact arrays for Kaggle (no audio)
src/train_cnn.py            one training run (model, input, approach, fold)
src/run_grid.py             runs the grid, with a time limit and resume
src/make_figures.py         README figures from results/
notebooks/kaggle_cnn.ipynb  the Kaggle notebook
results/                    result tables and training logs copied from Kaggle
docs/figures/               the figures in this README
```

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
