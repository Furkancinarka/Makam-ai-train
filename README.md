# Makam-ai-train

Recognising the **makam** of Turkish music recordings with deep learning.
YTÜ Computer Engineering graduation project (BLM9000), Ahmet Furkan Çınarka and Muhammed Denli,
advisor Dr. Ahmet Elbir.

This branch (`furkan`) holds the **CNN half** of the experiments. The ViT half is done separately.
Data preparation uses Muhammed Denli's pipeline (`kod/makam_veri.py`, from the `test` branch).

## Status (22 November 2026)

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

## Findings so far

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

## Planned changes (based on the findings)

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

**2. Train on Kaggle.** Upload `kaggle_dataset_v2/` as a private dataset. Open `notebooks/kaggle_cnn.ipynb`,
attach the dataset, choose **GPU T4 x2**, turn **Internet on** (pretrained weights) and run all cells.
Set `DATA_TYPES` in the third cell to choose which inputs to train.

Kaggle stops a session after 12 hours. The runner stops itself after 11 hours and saves the run it is in
after every epoch. To continue, save the notebook version, add that version's output as an input to a new
session and run all cells again. Finished runs are skipped and the stopped run continues where it left off.

## Repository layout

```
kod/makam_veri.py           data pipeline (Muhammed Denli)
src/export_features.py      turns the pipeline output into compact arrays for Kaggle (no audio)
src/train_cnn.py            one training run (model, input, approach, fold)
src/run_grid.py             runs all 90, with a time limit and resume
notebooks/kaggle_cnn.ipynb  the Kaggle notebook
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
