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
| CNN training on Kaggle, mel + linear | running |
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

**4. The models overfit.** Training loss falls to about 0.03 while test accuracy stays near 0.57: the networks fit
the training recordings far better than new ones. Recording-level folds keep the test numbers honest; stronger
regularisation is a possible later improvement.

These are single runs on one fold. The final comparison uses the average over all five folds.

**Open question for the design:** the supervised runs use all labels and the semi-supervised runs 20%. That
comparison shows mostly the cost of fewer labels. Adding *supervised on the same 20%* would show what the
semi-supervised method itself adds (45 extra, short runs).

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
