# Makam-ai-train

**Makam recognition for Turkish music audio** · BLM9000 graduation project, Yıldız Technical University

Ahmet Furkan Çınarka and Muhammed Denli · Advisor: Dr. Ahmet Elbir · [Project video](https://youtu.be/J-3NZ3tf29o)

This repository combines the data pipeline, deep-learning experiments, classical pitch-histogram baselines, result
analysis, and a local browser app. The system estimates pitches relative to the tonic (karar), builds a 2-D pitch
image, and predicts the three most likely makams.

![Five-model comparison across mel, linear, and pitch inputs](docs/figures/models_inputs_5fold.png)

## Results

Dataset: **2,705 recordings**, **20 makams**, **18,429 30-second segments**. Results below are recording-level macro F1,
mean over five cross-validation folds grouped by YouTube video.

| Deep model | Mel | Linear | 2-D pitch |
|---|---:|---:|---:|
| ResNet-18 | 0.507 | 0.636 | **0.800** |
| EfficientNet-B0 | 0.479 | 0.510 | 0.799 |
| CNN trained from scratch | **0.690** | 0.522 | 0.752 |
| DeiT-B (pre-trained ViT) | 0.529 | 0.419 | 0.777 |
| AST (pre-trained ViT) | 0.528 | 0.395 | 0.760 |

![Per-recording and per-segment scores](docs/figures/per_recording.png)

- Five deep models were completed: **three CNNs and two pre-trained ViTs**. The planned custom ViT trained from scratch
  is missing; the planned six-model comparison was not completed.
- The tonic-relative pitch image was the strongest input for all five deep models. Classical pitch-histogram models
  are included as **baselines only**; CatBoost reached 0.727 macro F1 and the MORTY-like kNN baseline reached 0.672.
- Semi-supervised learning improved DeiT-B and AST and gave the scratch-trained CNN small gains (+1.6 segment and
  +1.7 recording macro-F1 points). It did not yield consistent gains across models. Self-supervised pre-training
  performed below ImageNet initialization for the two CNNs tested.
- Confidence bins were compared with held-out accuracy, but formal probability calibration was not evaluated.

![Common recording-level confusions](docs/figures/confusion_recordings_pitch.png)

## Experiment runs

The combined results contain **200 deep-classifier fold runs**: 75 supervised, 55 low-label (`sup20`), 50
semi-supervised (`semi`/`semirec`), and 20 self-supervised-initialized fine-tuning runs. There were also 10 auxiliary
self-supervised pre-training runs and 120 classical baseline fits. These are not the originally planned balanced
180-run matrix: the sixth deep model is absent, and low-label methods were run only on selected inputs.

For the full run matrix, per-fold results, training settings, pseudo-label details, and experiment caveats, see the
[long-form README on `test`](https://github.com/Furkancinarka/Makam-ai-train/blob/test/README.md) and the
[combined result documentation](results/README.md).

## Run the app

Install a PyTorch build suitable for your machine first, then from the repository root:

```powershell
pip install -r requirements.txt
python app/server.py
```

Open <http://localhost:8000>. The app uses the five EfficientNet-B0 pitch checkpoints in `weights/` and accepts
common audio formats. Microphone capture is implemented but has not been tested. See [app/README.md](app/README.md)
for options and details.

## Reproduce the experiments

The source audio is not included. With permitted MP3 files in `Veri Seti/Makamlar/<makam>/`, prepare the data and
features (CREPE pitch extraction is much faster with a CUDA GPU):

```powershell
Set-Location kod
python makam_veri.py on-isleme
python makam_veri.py segment
python makam_veri.py perde
Set-Location ..
python src/export_features.py --stage all --out kaggle_dataset_v2
```

Deep-model notebooks: [CNN](notebooks/kaggle_cnn.ipynb) and [ViT](notebooks/kaggle_vit.ipynb). Classical baselines:
`python kod/histogram_modeller.py --katlar kaggle`.

## Limitations

All recordings come from one YouTube collection; generalization to other sources has not been tested. Folds are
video-grouped, not piece-grouped, and 25 of 66 similar recordings from paired karaoke/performance videos fall in
different folds. Each configuration used one random seed, so differences below about two points are uncertain.

## Project files

- [`results/README.md`](results/README.md) — merged result tables and how to read them
- [`results/tum_sonuclar.csv`](results/tum_sonuclar.csv) — model/input/approach summary
- [`results/tum_kosular_fold_bazinda.csv`](results/tum_kosular_fold_bazinda.csv) — fold-level metrics
- [`notebooks/`](notebooks/) — Kaggle CNN and ViT experiment notebooks
- [`src/`](src/) — training, feature export, evaluation and plotting scripts
- [`docs/figures/`](docs/figures/) — figures
- [`app/`](app/) — local web application
