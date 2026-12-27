# Makam-ai-train

Recognising the **makam** of Turkish music recordings with machine learning.

Graduation project (BLM9000), Yıldız Technical University, Department of Computer Engineering.
Ahmet Furkan Çınarka and Muhammed Denli, advisor Dr. Ahmet Elbir.

**Project video:** <https://youtu.be/J-3NZ3tf29o>

The system follows the melody of a recording, measures every pitch from the tonic (karar), and draws the result as a
2-D pitch image. An image network then names the makam. A small web app shows the three most likely makams and how far
the answer can be trusted.

## Project scope

The completed deep-learning comparison contains five models: three CNNs (ResNet-18, EfficientNet-B0, and a CNN
trained from scratch) and two pre-trained ViTs (DeiT-B and AST). A custom ViT trained from scratch was planned but
not completed. Six classical machine-learning models on pitch histograms are included as baselines, not counted as
part of the deep-model comparison. The supervised results for the five deep models cover mel, linear and 2-D pitch
inputs; the additional low-label, semi-supervised and self-supervised runs cover the configurations listed in the
result tables.

## Results

2,705 recordings (179.8 hours) in 20 makams, cut into 18,429 segments of 30 seconds. 5-fold cross-validation, grouped
by YouTube video. Macro F1 per recording, mean of the five test folds:

| Model | Mel spectrogram | Linear spectrogram | 2-D pitch |
|---|---|---|---|
| ResNet-18 | 0.507 | 0.636 | **0.800** |
| EfficientNet-B0 | 0.479 | 0.510 | 0.799 |
| CNN trained from scratch | 0.690 | 0.522 | 0.752 |
| DeiT-B | 0.529 | 0.419 | 0.777 |
| AST | 0.528 | 0.395 | 0.760 |

![All models and inputs](docs/figures/models_inputs_5fold.png)

- **The pitch image is the best input for every deep model.** ResNet-18 on pitch names the right makam for 80.3% of the
  recordings.
- **Classical models** on pitch histograms reach 0.727 (CatBoost); a nearest-neighbour baseline reaches 0.672.
- **Semi-supervised training** on pitch improved DeiT-B and AST and gave the scratch-trained CNN small gains
  (+1.6 points per segment and +1.7 per recording); it did not improve the pre-trained CNNs consistently. Overall,
  the approach did not produce a consistent gain across models. **Self-supervised pretraining** scored below the
  ImageNet start.
- Recording-level confidence bins were compared with empirical accuracy on held-out recordings. This is not a
  formal calibration evaluation using metrics such as ECE or Brier score.

**Limits.** All recordings come from one YouTube collection; other sources have not been tested. For 25 pieces, two
versions from the same channel fall into different folds. Differences below 2 points should not be read as real, because
each run used a single seed. Folds were grouped by video, not by musical piece. Recording with the microphone has not
been tested in the app.

More: [result tables](results/README.md), [CNN lab notebook](docs/cnn_experiments.md).

## Run the app

Python 3.11. Install PyTorch first with the build that matches your GPU (see `requirements.txt`), then:

```
pip install -r requirements.txt
python app/server.py
```

Open <http://localhost:8000> and upload a recording (mp3, wav, flac or ogg). The five models it needs are in `weights/`.
Options and checks: [`app/README.md`](app/README.md).

## Repeat the experiments

The audio is not in this repository.

1. **Prepare the data** from mp3 files in `Veri Seti/Makamlar/<makam>/` (needs a CUDA GPU for CREPE):
   ```
   cd kod
   python makam_veri.py on-isleme     # mp3 -> 16 kHz FLAC
   python makam_veri.py segment       # segments and folds
   python makam_veri.py perde         # CREPE pitch, tonic, histograms
   cd ..
   python src/export_features.py --stage all --out kaggle_dataset_v2
   ```
2. **Train the deep models** on Kaggle with `notebooks/kaggle_cnn.ipynb` and `notebooks/kaggle_vit.ipynb`, or one run at
   a time with `src/train_cnn.py` (it trains the CNNs and the ViTs).
3. **Classical models:** `python kod/histogram_modeller.py --katlar kaggle`.

## Layout

| Path | Contents |
|---|---|
| `kod/` | data preparation (`makam_veri.py`) and classical models (`histogram_modeller.py`) |
| `src/` | feature export, training, self-supervised pretraining, per-recording scores, figures |
| `notebooks/` | Kaggle notebooks for the CNN and ViT runs |
| `results/` | result tables of all models |
| `app/` | the web app |
| `weights/` | the five EfficientNet-B0 pitch models used by the app |
| `docs/` | figures and the CNN lab notebook |
