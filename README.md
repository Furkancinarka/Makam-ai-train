each run used a single seed. Folds were grouped by video, not by musical piece. Recording with the microphone has not
# Makam-ai-train — detailed project and experiment record

Automatic classification of Turkish musical makams from audio. Graduation project (BLM9000), Yıldız Technical
University, Department of Computer Engineering. Authors: Ahmet Furkan Çınarka and Muhammed Denli; advisor: Dr. Ahmet
Elbir.

**Project video:** <https://youtu.be/J-3NZ3tf29o>

This branch is the detailed record of the combined project: data preparation, CNN and ViT training, classical
pitch-histogram baselines, evaluation, and the local web application. The audio itself is not included in this
repository.

## At a glance

- **Dataset:** 2,705 YouTube recordings (179.8 hours), 20 makams, 18,429 30-second segments.
- **Evaluation:** five folds grouped by YouTube video; metrics are reported for segments and whole recordings.
- **Deep models completed:** three CNNs (ResNet-18, EfficientNet-B0, scratch-trained CNN) and two pre-trained ViTs
  (DeiT-B and AST). The planned custom ViT trained from scratch was not completed.
- **Classical models:** six algorithms on pitch histograms, retained as comparison baselines and not counted as deep
  models.
- **Application:** local browser app for audio upload or microphone capture; microphone capture has not been tested.

![Five deep models compared across three representations](docs/figures/models_inputs_5fold.png)

## Result summary

The table gives recording-level macro F1, averaged over the five test folds.

| Model | Mel spectrogram | Linear spectrogram | 2-D tonic-relative pitch |
|---|---:|---:|---:|
| ResNet-18 | 0.507 | 0.636 | **0.800** |
| EfficientNet-B0 | 0.479 | 0.510 | 0.799 |
| CNN trained from scratch | **0.690** | 0.522 | 0.752 |
| DeiT-B (pre-trained ViT) | 0.529 | 0.419 | 0.777 |
| AST (pre-trained ViT) | 0.528 | 0.395 | 0.760 |

![Per-segment versus per-recording performance](docs/figures/per_recording.png)

The tonic-relative pitch image was the strongest input for all five deep models. ResNet-18 and EfficientNet-B0 were
near-tied on pitch. The best classical baseline was CatBoost on PCD+PD (recording macro F1 0.727); the MORTY-like kNN
baseline on PCD reached 0.672.

![Recording-level confusion matrix for ResNet-18 on pitch](docs/figures/confusion_recordings_pitch.png)

Most errors are between musically similar makams, including Beyati/Uşşak, Suzinak/Hicazkar, and Rast/Mahur.
Spectrogram models also show a substantial advantage on recordings from one dominant YouTube channel; pitch models
showed less of that channel-related accuracy gap.

## Model inventory and scope

| Family | Completed models | Initialization | Evaluated inputs |
|---|---|---|---|
| CNN | ResNet-18 | ImageNet | mel, linear, 2-D pitch |
| CNN | EfficientNet-B0 | ImageNet | mel, linear, 2-D pitch |
| CNN | Custom VGG-style CNN | random initialization | mel, linear, 2-D pitch |
| ViT | DeiT-B distilled | ImageNet-1k | mel, linear, 2-D pitch |
| ViT | AST | ImageNet initialization followed by AudioSet pre-training | mel, linear, 2-D pitch |

**Scope correction:** the initial plan called for a sixth deep model, a custom ViT trained from scratch. No such model or
run is present in the training code or result artifacts, so the completed comparison contains five deep models.
Classical models are baselines only. The full six-model target was therefore not met.

## Run accounting

Counts below are model-training or model-fitting runs across five folds, not just the number of summary-table rows.
The completed work is broader than a single balanced 3-input × 2-setting grid: low-label, semi-supervised and
self-supervised experiments were restricted to the configurations shown here.

| Experiment | Configurations per fold | Folds | Model runs |
|---|---:|---:|---:|
| Supervised (`sup`): five deep models × three inputs | 15 | 5 | 75 |
| Low-label baseline (`sup20`): three CNNs × three inputs, plus two ViTs × pitch | 11 | 5 | 55 |
| Semi-supervised (`semi`): five deep models × pitch | 5 | 5 | 25 |
| Recording-level semi-supervised (`semirec`): five deep models × pitch | 5 | 5 | 25 |
| Self-supervised initialization fine-tuning (`ssl_sup`, `ssl_sup20`): two pre-trained CNNs × two label settings × pitch | 4 | 5 | 20 |
| **Deep classifier training runs** |  |  | **200** |
| Auxiliary self-supervised pre-training: two CNNs × folds | 2 | 5 | **10 additional pre-training runs** |
| Classical baselines: six algorithms × four histogram inputs | 24 | 5 | **120 model fits** |

Accordingly, **200** counts the deep classifier training runs represented in the merged experiment table. Ten SSL
pre-training runs are additional; the classical baseline fits are reported separately. This is not the proposed
180-run complete matrix: the custom ViT is missing, and the label-efficient methods were not run on every model/input
combination. See [`results/tum_sonuclar.csv`](results/tum_sonuclar.csv) and
[`results/tum_kosular_fold_bazinda.csv`](results/tum_kosular_fold_bazinda.csv) for the combined per-configuration and
per-fold values.

### Training protocol

- Deep models: 15 epochs, batch size 32, AdamW, one-cycle learning-rate schedule, mixed precision and time/frequency
  masking; runs were performed on Kaggle T4 GPUs.
- All experiments reuse the same five fold assignments. Segments from one recording remain together; folds are grouped
  by YouTube video.
- Recording-level scores aggregate segment class probabilities (soft vote); majority-vote results are also retained
  in the prediction files.
- Low-label (`sup20`) runs retain labels for 20% of the training recordings. The `semi` method adds pseudo-labels per
  segment; `semirec` assigns a pseudo-label to an unlabeled recording based on its averaged segment predictions.
- Self-supervised pre-training uses VICReg on pairs of segments from the same recording; only ResNet-18 and
  EfficientNet-B0 were evaluated this way.
- Each configuration used one random seed. Differences below about two macro-F1 points are therefore not strong
  evidence of a repeatable improvement.

## Learning-approach results on 2-D pitch

The table reports 5-fold mean macro F1 as **segment / recording**. The semi-supervised method improved the ViTs and
gave the custom CNN a small gain; it did not improve the pre-trained CNNs consistently. Across architectures, it did
not yield a consistent advantage over `sup20`.

| Model | `sup20` | `semi` | `semirec` | Fully supervised `sup` |
|---|---:|---:|---:|---:|
| ResNet-18 | 0.520 / 0.657 | 0.517 / 0.634 | 0.519 / 0.618 | 0.657 / 0.800 |
| EfficientNet-B0 | 0.510 / 0.652 | 0.512 / 0.624 | 0.515 / 0.616 | 0.646 / 0.799 |
| Custom CNN | 0.475 / 0.576 | 0.491 / 0.593 | 0.477 / 0.564 | 0.611 / 0.752 |
| DeiT-B | 0.500 / 0.623 | 0.533 / 0.642 | 0.510 / 0.609 | 0.631 / 0.777 |
| AST | 0.441 / 0.565 | 0.474 / 0.590 | 0.454 / 0.549 | 0.613 / 0.760 |

![Semi-supervised results on pitch across folds](docs/figures/semi_pitch_5fold.png)

### Self-supervised pre-training

The self-supervised start was below ImageNet initialization in all paired model/fold comparisons for ResNet-18 and
EfficientNet-B0, with both full and 20% labels.

| Model | `sup` ImageNet | `ssl_sup` | `sup20` ImageNet | `ssl_sup20` |
|---|---:|---:|---:|---:|
| ResNet-18 | 0.657 / 0.800 | 0.628 / 0.761 | 0.520 / 0.657 | 0.479 / 0.578 |
| EfficientNet-B0 | 0.646 / 0.799 | 0.621 / 0.753 | 0.510 / 0.652 | 0.483 / 0.581 |

Values are segment / recording macro F1. The pre-training runs learned useful features in a frozen-feature kNN check,
but that did not translate into better fine-tuned classification results.

![Self-supervised versus ImageNet initialization](docs/figures/ssl_pitch_5fold.png)

## Inputs, baselines and dataset

| Input | Representation | Per-segment shape/use |
|---|---|---|
| Mel spectrogram | 128 mel-frequency bands | 128 × 375 |
| Linear spectrogram | 512 linearly spaced frequency bins | 512 × 375 |
| 2-D pitch | CREPE pitch in cents relative to the tonic | 160 × 30; resized to 224 × 224 for deep models |
| 1-D pitch histograms | PCD, PD, PCD+PD, and PCD×3 temporal bins | classical-model baselines |

Audio is converted to 16 kHz mono, edge silence is trimmed, and recordings are split into up to ten 30-second
segments. CREPE estimates pitch; the training tonic is taken from the recording ending. The audio collection is not
redistributed in this repository. It contains YouTube-sourced recordings only, and external-source performance is
unknown.

![Input representation comparison](docs/figures/inputs_compared.png)

![Classical histogram baselines and CNN results](docs/figures/baselines_vs_cnn_5fold.png)

## Confidence and prototype application

The app loads five EfficientNet-B0 pitch checkpoints, preprocesses uploaded audio, estimates a tonic (using a
template search when the clip may not end on the karar), and displays the three most likely makams. On held-out
recordings, the first answer was correct in 98% of cases with confidence ≥0.9, 95% at 0.7–0.9, 80% at 0.5–0.7,
56% at 0.3–0.5, and 30% below 0.3. These are empirical accuracy bins, **not a formal calibration analysis** using
ECE, Brier score or a calibration procedure. The microphone capture path is implemented but has not been tested.

The prototype was tested with uploaded recordings and clips; see [`app/README.md`](app/README.md) and the detailed
files under `results/`. The main app uses the EfficientNet-B0 weights stored in `weights/`.

## Reproduce the work

The source audio is not in Git. Place permitted source recordings in `Veri Seti/Makamlar/<makam>/` before preparing
features. CREPE preprocessing is much faster with a supported CUDA GPU.

```powershell
# Install a PyTorch build compatible with the machine first; then from the repository root:
pip install -r requirements.txt
Set-Location kod
python makam_veri.py on-isleme
python makam_veri.py segment
python makam_veri.py perde
Set-Location ..
python src/export_features.py --stage all --out kaggle_dataset_v2
```

Train deep models with [`notebooks/kaggle_cnn.ipynb`](notebooks/kaggle_cnn.ipynb) and
[`notebooks/kaggle_vit.ipynb`](notebooks/kaggle_vit.ipynb); individual runs are supported by `src/train_cnn.py`.
Classical histogram baselines are run with `python kod/histogram_modeller.py --katlar kaggle`.

To start the local web app, run `python app/server.py` and open <http://localhost:8000>. See
[`app/README.md`](app/README.md) for supported formats and options.

## Result files and documentation

| Path | Contents |
|---|---|
| [`results/README.md`](results/README.md) | Combined tables, result definitions and notes about their provenance |
| `results/tum_sonuclar.csv` | Combined means by model, input and learning approach |
| `results/tum_kosular_fold_bazinda.csv` | Per-fold metrics for the combined runs |
| `results/kanal_analizi.csv` | YouTube-channel bias analysis |
| `results/sinif_kayit_f1.csv` | Recording-level F1 by makam for selected models |
| `results/cnn train/` | CNN run logs, pseudo-labels, per-recording results and app tests |
| `results/vit train/` | AST/DeiT runs, predictions, per-recording and pseudo-label results |
| `results/histogram train/` | Classical-model results and per-class analysis |
| `docs/figures/` | Result figures used in this README and in analysis |

## Limitations

1. All 2,705 recordings come from one YouTube collection; generalization to other sources has not been tested.
2. The folds are grouped by YouTube video, not by musical piece. Of 66 similar recordings from paired karaoke and
   performance videos for 32 pieces, 25 pairs of recordings fall across different folds, creating possible leakage.
3. Each configuration uses one random seed; differences below two points need confirmation across seeds.
4. Five deep models were completed instead of the planned six; the custom ViT trained from scratch is absent.
5. Semi-supervised training was limited to the 2-D pitch input. Self-supervised pre-training was limited to two CNNs.
6. Confidence bins were inspected, but formal probability calibration was not evaluated. The app's microphone capture
   has not been tested.
7. The prototype's template-based tonic-search settings were selected on one test fold and checked on another; this
   limits how strongly their reported clip results should be generalized.

## Repository layout

| Directory | Contents |
|---|---|
| `kod/` | Data preparation and classical histogram baselines |
| `src/` | Feature export, training, self-supervised pre-training, evaluation and figures |
| `notebooks/` | Kaggle CNN and ViT experiment notebooks |
| `results/` | Merged and model-specific run outputs |
| `docs/figures/` | Plots and diagnostic figures |
| `app/` | Local upload/microphone web application |
| `weights/` | Five EfficientNet-B0 pitch checkpoints used by the app |
