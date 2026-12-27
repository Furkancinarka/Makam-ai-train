# Makam guesser (prototype app)

A small local web app: upload a recording (mp3, wav, flac, ogg) or record one with the microphone, and it shows the
three most likely makams with their confidence. Any part of a piece can be used; it does not have to end on the
final note.

```
python app/server.py
```

Then open <http://localhost:8000> in Chrome, Edge or Firefox. The first answer takes a few seconds longer, because
CREPE loads its weights then.

**Options:**
- `--model resnet18`: use ResNet-18 instead of the default `efficientnet_b0`;
- `--folds 0`: one model instead of five;
- `--port`;
- `--weights`: the folder with the run folders, default `weights/` (or `runs_session3/runs` if there is no `weights/`).

Without a web page: `python app/predict.py some_recording.mp3`. It also takes `--tonic auto|templates|end`.

**Needs:**
- the packages used for training and data preparation: torch, torchvision, torchcrepe, librosa, soundfile, pandas,
  scikit-learn;
- the trained weights. The five EfficientNet-B0 pitch models that the app uses by default are in git since 17 Dec,
  in `weights/efficientnet_b0_pitch_sup_fold0…4/model.pt` (16 MB each, 79 MB together), so
  the app runs right after cloning. The ResNet-18 and custom CNN models (`--model resnet18` / `custom`) are not in git;
  they are in the output of the third Kaggle session, `runs/<model>_pitch_sup_fold0…4/model.pt`; use them with
  `--weights path/to/runs`.

Nothing else is needed: the web part uses only the Python standard library. A GPU is used when there is one; on a
CPU, CREPE is the slow step.

## The page (redesigned 26 Dec)

- **Turkish and English:** switch with TR / EN in the corner, at any moment; the browser remembers the choice. All
  texts are in `TEXT` in `index.html`.
- **The pitch circle:** one octave, divided into 53 koma, with the karar at the top. Turquoise is the pitch-class
  distribution of the recording, coral the average of a makam (`makam_templates.npy`). The areas are proportional to
  the values. Before a recording is chosen, the circle walks through the 20 makams; click any makam to compare.
- **The melody:** the analysed 30-second segments side by side, in distance from the karar, each with its own guess.
  Click to listen; during playback a cursor follows the melody and a needle shows the current pitch on the circle.
- **The progress ring** shows the real stage of the analysis (`GET /progress`).
- **The footer** (added 27 Dec): the project note and short facts about ilahis slide past, one every 6 seconds,
  with a next button. The facts are general; they are not about the uploaded recording. They are in `TEXT` (`facts`).

The drawings come from `drawing_data` in `predict.py` and do not affect the prediction. The page needs no internet.

## What it does

1. **The same preprocessing as the training data.** `predict.py` imports the functions of `kod/makam_veri.py` and
   repeats the steps of `src/export_features.py`:
   - 16 kHz mono, silence at the edges trimmed, peak-normalised;
   - up to 10 segments of 30 s, spread over the recording, the last one ending at the end;
   - CREPE pitch for each segment;
   - a 160 × 30 tonic-aligned pitch image per segment.
2. **Finding the tonic (karar)**, added 4 Dec, see below.
3. **Five models score every segment.** By default these are the five EfficientNet-B0 pitch models, one per fold,
   trained with all labels.
4. **One answer per recording.** The probabilities are averaged over the segments (the soft vote of finding 12) and
   over the five models.
5. **The top 3 are shown**, with a short note on how far to trust the first answer.

The note comes from the EfficientNet-B0 pitch models on held-out recordings, one model at a time (the average of
five models may be a little less confident):

| Confidence of the first answer | Right in the tests |
|---|---|
| 0.9 or more | 98% |
| 0.7–0.9 | 95% |
| 0.5–0.7 | 80% |
| 0.3–0.5 | 56% |
| below 0.3 | 30% |

### Finding the tonic (added 4 Dec)

**The problem.** In training, the tonic of every recording was taken from its last ~4 seconds, where the final note
(karar) is. Audio from elsewhere is often cut before the end, or ends with applause or talking, and then that tonic
is mostly wrong (see the tests below).

**What the app does instead.**
1. It builds the pitch-class distribution of the whole clip.
2. It compares that distribution with the average distribution of each of the 20 makams
   (`makam_templates.npy`, 20 × 160, from the training data), trying every possible tonic in steps of 7.5 cents.
3. It keeps the 12 tonics that match best.
4. The models score the audio once for each of those 12 tonics.
5. The results are averaged, weighted by how well each tonic matched: `exp(-(distance - best distance) / 0.2)`.

**When the ending is used after all.** If the tonic from the last ~4 s matches the templates almost as well as the
best one (distance at most 0.02 above it), the audio most likely ends on the karar. Then that tonic is used alone,
as in training. This is the default, `--tonic auto`.

**How the settings were chosen.** The 12 candidates, the 0.2 and the 0.02 were chosen on test fold 1 and checked
once on test fold 0, with the model of that fold (which never saw those recordings). The page shows the tonic that
supports the answer most.

## Checked

### 3 December 2026

- **The pitch images are exactly the training images** when the stored CREPE output is used. The tonic and image
  code reproduce `pitch.npy` exactly, and reading the original mp3 gives the same samples as the stored FLAC.
- **CREPE run now differs a little from the stored run.** It gives pitches a few cents away from the stored ones
  (median 2–4 cents, on GPU and CPU, half and full precision alike). About 85% of the image pixels are then
  identical. CREPE on the GPU is also not exactly repeatable between runs: repeating a test can change the answer
  for a few recordings out of 60.
- **The app gives the same results as the training runs.** On 60 random recordings of test fold 0, starting from the
  original mp3 and using only the fold-0 model:
  - the app and Kaggle got the same accuracy (83.3%) and the same answer for 52 of 60 recordings; the 8
    disagreements were all low-confidence ones;
  - the true makam was in the app's top 3 for 97% of them;
  - a recording took about 5 s on a laptop GPU (RTX 3050).
- **Errors are explained.** Unsupported formats, files that are not audio, and recordings shorter than 10 s give a
  clear message.
- **Clips that do not end on the karar fail with the training-time tonic.** The same 60 recordings, each whole and
  cut to 60-second clips, with the tonic from the last ~4 s (`results/cnn train/app_clip_test.csv`):

  | Audio | Tonic right | Accuracy | Accuracy if the tonic were right |
  |---|---|---|---|
  | Whole recording | 100% | 82% | 82% |
  | Last 60 s (ends on the karar) | 98% | 68% | 68% |
  | First 60 s | 18% | 33% | 75% |
  | Middle 60 s | 30% | 30% | 68% |

  Most of the loss on clips comes from the wrong tonic, not from the shorter audio. A first fix did not help:
  picking the tonic the model is most sure about (31–55%). A first run of this test gave somewhat different numbers
  (whole 87%, first 60 s 42%) because of the CREPE variation above.

### 4 December 2026: the tonic search

**From the stored CREPE output**, all recordings of one test fold, with that fold's model. "Cut" leaves out the first
and the last 30-second segment of each recording (no ending, no opening; about 5 segments remain). File:
`results/cnn train/app_tonic_search.csv`.

| | Tonic from the end (before) | Template search only | **App default (`auto`)** | The recording's own tonic |
|---|---|---|---|---|
| Fold 1, cut (settings chosen here) | 32.7% | 75.6% | **74.6%** | 78.7% |
| Fold 1, whole | 81.7% | 80.8% | **82.4%** | 81.7% |
| Fold 0, cut (check) | 35.3% | 70.2% | **69.4%** | 77.9% |
| Fold 0, whole (check) | 79.6% | 76.4% | **78.3%** | 79.6% |

**From the original mp3s**, through the app: the same 60 recordings and clips as above, all three methods on the
same CREPE output. File: `results/cnn train/app_tonic_clips.csv`.

| Audio | Accuracy: end → `auto` | Right makam in top 3: end → `auto` | Tonic right: end → `auto` |
|---|---|---|---|
| First 60 s | 33% → **65%** | 56% → 86% | 18% → 65% |
| Middle 60 s | 28% → **58%** | 54% → 77% | 25% → 70% |
| Last 60 s | 63% → 65% | 95% → 89% | 96% → 88% |
| Whole recording | 82% → 80% | 95% → 93% | 98% → 87% |

So audio cut from the middle of a piece is now right about twice as often. Audio that ends on the karar loses
little, 0–2 points over many recordings (see the table above; with 60 recordings ±5 points is noise).

**Not tested:** recording with the microphone. The browser pane used for testing blocks the microphone. The recorded
audio goes through the same WAV encoder that was tested with a generated melody, but the microphone capture itself
still has to be tried in a normal browser.

## Limits

- **Close makams are still confused.** Muhayyer, neva, hüseyni, beyati and uşşak are often taken for each other, as
  are nihavent and buselik (README, *Next steps*, item 9). Look at all three answers for these.
- **The tonic search can still be wrong**, about 30% of the time on clips. Then the answer is usually wrong too.
- **Short clips are weaker.** The models were trained on 30-second segments of whole recordings. Recordings with
  only 1–3 segments were right less often in the tests (71% vs. about 80%), and below 30 s a segment is padded with
  silence.
- **The tests used one collection only.** All test recordings came from the same YouTube collection. How well it
  works on other recordings, or on a phone recording in a room, has not been measured.
