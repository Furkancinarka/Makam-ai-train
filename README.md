# Makam-ai-train

Turkish makam classification from audio. This repository holds the feature extraction
for the thesis dataset (20 makams, 2705 recordings, 21677 thirty-second segments) and, later,
the training pipeline.

**Status:** feature extraction is finished. Model training has not started yet.

## What has been done

1. **Dataset.** `Makamlar` (20 makam folders of mp3 recordings, 2705 recordings in total) was
   unpacked into `data/Makamlar/<makam>/` (git-ignored, not in this repo).
2. **Segmentation.** Every recording is resampled to 22.05 kHz mono, peak-normalised and cut
   into non-overlapping 30 s segments (a tail shorter than 15 s is dropped), giving 21677 segments.
3. **Four representations per segment**, each saved as an array (`.npy`) *and* a picture (`.png`),
   each in its **own folder** so they are never mixed:

| Representation | What it is | Array |
|---|---|---|
| `mel` | log-mel spectrogram, 65-2000 Hz | 224x224, float16, [0, 1] |
| `linear` | log-power STFT spectrogram (linear frequency axis) | 224x224, float16, [0, 1] |
| `pitch` | f0 track (YIN) drawn as a smoothed line, time x pitch in cents | 224x224, float16, [0, 1] |
| `pitch_hist` | histogram of f0 in 5-cent bins over ~5.3 octaves above 65 Hz, sums to 1 | 1272, float32 |

   Row 0 is the lowest frequency/pitch and columns are time; the PNGs are flipped so low
   frequencies are at the bottom. The pitch histogram is **not tonic-aligned**.
4. **Representative picture per makam** (below): the segment whose pitch histogram is closest
   (cosine similarity) to the makam's average histogram, i.e. the most typical segment.

### Folder layout

```
features/
  mel/<makam>/<recording>_<seg>.npy|png
  linear/<makam>/<recording>_<seg>.npy|png
  pitch/<makam>/<recording>_<seg>.npy|png
  pitch_hist/<makam>/<recording>_<seg>.npy|png
  manifest.csv        # segment, makam, recording, index  (one row per segment)
docs/representatives/ # the pictures shown below (tracked in git)
```

`features/` and `data/` are git-ignored (about 12 GB of features, ~87k pictures).

### Notes and caveats

- Pitch uses **YIN**, not pyin: pyin would have taken ~15 h on this machine, YIN ~20 min.
  YIN has no voiced/unvoiced decision, so quiet frames (RMS < 5% of the 95th percentile) and
  frames stuck at the 2 kHz search ceiling are dropped. The pitch track is therefore noisier
  than pyin's (octave errors are visible in some segments).
- **Split by recording, never by segment.** All segments of one recording must stay in the same
  fold, otherwise training and test data leak into each other. `manifest.csv` has the
  `recording` column for this.

### Reproduce

```
pip install -r requirements.txt
python src/feature_extractor.py --data data/Makamlar --out features --workers 12
python src/pick_representatives.py
```

## One representative segment per makam

Each picture shows, left to right: mel, linear, pitch and pitch histogram.

### acemaşiran

124 recordings, 1055 segments

![acemaşiran](docs/representatives/acemasiran.png)

### acemkürdi

180 recordings, 1340 segments

![acemkürdi](docs/representatives/acemkurdi.png)

### beyati

185 recordings, 1485 segments

![beyati](docs/representatives/beyati.png)

### buselik

115 recordings, 817 segments

![buselik](docs/representatives/buselik.png)

### ferahnak

84 recordings, 1104 segments

![ferahnak](docs/representatives/ferahnak.png)

### hicaz

122 recordings, 910 segments

![hicaz](docs/representatives/hicaz.png)

### hicazkar

148 recordings, 1091 segments

![hicazkar](docs/representatives/hicazkar.png)

### hüseyni

147 recordings, 1285 segments

![hüseyni](docs/representatives/huseyni.png)

### hüzzam

118 recordings, 942 segments

![hüzzam](docs/representatives/huzzam.png)

### karcığar

145 recordings, 1103 segments

![karcığar](docs/representatives/karcigar.png)

### kürdilihicazkar

125 recordings, 960 segments

![kürdilihicazkar](docs/representatives/kurdilihicazkar.png)

### mahur

161 recordings, 1186 segments

![mahur](docs/representatives/mahur.png)

### muhayyer

124 recordings, 913 segments

![muhayyer](docs/representatives/muhayyer.png)

### neva

124 recordings, 1175 segments

![neva](docs/representatives/neva.png)

### nihavent

120 recordings, 914 segments

![nihavent](docs/representatives/nihavent.png)

### rast

117 recordings, 830 segments

![rast](docs/representatives/rast.png)

### saba

114 recordings, 1078 segments

![saba](docs/representatives/saba.png)

### segah

131 recordings, 1146 segments

![segah](docs/representatives/segah.png)

### suzinak

154 recordings, 1113 segments

![suzinak](docs/representatives/suzinak.png)

### uşşak

167 recordings, 1230 segments

![uşşak](docs/representatives/ussak.png)
