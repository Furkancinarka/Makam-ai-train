"""Extract mel, linear, pitch and pitch-histogram representations from makam recordings.

Usage:
    python src/feature_extractor.py --data data/Makamlar --out features --workers 12

Each representation lives in its OWN folder, with one sub-folder per makam, so the
representations are never mixed:

    features/mel/<makam>/<recording>_<seg>.npy   (+ .png picture)   224x224 float16 in [0, 1]
    features/linear/<makam>/...                  (+ .png)            224x224 float16 in [0, 1]
    features/pitch/<makam>/...                   (+ .png)            224x224 float16 in [0, 1]
    features/pitch_hist/<makam>/...              (+ .png plot)       1272 float32, sums to 1
    features/manifest.csv                        one row per segment

Array convention: row 0 = lowest frequency / pitch, column = time. PNGs are flipped
vertically so low frequencies are at the bottom, as in a normal spectrogram plot.
Resumable: finished recordings are tracked in features/_done/ and skipped on re-run.
"""
import argparse
import csv
from pathlib import Path

import librosa
import matplotlib
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
REPRESENTATIONS = ("mel", "linear", "pitch", "pitch_hist")
CMAPS = {"mel": "magma", "linear": "magma", "pitch": "inferno"}


class FeatureExtractor:
    """Turns one recording into fixed-size mel / linear / pitch / pitch-histogram features."""

    def __init__(self, sr=22050, segment_sec=30.0, n_fft=2048, hop=512,
                 n_mels=224, img_size=224, fmin=65.0, fmax=2000.0,
                 cents_bins=1272, cents_per_bin=5.0):
        self.sr, self.segment_sec = sr, segment_sec
        self.n_fft, self.hop = n_fft, hop
        self.n_mels, self.img_size = n_mels, img_size
        self.fmin, self.fmax = fmin, fmax
        # Pitch histogram: 1272 bins x 5 cents ~= 5.3 octaves from fmin (MORTY-style resolution).
        self.cents_bins, self.cents_per_bin = cents_bins, cents_per_bin

    # ---------- loading / segmentation ----------
    def load(self, path):
        y, _ = librosa.load(path, sr=self.sr, mono=True)
        return librosa.util.normalize(y)

    def segment(self, y):
        """Non-overlapping segments; a short tail (<half a segment) is dropped."""
        n = int(self.segment_sec * self.sr)
        segs = [y[i:i + n] for i in range(0, len(y), n)]
        return [s for s in segs if len(s) >= n // 2 or len(segs) == 1]

    # ---------- representations ----------
    def _to_image(self, S_db):
        """Resize a (freq, time) dB matrix to img_size x img_size, scaled to [0, 1]."""
        t = np.interp(np.linspace(0, S_db.shape[1] - 1, self.img_size),
                      np.arange(S_db.shape[1]), np.arange(S_db.shape[1]))
        f = np.interp(np.linspace(0, S_db.shape[0] - 1, self.img_size),
                      np.arange(S_db.shape[0]), np.arange(S_db.shape[0]))
        img = S_db[np.round(f).astype(int)][:, np.round(t).astype(int)]
        return ((img - img.min()) / (img.max() - img.min() + 1e-9)).astype(np.float32)

    def mel(self, seg):
        S = librosa.feature.melspectrogram(y=seg, sr=self.sr, n_fft=self.n_fft,
                                           hop_length=self.hop, n_mels=self.n_mels,
                                           fmin=self.fmin, fmax=self.fmax)
        return self._to_image(librosa.power_to_db(S, ref=np.max))

    def linear(self, seg):
        S = np.abs(librosa.stft(seg, n_fft=self.n_fft, hop_length=self.hop)) ** 2
        return self._to_image(librosa.power_to_db(S, ref=np.max))

    def pitch(self, seg):
        """Returns (pitch_image, pitch_histogram).

        pitch_image:     img_size x img_size map, time (columns) x pitch in cents above fmin
                         (rows), the f0 track drawn as a thickened, smoothed line.
        pitch_histogram: 1-D, cents_bins long, normalised to sum 1 (not tonic-aligned).
        """
        # YIN is ~50x faster than pyin; it has no voicing decision, so gate on frame energy.
        f0 = librosa.yin(seg, fmin=self.fmin, fmax=self.fmax, sr=self.sr,
                         frame_length=self.n_fft, hop_length=self.hop)
        rms = librosa.feature.rms(y=seg, frame_length=self.n_fft, hop_length=self.hop)[0]
        n = min(len(f0), len(rms))
        f0, rms = f0[:n], rms[:n]
        # Drop quiet frames and frames stuck at the search ceiling (YIN failure mode).
        ok = (rms > 0.05 * np.percentile(rms, 95)) & np.isfinite(f0) & (f0 < 0.98 * self.fmax)
        cents = 1200.0 * np.log2(f0[ok] / self.fmin)

        bins = np.clip((cents / self.cents_per_bin).astype(int), 0, self.cents_bins - 1)
        hist = np.bincount(bins, minlength=self.cents_bins).astype(np.float32)
        hist /= hist.sum() + 1e-9

        S = self.img_size
        max_cents = 1200.0 * np.log2(self.fmax / self.fmin)
        img = np.zeros((S, S), dtype=np.float32)
        cols = (np.where(ok)[0] * S // max(n, 1)).clip(0, S - 1)
        rows = np.clip(cents / max_cents * (S - 1), 0, S - 1).astype(int)
        img[rows, cols] = 1.0
        img = maximum_filter(img, size=(3, 3))
        img = gaussian_filter(img, sigma=(1.0, 1.0))
        img /= img.max() + 1e-9
        return img.astype(np.float32), hist

    def extract_segment(self, seg):
        p_img, p_hist = self.pitch(seg)
        return {"mel": self.mel(seg), "linear": self.linear(seg),
                "pitch": p_img, "pitch_hist": p_hist}

    # ---------- saving ----------
    def save_segment(self, feats, out_dir, makam, stem):
        """Write .npy + .png for every representation into its own folder."""
        for name in REPRESENTATIONS:
            d = out_dir / name / makam
            d.mkdir(parents=True, exist_ok=True)
            arr = feats[name]
            if name == "pitch_hist":
                np.save(d / f"{stem}.npy", arr.astype(np.float32))
                save_hist_png(arr, d / f"{stem}.png", self.cents_per_bin)
            else:
                np.save(d / f"{stem}.npy", arr.astype(np.float16))
                rgba = matplotlib.colormaps[CMAPS[name]](np.flipud(arr))
                Image.fromarray((rgba[..., :3] * 255).astype(np.uint8)).save(d / f"{stem}.png")

    # ---------- dataset runner ----------
    def process_file(self, path, out_dir):
        """Extract all segments of one recording. Returns manifest rows. Skips finished files."""
        makam, rec_id = path.parent.name, path.stem
        done = out_dir / "_done" / makam / f"{rec_id}.txt"
        if done.exists():
            return [[s, makam, rec_id, int(s[-3:])] for s in done.read_text(encoding="utf-8").splitlines()]
        stems = []
        for k, seg in enumerate(self.segment(self.load(path))):
            stem = f"{rec_id}_{k:03d}"
            self.save_segment(self.extract_segment(seg), out_dir, makam, stem)
            stems.append(stem)
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text("\n".join(stems), encoding="utf-8")
        return [[s, makam, rec_id, int(s[-3:])] for s in stems]

    def run(self, data_dir, out_dir, workers=1):
        data_dir, out_dir = Path(data_dir), Path(out_dir)
        files = sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
        if not files:
            raise SystemExit(f"No audio files found under {data_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        if workers <= 1:
            results = (self.process_file(p, out_dir) for p in files)
        else:
            from concurrent.futures import ProcessPoolExecutor
            ex = ProcessPoolExecutor(workers)
            results = ex.map(_work, [(self, p, out_dir) for p in files], chunksize=1)
        rows = []
        for i, (path, r) in enumerate(zip(files, results), 1):
            rows.extend(r)
            print(f"[{i}/{len(files)}] {path.name}", flush=True)
        with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            # segment = file stem; path = features/<representation>/<makam>/<segment>.npy
            w.writerow(["segment", "makam", "recording", "index"])
            w.writerows(rows)


def save_hist_png(hist, path, cents_per_bin=5.0, title=None):
    fig, ax = plt.subplots(figsize=(2.24, 2.24), dpi=100)
    ax.fill_between(np.arange(len(hist)) * cents_per_bin / 1200.0, hist, color="#2a6f97")
    ax.set_xlabel("octaves above fmin", fontsize=6)
    ax.tick_params(labelsize=5)
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


def _work(args):
    ext, path, out_dir = args
    try:
        return ext.process_file(path, out_dir)
    except Exception as e:  # corrupt file: log and continue
        print(f"FAILED {path}: {e}", flush=True)
        return []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="features")
    ap.add_argument("--segment-sec", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    FeatureExtractor(segment_sec=a.segment_sec).run(a.data, a.out, a.workers)
