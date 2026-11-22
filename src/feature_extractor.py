"""Extract mel, linear and pitch representations from makam audio recordings.

Usage:
    python src/feature_extractor.py --data data --out features
Expected layout: data/<makam_name>/<recording>.(wav|mp3|flac|ogg)
Output:          features/<makam_name>/<recording>_<segment>.npz
                 features/manifest.csv  (one row per segment, with recording id)
"""
import argparse
import csv
from pathlib import Path

import librosa
import numpy as np

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


class FeatureExtractor:
    """Turns one recording into fixed-size mel / linear / pitch features."""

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
        """Returns (pitch_spectrogram, pitch_histogram).

        pitch_spectrogram: img_size x img_size image, time x pitch(cents above fmin).
        pitch_histogram:   1-D, cents_bins long, normalised to sum 1 (tonic-independent
                           alignment is left to the model / later preprocessing).
        """
        f0, voiced, _ = librosa.pyin(seg, fmin=self.fmin, fmax=self.fmax, sr=self.sr,
                                     frame_length=self.n_fft, hop_length=self.hop)
        ok = voiced & np.isfinite(f0)
        cents = 1200.0 * np.log2(f0[ok] / self.fmin)
        bins = np.clip((cents / self.cents_per_bin).astype(int), 0, self.cents_bins - 1)

        hist = np.bincount(bins, minlength=self.cents_bins).astype(np.float32)
        hist /= hist.sum() + 1e-9

        spec = np.zeros((self.cents_bins, len(f0)), dtype=np.float32)
        spec[np.clip((1200.0 * np.log2(f0[ok] / self.fmin) / self.cents_per_bin).astype(int),
                     0, self.cents_bins - 1), np.where(ok)[0]] = 1.0
        spec = np.log1p(spec)  # sparse track image; resize keeps it as a pitch-vs-time map
        return self._to_image(spec[::-1]), hist

    def extract_segment(self, seg):
        p_img, p_hist = self.pitch(seg)
        return {"mel": self.mel(seg), "linear": self.linear(seg),
                "pitch": p_img, "pitch_hist": p_hist}

    # ---------- dataset runner ----------
    def run(self, data_dir, out_dir):
        data_dir, out_dir = Path(data_dir), Path(out_dir)
        files = sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
        if not files:
            raise SystemExit(f"No audio files found under {data_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, path in enumerate(files, 1):
            makam = path.parent.name
            rec_id = path.stem
            (out_dir / makam).mkdir(exist_ok=True)
            for k, seg in enumerate(self.segment(self.load(path))):
                out = out_dir / makam / f"{rec_id}_{k:03d}.npz"
                np.savez_compressed(out, **self.extract_segment(seg))
                rows.append([str(out.relative_to(out_dir)), makam, rec_id, k])
            print(f"[{i}/{len(files)}] {path.name}")
        with open(out_dir / "manifest.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "makam", "recording", "segment"])
            w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="features")
    ap.add_argument("--segment-sec", type=float, default=30.0)
    a = ap.parse_args()
    FeatureExtractor(segment_sec=a.segment_sec).run(a.data, a.out)
