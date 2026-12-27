"""Export compact, audio-free training arrays from Denli's pipeline (kod/makam_veri.py outputs).

Run this ON THE MACHINE THAT HAS THE PIPELINE OUTPUTS (~/makam_veri or $MAKAM_VERI) after
`python makam_veri.py hepsi` has finished (segmentler.csv, ses16k/*.flac, f0/, perde_ozet.npz).
No audio is written to the output, so the folder can be uploaded to Kaggle.

    python export_features.py --out kaggle_dataset_v2 [--workers 8]

Output (N = number of segments, same order as segmentler.csv):
    mel.npy        (N, 128, 375)  uint8   log-mel, 80 dB range, time pooled x4 (80 ms/frame)
    linear.npy     (N, 512, 375)  uint8   log-STFT 0-4 kHz, freq pooled x2 (7.8 Hz/bin), time x4
    pitch.npy      (N, 160, 30)   uint8   tonic-aligned pitch-class histogram per 1 s window
                                          (perde_zaman), scaled per segment to 0..255
    pitch3.npy     (N, 3, 160, 30) uint8  (added 3 Dec, --stage pitch3) the same, but over 3 octaves around the
                                          tonic, one octave per channel (below / first above / second above)
    pcd.npy        (N, 160) float32       whole-segment pitch-class distribution (sums to 1)
    pd.npy         (N, 480) float32       whole-segment 3-octave pitch distribution (sums to 1)
    labels.npy     (N,)  int64            class index (sorted makam names), makams.txt
    folds.csv      segment, makam, recording, grup, fold   (Denli's recording-level folds)
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
for cand in (here, here.parent / "kod", here / "kod"):
    if (cand / "makam_veri.py").exists():
        sys.path.insert(0, str(cand))
        break
import makam_veri as mv  # noqa: E402


def _u8(db):
    """dB in [-80, 0] -> 0..255."""
    return np.round((np.clip(db, -80.0, 0.0) + 80.0) / 80.0 * 255.0).astype(np.uint8)


def _spectrograms(arg):
    dosya, bas = arg
    y = mv.segment_yukle(dosya, bas)
    m = mv.mel_spektrogram(y)[:, :1500]                       # (128, 1500)
    l = mv.lineer_spektrogram(y)[:1024, :1500]                # (1024, 1500)
    m = m.reshape(128, 375, 4).mean(2)
    l = l.reshape(512, 2, 375, 4).mean((1, 3))
    ok = bool(np.isfinite(m).all() and np.isfinite(l).all())
    return _u8(np.nan_to_num(m, nan=-80.0)), _u8(np.nan_to_num(l, nan=-80.0)), ok


def export_common(s, out):
    makams = sorted(s.makam.unique())
    np.save(out / "labels.npy", s.makam.map({m: i for i, m in enumerate(makams)}).to_numpy(np.int64))
    (out / "makams.txt").write_text("\n".join(makams), encoding="utf-8")
    pd.DataFrame({"segment": s.segment_id, "makam": s.makam, "recording": s.kayit_id, "grup": s.grup,
                  "fold": s.fold}).to_csv(out / "folds.csv", index=False, encoding="utf-8")
    (out / "v2.txt").write_text("features exported from Denli's pipeline", encoding="utf-8")


def export_spectro(s, out, workers):
    N = len(s)
    mel = np.lib.format.open_memmap(out / "mel.npy", "w+", np.uint8, (N, 128, 375))
    lin = np.lib.format.open_memmap(out / "linear.npy", "w+", np.uint8, (N, 512, 375))
    bad = []
    with ProcessPoolExecutor(workers) as ex:
        for i, (m, l, ok) in enumerate(ex.map(_spectrograms, zip(s.dosya, s.bas_sn), chunksize=16)):
            mel[i], lin[i] = m, l
            if not ok:
                bad.append(s.segment_id[i])
            if (i + 1) % 1000 == 0 or i + 1 == N:
                print(f"  spectrograms {i + 1}/{N}", flush=True)
    mel.flush(); lin.flush()
    print(f"mel + linear done | bad spectrograms: {len(bad)}")


def export_pitch(s, out):
    N = len(s)
    ids, f0, g = mv.f0_yukle()
    po = np.load(mv.VERI / "perde_ozet.npz", allow_pickle=True)
    assert (ids == s.segment_id.to_numpy()).all() and (po["segment_id"].astype(str) == ids.astype(str)).all(),         "f0 / perde_ozet / segmentler.csv are not in the same order"
    tonik = po["tonik_hz"]
    pt = np.zeros((N, 160, 30), np.uint8)
    for i in range(N):
        if np.isfinite(tonik[i]):
            z = mv.perde_zaman(f0[i], g[i], tonik[i])[:, :30]
            pt[i, :, :z.shape[1]] = np.round(z / max(float(z.max()), 1e-9) * 255).astype(np.uint8)
    np.save(out / "pitch.npy", pt)
    np.save(out / "pcd.npy", po["pcd"].astype(np.float32))
    np.save(out / "pd.npy", po["pd"].astype(np.float32))
    print(f"pitch done | no tonic found: {(~np.isfinite(tonik)).sum()}")


def _pitch3(arg):
    """One segment -> (3, 160, 30): per 1 s window the 3-octave pitch distribution (PD, -1200..2400 cents from the
    tonic, 7.5-cent bins), split into octaves as channels: below the tonic, first and second octave above."""
    f0, g, t = arg
    out = np.zeros((3, 160, 30), np.float32)
    if not np.isfinite(t):
        return out
    n = int(1.0 * mv.SR / mv.CREPE["hop"])
    for j, i in enumerate(range(0, len(f0) - n + 1, n)):
        if j == 30:
            break
        out[:, :, j] = mv.perde_histogramlari(f0[i:i + n], g[i:i + n], t)[1].reshape(3, 160)
    return out


def export_pitch3(s, out, workers):
    """pitch3.npy (N, 3, 160, 30) uint8: like pitch.npy, but the octave is kept (as 3 channels). Channel 1 is the
    octave of pitch.npy; summing the channels gives back (about) the one-octave image. Scaled per segment to 0..255
    over all 3 channels together, so the channels keep their relative weight."""
    N = len(s)
    ids, f0, g = mv.f0_yukle()
    po = np.load(mv.VERI / "perde_ozet.npz", allow_pickle=True)
    assert (ids == s.segment_id.to_numpy()).all() and (po["segment_id"].astype(str) == ids.astype(str)).all()
    tonik = po["tonik_hz"]
    pt = np.lib.format.open_memmap(out / "pitch3.npy", "w+", np.uint8, (N, 3, 160, 30))
    with ProcessPoolExecutor(workers) as ex:
        for i, z in enumerate(ex.map(_pitch3, zip(f0, g, tonik), chunksize=32)):
            pt[i] = np.round(z / max(float(z.max()), 1e-9) * 255).astype(np.uint8)
            if (i + 1) % 2000 == 0 or i + 1 == N:
                print(f"  pitch3 {i + 1}/{N}", flush=True)
    pt.flush()
    print(f"pitch3 done | no tonic found: {(~np.isfinite(tonik)).sum()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="kaggle_dataset_v2")
    ap.add_argument("--workers", type=int, default=mv.ISCI)
    ap.add_argument("--stage", choices=["spectro", "pitch", "pitch3", "all"], default="all",
                    help="spectro = mel/linear (no pitch needed); pitch = needs f0/ and perde_ozet.npz; "
                         "pitch3 = only the 3-octave pitch images (added 3 Dec, not part of 'all')")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(mv.VERI / "segmentler.csv")
    if a.stage == "pitch3":
        export_pitch3(s, out, a.workers)
        return print("done ->", out / "pitch3.npy")
    export_common(s, out)
    if a.stage in ("spectro", "all"):
        export_spectro(s, out, a.workers)
    if a.stage in ("pitch", "all"):
        export_pitch(s, out)
    print("done ->", out)


if __name__ == "__main__":
    main()
