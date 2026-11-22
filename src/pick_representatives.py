"""Pick one representative segment per makam and render a 4-panel picture for the README.

Representative = the segment whose pitch histogram is closest (cosine similarity) to the
makam's average pitch histogram, i.e. the most "typical" segment of that makam.

Usage:  python src/pick_representatives.py --features features --out docs/representatives
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLUG = str.maketrans("şıçğüöâîûŞİÇĞÜÖ", "sicguoaiuSICGUO")


def slug(name):
    return name.translate(SLUG)


def main(features, out):
    features, out = Path(features), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_makam = defaultdict(list)
    with open(features / "manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_makam[r["makam"]].append(r)

    chosen = []
    for makam, rows in sorted(by_makam.items()):
        H = np.stack([np.load(features / "pitch_hist" / makam / f"{r['segment']}.npy") for r in rows])
        mean = H.mean(0)
        sim = (H @ mean) / (np.linalg.norm(H, axis=1) * np.linalg.norm(mean) + 1e-9)
        best = rows[int(sim.argmax())]
        chosen.append((makam, best))

        fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
        for a, name in zip(ax[:3], ("mel", "linear", "pitch")):
            img = np.load(features / name / makam / f"{best['segment']}.npy").astype(np.float32)
            a.imshow(img, origin="lower", aspect="auto", cmap="inferno" if name == "pitch" else "magma")
            a.set_title(name, fontsize=11)
            a.set_xlabel("time", fontsize=8)
            a.set_ylabel("pitch" if name == "pitch" else "frequency", fontsize=8)
            a.set_xticks([]), a.set_yticks([])
        h = np.load(features / "pitch_hist" / makam / f"{best['segment']}.npy")
        ax[3].fill_between(np.arange(len(h)) * 5 / 1200.0, h, color="#2a6f97")
        ax[3].set_title("pitch histogram", fontsize=11)
        ax[3].set_xlabel("octaves above 65 Hz", fontsize=8)
        ax[3].set_yticks([])
        fig.suptitle(f"{makam}  -  {best['recording']}  (segment {best['index']})", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{slug(makam)}.png", dpi=90)
        plt.close(fig)
        print(makam, best["segment"])

    with open(out / "representatives.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["makam", "image", "segment"])
        for makam, b in chosen:
            w.writerow([makam, f"{slug(makam)}.png", b["segment"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--out", default="docs/representatives")
    a = ap.parse_args()
    main(a.features, a.out)
