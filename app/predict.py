"""Guess the makam of one audio file with the trained pitch CNNs.

The audio goes through the same steps as the training data (kod/makam_veri.py and src/export_features.py, imported,
not copied): 16 kHz mono, silence trimmed, peak-normalised, 16-bit; up to 10 segments of 30 s spread over the
recording, the last one ending at the end; CREPE pitch per segment; per segment a tonic-aligned 160 x 30 pitch image
(one pitch-class histogram per second), scaled to 0..255. Each model scores every segment; the probabilities are
averaged over the segments (soft vote, as in finding 12) and over the models (the 5 fold models of one network by
default).

The tonic (added 4 Dec). Training took it from the last ~4 s of each recording, where the final note (karar) is. Audio
from outside the collection is often cut before the end, and then that tonic is mostly wrong. So by default the tonic
is not taken from the end: the pitch-class distribution of the whole clip is compared, at every possible tonic (160
steps of 7.5 cents), with the average distribution of each of the 20 makams (app/makam_templates.npy, from the
training data). The 12 best-matching tonics are kept, the models score the audio once for each, and the results are
averaged, weighted by how well each tonic matched (exp(-(distance - best) / 0.2)). If the tonic from the last ~4 s
matches the templates almost as well as the best tonic (distance at most 0.02 above it), the audio most likely ends
on the karar, and that tonic is used alone, as in training (tonic="auto", the default). The settings were chosen on
fold 1 and checked on fold 0 (app/README.md). tonic="end": always the training-time method; "templates": always the
search.

    python app/predict.py some_recording.mp3 [--model efficientnet_b0] [--weights weights]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kod"), str(ROOT / "src")]
import librosa  # noqa: E402
import makam_veri as mv  # noqa: E402
from train_cnn import Net  # noqa: E402

# class order of the training labels (kaggle_dataset_v2/makams.txt = sorted makam folder names)
MAKAMS = ["acemaşiran", "acemkürdi", "beyati", "buselik", "ferahnak", "hicaz", "hicazkar", "hüseyni", "hüzzam",
          "karcığar", "kürdilihicazkar", "mahur", "muhayyer", "neva", "nihavent", "rast", "saba", "segah", "suzinak",
          "uşşak"]
# trained models: weights/ (in git: the five EfficientNet-B0 pitch models) or the full Kaggle output
WEIGHTS = ROOT / "weights" if (ROOT / "weights").exists() else ROOT / "runs_session3" / "runs"
TEMPLATES = Path(__file__).resolve().parent / "makam_templates.npy"   # (20, 160), class order = MAKAMS
TONIC_CANDIDATES, TONIC_TAU, END_GAP = 12, 0.2, 0.02
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MIN_SECONDS = 10.0


def load_audio(path, with_offset=False):
    """As kod/makam_veri.py _donustur: 16 kHz mono, trim (60 dB), peak 0.95, stored as 16-bit -> float32.
    with_offset: also return how many seconds of silence were trimmed from the start (for the page's playback)."""
    try:
        y, _ = librosa.load(path, sr=mv.SR, mono=True, res_type="soxr_hq")
    except Exception as e:
        raise ValueError("could not read this file as audio; please use mp3, wav, flac or ogg") from e
    y, kept = librosa.effects.trim(y, top_db=60)
    if len(y) == 0 or np.abs(y).max() == 0:
        raise ValueError("the recording is silent")
    y = 0.95 * y / np.abs(y).max()
    y = (np.round(np.clip(y, -1, 1) * 32767).astype(np.int16) / 32768.0).astype(np.float32)  # PCM_16 FLAC
    return (y, float(kept[0]) / mv.SR) if with_offset else y


def segments(y):
    """As makam_veri.segment + segment_yukle: start times and 30 s pieces, zero-padded at the end."""
    n = int(mv.SEGMENT_SN * mv.SR)
    starts = mv.segment_baslangiclari(round(len(y) / mv.SR, 2))
    out = []
    for b in starts:
        s = y[int(round(b, 2) * mv.SR):][:n]
        out.append(np.pad(s, (0, n - len(s))))
    return starts, out


def crepe(segs, device, on_segment=None):
    """As makam_veri.perde: CREPE full, hop 320, 50-1000 Hz, weighted argmax, periodicity median-filtered (3).
    on_segment(i): called before segment i (0-based) is analysed."""
    import torchcrepe
    f0s, confs = [], []
    for i, s in enumerate(segs):
        if on_segment:
            on_segment(i)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device != "cpu"):
            f0, per = torchcrepe.predict(torch.from_numpy(s)[None], mv.SR, mv.CREPE["hop"], mv.CREPE["fmin"],
                                         mv.CREPE["fmax"], model=mv.CREPE["model"], return_periodicity=True,
                                         decoder=torchcrepe.decode.weighted_argmax, batch_size=2048, device=device)
            per = torchcrepe.filter.median(per.float(), 3)
        f0s.append(f0[0].float().cpu().numpy())
        confs.append(per[0].float().cpu().numpy().astype(np.float16).astype(np.float32))  # stored as float16
    return f0s, confs


def tonic(f0s, confs, starts):
    """As makam_veri.histogram_hesapla: tonic from the last segment, octave set by the recording's median pitch."""
    last = int(np.argmax(starts))
    t = mv.tonik_bul(f0s[last], confs[last])
    c = np.concatenate([mv.cent_egrisi(f, g, 440.0) for f, g in zip(f0s, confs)])
    c = c[np.isfinite(c)]
    if len(c) and np.isfinite(t):
        t *= 2.0 ** np.floor((np.median(c) - 1200 * np.log2(t / 440.0)) / 1200)
    return t


def pitch_images(f0s, confs, tonic_hz):
    """As export_features.export_pitch: (segments, 160, 30) uint8."""
    pt = np.zeros((len(f0s), 160, 30), np.uint8)
    for i, (f, g) in enumerate(zip(f0s, confs)):
        z = mv.perde_zaman(f, g, tonic_hz)[:, :30]
        pt[i, :, :z.shape[1]] = np.round(z / max(float(z.max()), 1e-9) * 255).astype(np.uint8)
    return pt


def tonic_candidates(f0s, confs, templates, k=TONIC_CANDIDATES):
    """The k tonics (Hz, one octave above A3..A4) whose tonic-aligned pitch-class distribution of the whole clip is
    closest (city-block distance) to one of the makam templates. Returns ([(tonic_hz, distance)] best first, and
    the distance for every tonic, (160,), index j = j * 7.5 cents above A)."""
    pa = np.mean([mv.perde_histogramlari(f, g, 440.0)[0] for f, g in zip(f0s, confs)], 0)   # measured from A4
    if pa.sum() == 0:
        return [], None
    shifted = np.stack([np.roll(pa, -j) for j in range(160)])                 # row j: tonic j * 7.5 cents above A
    d = np.abs(shifted[:, None, :] - templates[None]).sum(2).min(1)            # (160,) best makam per tonic
    best = np.argsort(d)[:k]
    return [(440.0 * 2 ** (j * mv.BIN_CENT / 1200), float(d[j])) for j in best], d


def template_gap(t, d):
    """How much worse tonic t (Hz) matches the templates than the best tonic (nearest 7.5-cent step)."""
    j = int(round(1200 * np.log2(t / 440.0) / mv.BIN_CENT)) % 160
    return float(d[j] - d.min())


def images_for_tonics(f0s, confs, tonics):
    """pitch_images(f0s, confs, t) for each t in tonics -> (len(tonics), segments, 160, 30) uint8, identical to it,
    but faster: the cent curves are computed once, relative to 440 Hz, and only shifted per tonic."""
    n = int(1.0 * mv.SR / mv.CREPE["hop"])
    wins = [[mv.cent_egrisi(f[i:i + n], g[i:i + n], 440.0) for i in range(0, len(f) - n + 1, n)][:30]
            for f, g in zip(f0s, confs)]
    k = np.exp(-0.5 * np.arange(-3, 4) ** 2)
    k /= k.sum()
    out = np.zeros((len(tonics), len(f0s), 160, 30), np.uint8)
    for a, t in enumerate(tonics):
        shift = 1200 * np.log2(t / 440.0)
        for b, ws in enumerate(wins):
            z = np.zeros((160, len(ws)))
            for j, c in enumerate(ws):
                c = c[np.isfinite(c)] - shift + mv.BIN_CENT / 2
                h = np.histogram(c % 1200, bins=160, range=(0, 1200))[0].astype(np.float32)
                h = np.convolve(np.r_[h[-3:], h, h[:3]], k, "valid")             # as makam_veri._yumusat
                z[:, j] = h / max(h.sum(), 1e-9)
            out[a, b, :, :z.shape[1]] = np.round(z / max(float(z.max()), 1e-9) * 255).astype(np.uint8)
    return out


def drawing_data(f0s, confs, starts, tonic_hz, offset=0.0, step=5):
    """What the page draws; not used for the prediction. The melody of each segment in cents above the tonic (one
    value per step x 20 ms, None = no clear pitch) and the pitch-class distribution of the whole recording (160 bins
    of 7.5 cents, bin 0 = tonic). The tonic is moved by whole octaves to lie just below the median pitch."""
    c = np.concatenate([mv.cent_egrisi(f, g, tonic_hz) for f, g in zip(f0s, confs)])
    c = c[np.isfinite(c)]
    if len(c):
        tonic_hz *= 2.0 ** np.floor(np.median(c) / 1200)
    melody = []
    for f, g in zip(f0s, confs):
        z = mv.cent_egrisi(f, g, tonic_hz)
        z = z[:len(z) // step * step].reshape(-1, step)
        ok = np.isfinite(z).sum(1) * 2 > step                       # more than half of the frames have a pitch
        melody.append([round(float(np.nanmedian(r))) if k else None for r, k in zip(z, ok)])
    pcd = np.mean([mv.perde_histogramlari(f, g, tonic_hz)[0] for f, g in zip(f0s, confs)], 0)
    return {
        "tonic_hz": round(float(tonic_hz), 1),
        "starts": [round(float(b) + offset, 2) for b in starts],    # seconds in the uploaded file
        "segment_s": mv.SEGMENT_SN,
        "step_s": step * mv.CREPE["hop"] / mv.SR,
        "melody": melody,
        "pcd": [round(float(v), 5) for v in pcd],
    }


def note_name(hz):
    midi = 69 + 12 * np.log2(hz / 440.0)
    k = int(round(midi))
    return f"{NOTE_NAMES[k % 12]}{k // 12 - 1} {100 * (midi - k):+.0f} cents"


class MakamModel:
    def __init__(self, model="efficientnet_b0", weights=WEIGHTS, folds=(0, 1, 2, 3, 4),
                 device=None, tonic="auto"):
        self.tonic_method = tonic
        self.templates = np.load(TEMPLATES)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.nets = []
        for f in folds:
            p = Path(weights) / f"{model}_pitch_sup_fold{f}" / "model.pt"
            if not p.exists():
                raise FileNotFoundError(f"{p} not found (the weights are in the Kaggle output, not in git)")
            net = Net(model, len(MAKAMS), pretrained=False, img_size=224, in_hw=(160, 30))
            net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            self.nets.append(net.eval().to(self.device))
        self.model, self.folds = model, tuple(folds)
        self.progress = {"stage": "idle"}               # read by the page while an analysis runs

    def warm_up(self):
        """One silent segment through CREPE and the models, so that the first recording does not wait for loading."""
        crepe([np.zeros(int(mv.SEGMENT_SN * mv.SR), np.float32)], self.device)
        self.segment_probs(np.zeros((1, 160, 30), np.uint8))

    @torch.no_grad()
    def segment_probs(self, images):
        """(models, segments, classes) probabilities for uint8 pitch images (segments, 160, 30)."""
        x = torch.from_numpy(images).to(self.device).float().unsqueeze(1) / 255.0   # as train_cnn.batch
        return torch.stack([torch.softmax(n(x).float(), 1) for n in self.nets]).cpu().numpy()

    def predict(self, path, top=3):
        t0 = time.perf_counter()
        self.progress = {"stage": "audio"}
        y, offset = load_audio(path, with_offset=True)
        seconds = len(y) / mv.SR
        if seconds < MIN_SECONDS:
            raise ValueError(f"only {seconds:.1f} s of sound after trimming silence; at least {MIN_SECONDS:.0f} s "
                             "are needed (the models were trained on 30-second segments)")
        starts, segs = segments(y)
        f0s, confs = crepe(segs, self.device, lambda i: setattr(
            self, "progress", {"stage": "pitch", "segment": i + 1, "segments": len(segs)}))
        self.progress = {"stage": "makam"}
        r = self.score(f0s, confs, starts, top)
        r["drawing"] = drawing_data(f0s, confs, starts, r["tonic_hz"], offset)
        r.update(seconds=round(seconds, 1), time_s=round(time.perf_counter() - t0, 1))
        return r

    def score(self, f0s, confs, starts, top=3, tonic_method=None):
        """Makam probabilities from the CREPE output of the segments (see the module docstring)."""
        method = tonic_method or self.tonic_method
        t_end = tonic(f0s, confs, starts)
        cands, d_all = tonic_candidates(f0s, confs, self.templates)
        if method == "end" or (method == "auto" and np.isfinite(t_end) and d_all is not None
                               and template_gap(t_end, d_all) <= END_GAP):
            if not np.isfinite(t_end):
                raise ValueError("no clear melody found at the end of the recording, so the tonic (karar) is unknown")
            cands, w = [(t_end, 0.0)], np.ones(1)
        else:
            if not cands:
                raise ValueError("no clear melody found in the recording, so the tonic cannot be found")
            d = np.array([c[1] for c in cands])
            w = np.exp(-(d - d.min()) / TONIC_TAU)
        images = images_for_tonics(f0s, confs, [c[0] for c in cands])          # (tonics, segments, 160, 30)
        nt, ns = images.shape[:2]
        p = self.segment_probs(images.reshape(nt * ns, 160, 30)).reshape(len(self.nets), nt, ns, -1)
        p = p.mean(0)                                       # mean over models -> (tonics, segments, classes)
        per_tonic = p.mean(1)                               # soft vote over segments
        prob = (w[:, None] * per_tonic).sum(0) / w.sum()    # weighted over the tonic candidates
        order = np.argsort(-prob)
        best = int(np.argmax(w * per_tonic[:, order[0]]))   # the tonic candidate that supports the answer most
        t = cands[best][0]
        p = p[best][None]                                   # segment votes shown for that tonic
        return {
            "top": [{"makam": MAKAMS[i], "confidence": float(prob[i])} for i in order[:top]],
            "all": {MAKAMS[i]: float(prob[i]) for i in order},
            "segments": len(f0s),
            "segment_votes": [MAKAMS[i] for i in p.mean(0).argmax(1)],
            "tonic_hz": round(float(t), 1),
            "tonic_note": note_name(t),
            "tonic_method": "from the end of the recording" if len(cands) == 1 else
                            f"by matching the 20 makam templates ({len(cands)} candidates)",
            "tonic_weight": float(w[best] / w.sum()),
            "voiced": float(np.mean([((g > mv.GUVEN) & (f > 0)).mean() for f, g in zip(f0s, confs)])),
            "models": f"{self.model}, folds {','.join(map(str, self.folds))}",
            "device": self.device,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--model", default="efficientnet_b0", choices=["efficientnet_b0", "resnet18", "custom"])
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--tonic", default="auto", choices=["auto", "templates", "end"],
                    help="auto (default) = end tonic if it fits the makam templates, else search; templates = always "
                         "search; end = always from the last ~4 s, as in training")
    a = ap.parse_args()
    m = MakamModel(a.model, a.weights, [int(f) for f in a.folds.split(",")], tonic=a.tonic)
    r = m.predict(a.audio)
    for k in r["top"]:
        print(f"{k['makam']:<16} {100 * k['confidence']:5.1f}%")
    print(f"{r['seconds']} s, {r['segments']} segments, tonic {r['tonic_hz']} Hz ({r['tonic_note']}), "
          f"{r['time_s']} s on {r['device']}")


if __name__ == "__main__":
    main()
