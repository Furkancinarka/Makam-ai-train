"""Results per whole recording, from the saved per-segment outputs of the grid (no retraining).

Every 30-second segment of a test recording gets a prediction. A recording has one makam, so its segments are
combined into one answer:
  soft vote  = average the class probabilities of all its segments, take the most likely makam (test_prob.npy)
  hard vote  = the makam predicted for most of its segments; ties go to the higher average probability
               (only test_pred.npy is needed, so it also works for runs saved before test_prob.npy existed)

Input: run folders with test_idx.npy and test_prob.npy / test_pred.npy, given as folders or as the notebook's
results.zip (read directly, no unpacking). Output (in --out):
  per_recording.csv              one row per run: segment- and recording-level accuracy / macro F1 / P / R
  per_recording_predictions.csv  one row per (run, test recording): true makam, both votes, segments, confidence

Examples
    python src/per_recording.py --runs results.zip                     # Kaggle version output, downloaded
    python src/per_recording.py --runs /kaggle/working/runs --data-dir /kaggle/input/.../bitirme2 --out runs
"""
import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

NAME = re.compile(r"^(?P<model>.+)_(?P<data>mel|linear|pitch3|pitch)_(?P<approach>ssl_sup20|ssl_sup|sup20|sup|semirec|semi)_fold(?P<fold>\d)$")


def find_runs(sources):
    """Yield (run name, {file name: loader}) for every run folder that has test_idx.npy."""
    for src in sources:
        src = Path(src)
        if src.suffix == ".zip":
            z = zipfile.ZipFile(src)
            names = set(z.namelist())
            for n in sorted(names):
                if n.endswith("/test_idx.npy") and "/archive/" not in "/" + n:
                    d = n.rsplit("/", 1)[0]
                    files = {f: (lambda p=f"{d}/{f}": z.read(p)) for f in
                             ("test_idx.npy", "test_prob.npy", "test_pred.npy", "result.json") if f"{d}/{f}" in names}
                    yield d.rsplit("/", 1)[-1], files
        else:
            for p in sorted(src.rglob("test_idx.npy")):
                if "archive" in p.parts:
                    continue
                files = {f: (lambda q=p.parent / f: q.read_bytes()) for f in
                         ("test_idx.npy", "test_prob.npy", "test_pred.npy", "result.json") if (p.parent / f).exists()}
                yield p.parent.name, files


def load_npy(b):
    return np.load(io.BytesIO(b), allow_pickle=False)


def scores(t, p, prefix):
    return {f"{prefix}_acc": float((t == p).mean()),
            f"{prefix}_macro_f1": float(f1_score(t, p, average="macro")),
            f"{prefix}_macro_precision": float(precision_score(t, p, average="macro", zero_division=0)),
            f"{prefix}_macro_recall": float(recall_score(t, p, average="macro", zero_division=0))}


def evaluate_run(name, files, rec_of, y, n_cls):
    idx = load_npy(files["test_idx.npy"]())
    prob = load_npy(files["test_prob.npy"]()).astype(np.float32) if "test_prob.npy" in files else None
    pred = load_npy(files["test_pred.npy"]()) if "test_pred.npy" in files else prob.argmax(1)
    m = NAME.match(name)
    info = m.groupdict() if m else {"model": "?", "data": "?", "approach": "?", "fold": -1}
    if "result.json" in files:
        a = json.loads(files["result.json"]())["args"]
        info = {k: a[k] for k in ("model", "data", "approach", "fold")}
    t = y[idx]
    df = pd.DataFrame({"rec": rec_of[idx], "true": t, "pred": pred})
    df["hit"] = df.pred == df.true
    recs = df.groupby("rec", sort=True)
    true_rec = recs.true.first().to_numpy()
    # hard vote: most frequent prediction per recording (ties -> higher mean probability, else lowest class id)
    counts = np.zeros((recs.ngroups, n_cls))
    gi = recs.ngroup().to_numpy()
    np.add.at(counts, (gi, pred), 1)
    tie_break = np.zeros_like(counts)
    if prob is not None:
        np.add.at(tie_break, gi, prob)
        tie_break /= counts.sum(1, keepdims=True)
    hard = np.argmax(counts + 1e-3 * tie_break, 1)
    row = {"name": name, **info, "n_segments": len(idx), "n_recordings": recs.ngroups}
    row.update(scores(t, pred, "seg"))
    row.update(scores(true_rec, hard, "rec_vote"))
    out = pd.DataFrame({"name": name, "recording": recs.true.first().index, "true": true_rec,
                        "n_segments": recs.size().to_numpy(), "segments_correct": recs.hit.sum().to_numpy(),
                        "pred_vote": hard})
    if prob is not None:
        mean_prob = np.zeros((recs.ngroups, n_cls))
        np.add.at(mean_prob, gi, prob)
        mean_prob /= counts.sum(1, keepdims=True)
        soft = mean_prob.argmax(1)
        row.update(scores(true_rec, soft, "rec_soft"))
        out["pred_soft"] = soft
        out["confidence_soft"] = mean_prob.max(1).round(4)
    return row, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run folders' parent dir(s) and/or results.zip file(s)")
    ap.add_argument("--data-dir", default="kaggle_dataset_v2", help="folder with folds.csv, labels.npy, makams.txt")
    ap.add_argument("--out", default="results/cnn train")
    a = ap.parse_args()

    data = Path(a.data_dir)
    folds = pd.read_csv(data / "folds.csv")
    rec_of = folds.recording.to_numpy()
    y = np.load(data / "labels.npy")
    n_cls = int(y.max()) + 1
    makams = (data / "makams.txt").read_text(encoding="utf-8").split() if (data / "makams.txt").exists() else None

    rows, preds, seen = [], [], set()
    for name, files in find_runs(a.runs):
        if name in seen:           # the same run in several sources: keep the first
            continue
        seen.add(name)
        row, out = evaluate_run(name, files, rec_of, y, n_cls)
        if "result.json" in files:   # sanity check: same segment-level score as during training
            r = json.loads(files["result.json"]())
            assert abs(r["test_macro_f1"] - row["seg_macro_f1"]) < 1e-3, (name, r["test_macro_f1"], row["seg_macro_f1"])
        rows.append(row); preds.append(out)
    if not rows:
        raise SystemExit("no run folders with test_idx.npy found in " + " ".join(a.runs))

    res = pd.DataFrame(rows).sort_values(["data", "model", "approach", "fold"])
    pr = pd.concat(preds)
    if makams:
        for c in ("true", "pred_vote", "pred_soft"):
            if c in pr:
                pr[c] = pr[c].map(lambda i: makams[int(i)] if pd.notna(i) else "")  # "" = run without probabilities
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(out / "per_recording.csv", index=False)
    pr.to_csv(out / "per_recording_predictions.csv", index=False)

    cols = [c for c in ("seg_macro_f1", "rec_vote_macro_f1", "rec_soft_macro_f1") if c in res]
    summary = res.groupby(["data", "model", "approach"])[cols].agg(["mean", "std"]).round(3)
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", None)
    print(len(res), "runs,", int(res.n_recordings.sum()), "test recordings in total")
    print(summary)
    print("wrote", out / "per_recording.csv", "and", out / "per_recording_predictions.csv")


if __name__ == "__main__":
    main()
