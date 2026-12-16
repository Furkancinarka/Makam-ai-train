"""Run the whole CNN grid with a time budget; safe to stop and trigger again.

Grid = 3 models x 3 data types x 2 approaches x 5 folds = 90 runs (fold is the outer loop,
so complete folds appear first). Finished runs are skipped; a run cut off by the budget is
checkpointed after its last finished epoch and continues from there next time.

Examples
    python src/run_grid.py --budget-hours 11                       # one GPU
    CUDA_VISIBLE_DEVICES=0 python src/run_grid.py --shard 0/2 &    # two GPUs, two processes
    CUDA_VISIBLE_DEVICES=1 python src/run_grid.py --shard 1/2 &
    python src/run_grid.py --sync-only --resume-from /kaggle/input/<previous-notebook-output>
    python src/run_grid.py --summary-only                          # rebuild runs/summary.csv
    python src/run_grid.py --order data --claim-dir /tmp/claims    # all of one input first; with a claim dir,
                                                                   # several processes share one job queue
Exit codes: 0 = grid finished (for this shard), 3 = stopped by the time budget (run it again).

Self-supervised (added 17 Dec): approach "sslpre" runs src/ssl_pretrain.py (no labels; writes backbone.pt),
"ssl_sup" / "ssl_sup20" then fine-tune from it with train_cnn.py. Run the sslpre jobs first (a separate call), so the
fine-tuning jobs never wait for a backbone that another process is still training.

Every finished run is also appended to <runs>/results_log.csv (never rewritten) and printed to the log as a
"RESULT_CSV," line, so the numbers survive even if the run folders are lost.
"""
import argparse
import csv
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


COLUMNS = ["name", "model", "data", "approach", "fold", "test_acc", "test_macro_f1",
           "test_macro_precision", "test_macro_recall", "minutes"]


def result_row(path):
    r = json.load(open(path))
    a = r["args"]
    return [r["name"], a["model"], a["data"], a["approach"], a["fold"],
            round(r["test_acc"], 4), round(r["test_macro_f1"], 4),
            round(r.get("test_macro_precision", float("nan")), 4),
            round(r.get("test_macro_recall", float("nan")), 4), round(r["minutes"], 1)]


def summarize(runs):
    """Rebuild <runs>/summary.csv from every result.json (written to a temp file, then swapped in)."""
    rows = [result_row(p) for p in sorted(Path(runs).glob("*/result.json"))]
    tmp = Path(runs) / f"summary.{os.getpid()}.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    tmp.replace(Path(runs) / "summary.csv")
    return len(rows)


def log_result(runs, result_json):
    """Append one finished run to <runs>/results_log.csv (append-only) and print it as a CSV line."""
    row = [time.strftime("%Y-%m-%d %H:%M")] + result_row(result_json)
    log = Path(runs) / "results_log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["finished"] + COLUMNS)
        w.writerow(row)
    print("RESULT_CSV," + ",".join(map(str, row)), flush=True)


def sync(runs, src):
    """Copy runs (finished and half-finished) from a previous session's output."""
    runs = Path(runs); runs.mkdir(parents=True, exist_ok=True)
    n = 0
    found = {p.parent for name in ("result.json", "ckpt.pt") for p in Path(src).rglob(name)}
    for d in sorted(found):
        if not (runs / d.name).exists():
            shutil.copytree(d, runs / d.name); n += 1
    print(f"synced {n} run folders from {src}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data-dir", default="features/cache")
    ap.add_argument("--folds", default="splits/folds.csv")
    ap.add_argument("--models", nargs="+", default=["resnet18", "efficientnet_b0", "custom"])
    ap.add_argument("--data", nargs="+", default=["mel", "linear", "pitch"])
    ap.add_argument("--approaches", nargs="+", default=["sup", "sup20", "semi"])
    ap.add_argument("--fold-list", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--sizes", nargs="+", default=["mel=0", "linear=224", "pitch=224"],
                    help="input size per data type: 0 = stored size (no resize), 224 = resize to 224x224")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ssl-epochs", type=int, default=30, help="sslpre: epochs of self-supervised pretraining")
    ap.add_argument("--ssl-batch", type=int, default=128)
    ap.add_argument("--ssl-method", default="vicreg", choices=["vicreg", "byol"])
    ap.add_argument("--ssl-pairs", default="recording", choices=["recording", "segment"])
    ap.add_argument("--budget-hours", type=float, default=11.0)
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes jobs i, i+n, ...")
    ap.add_argument("--no-pretrained", action="store_true", help="testing only")
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--sync-only", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--order", choices=["fold", "data"], default="fold",
                    help="fold: complete folds first; data: all folds of the first --data type first, then the next")
    ap.add_argument("--claim-dir", default=None,
                    help="shared job queue: each job is claimed by creating <claim-dir>/<name>; processes that "
                         "share the dir never run the same job (replaces --shard)")
    a = ap.parse_args()

    if a.resume_from:
        sync(a.runs, a.resume_from)
    if a.sync_only:
        return
    if a.summary_only:
        print(summarize(a.runs), "finished runs summarised"); return

    sizes = {k: int(v) for k, v in (x.split("=") for x in a.sizes)}
    i, n = map(int, a.shard.split("/"))
    if a.order == "data":
        jobs = [(m, d, ap_, f) for d, f, m, ap_ in itertools.product(a.data, a.fold_list, a.models, a.approaches)]
    else:
        jobs = [(m, d, ap_, f) for f, m, d, ap_ in itertools.product(a.fold_list, a.models, a.data, a.approaches)]
    if a.claim_dir:
        os.makedirs(a.claim_dir, exist_ok=True)
    else:
        jobs = jobs[i::n]
    deadline = time.time() + a.budget_hours * 3600
    for k, (m, d, ap_, f) in enumerate(jobs, 1):
        name = f"{m}_{d}_{ap_}_fold{f}"
        if (Path(a.runs) / name / "result.json").exists():
            continue
        if time.time() > deadline:
            print("time budget used up; run again to continue", flush=True)
            summarize(a.runs); sys.exit(3)
        if a.claim_dir:
            try:
                os.mkdir(Path(a.claim_dir) / name)  # atomic: only one process gets each job
            except FileExistsError:
                continue
        print(f"[{k}/{len(jobs)}] {m} {d} {ap_} fold{f}", flush=True)
        if ap_ == "sslpre":
            rc = subprocess.call([sys.executable, str(HERE / "ssl_pretrain.py"), "--model", m, "--data", d,
                                  "--fold", str(f), "--epochs", str(a.ssl_epochs), "--batch", str(a.ssl_batch),
                                  "--method", a.ssl_method, "--pairs", a.ssl_pairs,
                                  "--img-size", str(sizes.get(d, 224)), "--out", a.runs, "--data-dir", a.data_dir,
                                  "--folds", a.folds, "--deadline", str(deadline)]
                                 + (["--no-pretrained"] if a.no_pretrained else []))
        else:
            rc = subprocess.call([sys.executable, str(HERE / "train_cnn.py"), "--model", m, "--data", d,
                              "--approach", ap_, "--fold", str(f), "--epochs", str(a.epochs),
                              "--img-size", str(sizes.get(d, 224)), "--batch", str(a.batch), "--out", a.runs,
                              # stored-size linear images are large: split batches in 2 so EfficientNet fits a T4
                              "--accum", "2" if (d == "linear" and sizes.get(d, 224) == 0) else "1",
                              "--data-dir", a.data_dir, "--folds", a.folds, "--deadline", str(deadline)]
                             + (["--no-pretrained"] if a.no_pretrained else []))
        if rc == 0 and (Path(a.runs) / name / "result.json").exists():
            log_result(a.runs, Path(a.runs) / name / "result.json")
        summarize(a.runs)
        if rc == 3:
            print("time budget used up; run again to continue", flush=True); sys.exit(3)
        if rc != 0:
            print(f"FAILED (exit {rc}): {m} {d} {ap_} fold{f}", flush=True)
    print("grid finished for this shard")


if __name__ == "__main__":
    main()
