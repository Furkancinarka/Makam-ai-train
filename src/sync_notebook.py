"""Copy src/train_cnn.py, src/run_grid.py, src/per_recording.py and src/ssl_pretrain.py into the Kaggle notebook (%%writefile cells).

The notebook carries its own copy of the scripts, so on Kaggle only the notebook has to be imported; the
dataset only holds the data. Run this after changing either script:

    python src/sync_notebook.py
"""
import json
from pathlib import Path

NB = Path("notebooks/kaggle_cnn.ipynb")
SCRIPTS = ["train_cnn.py", "run_grid.py", "per_recording.py", "ssl_pretrain.py"]


def main():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    done = set()
    for c in nb["cells"]:
        head = "".join(c["source"]).split("\n", 1)[0]
        for name in SCRIPTS:
            if head == f"%%writefile /kaggle/working/{name}":
                code = (Path("src") / name).read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
                c["source"] = (head + "\n" + code).splitlines(keepends=True)
                c["outputs"], c["execution_count"] = [], None
                done.add(name)
    missing = set(SCRIPTS) - done
    if missing:
        raise SystemExit(f"no %%writefile cell for {sorted(missing)} in {NB}")
    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("synced", ", ".join(SCRIPTS), "into", NB)


if __name__ == "__main__":
    main()
