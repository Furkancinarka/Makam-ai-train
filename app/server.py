"""A small local web app: upload a recording or record one with the microphone, get the 3 most likely makams.

    python app/server.py            then open http://localhost:8000

Only the Python standard library is used for the web part (no Flask/Gradio); the page is app/index.html. The audio
is sent to this server, analysed by app/predict.py and deleted right after.
"""
import argparse
import json
import os
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from predict import MAKAMS, WEIGHTS, MakamModel

HERE = Path(__file__).resolve().parent
MAX_BYTES = 200 * 1024 * 1024
FORMATS = (".mp3", ".wav", ".flac", ".ogg", ".oga", ".opus", ".aiff", ".aif")


class Handler(BaseHTTPRequestHandler):
    model = None
    lock = threading.Lock()            # one analysis at a time (one GPU)

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/info":
            self._send(200, {"models": f"{self.model.model}, folds {','.join(map(str, self.model.folds))}",
                             "device": self.model.device})
        elif self.path == "/progress":                 # stage of the running analysis
            self._send(200, self.model.progress)
        elif self.path == "/makams":                   # average pitch-class distribution of each makam
            self._send(200, {m: [round(float(v), 5) for v in t] for m, t in zip(MAKAMS, self.model.templates)})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/predict":
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_BYTES:
            return self._send(400, {"error": "no audio received, or the file is larger than 200 MB"})
        suffix = Path(self.headers.get("X-Filename", "audio.wav")).suffix.lower()
        if suffix not in FORMATS:
            return self._send(400, {"error": f"'{suffix or '?'}' files are not supported here; "
                                             "please use mp3, wav, flac or ogg"})
        fd, tmp = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(self.rfile.read(n))
            with self.lock:
                result = self.model.predict(tmp)
            self._send(200, result)
        except ValueError as e:                      # explained problems with the recording itself
            self._send(422, {"error": str(e)})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"error": f"could not analyse this file ({type(e).__name__}: {e})"})
        finally:
            os.remove(tmp)

    def log_message(self, fmt, *args):
        if self.path == "/progress":                   # asked several times a second
            return
        print("%s - %s" % (self.address_string(), fmt % args))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only this computer")
    ap.add_argument("--model", default="efficientnet_b0", choices=["efficientnet_b0", "resnet18", "custom"])
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    Handler.model = MakamModel(a.model, a.weights, [int(f) for f in a.folds.split(",")])
    Handler.model.warm_up()
    print(f"models loaded ({a.model}, folds {a.folds}, {Handler.model.device}); open http://localhost:{a.port}")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
