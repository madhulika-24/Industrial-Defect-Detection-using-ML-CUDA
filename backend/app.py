"""Flask API + static site. Run: python -m backend.app"""
import base64
import csv
import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from .bench import benchmark
from .config import DATASETS, MODELS, ROOT
from .engine import METHODS, load_engine
from .stat_detector import backends

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
cache = {}

def engine(name):
    if name not in DATASETS:
        raise ValueError("Unknown dataset")
    if name not in cache:
        cache[name] = load_engine(name)
    return cache[name]

def upload():
    f = request.files.get("image")
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR) if f else None
    if img is None:
        raise ValueError("Upload a valid image")
    return img

def png(img):
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1]).decode()

def render(img, r):
    base = cv2.resize(img, (256, 256))
    scale = max(r["pixel_threshold"], 1e-6) if r["pixel_threshold"] > 0 else 1.0
    lo = float(np.median(r["map"]))
    norm = np.clip((r["map"] - lo) / max(r["pixel_threshold"] - lo, scale * 0.1), 0, 1.5) / 1.5
    heat = cv2.addWeighted(base, 0.55, cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET), 0.45, 0)
    boxed = base.copy()
    for x, y, w, h in r["boxes"]:
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 0, 255), 2)
    hit = cv2.resize(r["mask"], (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    boxed[hit] = (boxed[hit] * 0.55 + np.array([0, 0, 255]) * 0.45).astype(np.uint8)
    return {"input": png(base), "heatmap": png(heat), "overlay": png(boxed), "mask": png(r["mask"] * 255)}

def args():
    f = request.form
    return f.get("mode", "hybrid"), f.get("method", "ensemble"), float(f.get("alpha", 0.5))

@app.errorhandler(ImportError)
@app.errorhandler(ValueError)
@app.errorhandler(FileNotFoundError)
def bad(e):
    return jsonify(error=str(e)), 400

@app.get("/api/status")
def status():
    return jsonify(datasets={d: (MODELS / f"{d}.joblib").exists() for d in DATASETS},
                   methods=METHODS, modes=["ml", "stat", "hybrid"], backends=backends())

@app.post("/api/detect")
def detect():
    img = upload()
    mode, method, alpha = args()
    r = engine(request.form.get("dataset")).predict(img, mode, method, alpha, request.form.get("backend", "auto"))
    out = {k: r[k] for k in ("score", "threshold", "defective", "boxes", "backend", "ms") if k in r}
    return jsonify(out | render(img, r))

@app.post("/api/compare")
def compare():
    img = upload()
    mode, _, alpha = args()
    e = engine(request.form.get("dataset"))
    rows = []
    for m in METHODS:
        r = e.predict(img, mode if mode != "stat" else "ml", m, alpha)
        rows.append({"method": m, "score": r["score"], "threshold": r["threshold"],
                     "defective": r["defective"], "heatmap": render(img, r)["heatmap"]})
    return jsonify(rows)

@app.post("/api/benchmark")
def bench():
    return jsonify(benchmark(upload()))

@app.get("/api/results")
def results():
    files = list((ROOT / "results").glob("*.csv")) + list((ROOT / "results" / "preserved").rglob("*.csv"))
    return jsonify({str(p.relative_to(ROOT / "results")): list(csv.DictReader(p.open(newline=""))) for p in files})

@app.get("/")
def index():
    return send_from_directory(ROOT / "web", "dashboard.html")

@app.get("/reports/graphs/<path:p>")
def graphs(p):
    return send_from_directory(ROOT / "results" / "preserved" / "graphs", p)

@app.get("/reports/<path:p>")
def reports(p):
    return send_from_directory(ROOT / "reports", p)

@app.get("/<path:p>")
def static_files(p):
    return send_from_directory(ROOT / "web", p)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
