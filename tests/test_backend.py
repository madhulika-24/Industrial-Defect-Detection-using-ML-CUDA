"""Smoke test on synthetic images with a stand-in feature extractor (checks plumbing, not accuracy)."""
import sys, tempfile
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.engine import Engine, METHODS
from backend.stat_detector import backends, planes, score_map

rng = np.random.default_rng(0)
def img(defect=False):
    a = np.clip(120 + rng.normal(0, 5, (256, 256, 3)), 0, 255).astype(np.uint8)
    if defect:
        cv2.circle(a, (128, 128), 25, (20, 20, 230), -1)
    return a

def stub(a):
    return cv2.resize(a, (28, 28), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

with tempfile.TemporaryDirectory() as d:
    paths = []
    for i in range(20):
        paths.append(f"{d}/{i}.png")
        cv2.imwrite(paths[-1], img())
    e = Engine("bottle", stub).fit(paths)
bad = img(True)
for mode in ("stat", "ml", "hybrid"):
    for m in METHODS:
        r = e.predict(bad, mode, m)
        assert np.isfinite(r["map"]).all(), (mode, m)
    assert e.predict(bad, mode, "knn")["defective"], mode
p = planes(bad, 128, False)
mean, sd = np.zeros((6, 128, 128), np.float32), np.ones((6, 128, 128), np.float32)
ref = score_map(p, mean, sd, "numpy")[0]
for b in backends():
    err = float(np.abs(score_map(p, mean, sd, b)[0] - ref).max())
    print(b, "max error vs numpy:", err)
    assert err < 1e-3
print("all checks passed")
