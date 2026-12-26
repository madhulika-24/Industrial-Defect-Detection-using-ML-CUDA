"""Statistical detector: CUDA kernels, C++ CPU reference, or NumPy/OpenCV fallback."""
import ctypes as C
import os
import time
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from .config import ROOT

G = (np.outer([1, 4, 6, 4, 1], [1, 4, 6, 4, 1]) / 256).astype(np.float32)
SX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
LAP = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
SCALES = (256, 128)
FP = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")

def _lib(name, fn):
    path = ROOT / "cuda" / f"{name}.{'dll' if os.name == 'nt' else 'so'}"
    try:
        f = getattr(C.CDLL(str(path)), fn)
    except (OSError, AttributeError):
        return None
    f.argtypes = [FP, FP, FP, C.c_int, C.c_int, FP, FP]
    return f

LIBS = {"cuda": _lib("gpu", "gpu_run"), "cpp": _lib("cpu", "cpu_run")}

def backends():
    return [k for k, v in LIBS.items() if v] + ["numpy"]

def planes(bgr, size, norm):
    x = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    b, g, r = cv2.split(x)
    p = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), r - g, (r + g) / 2 - b])
    if norm:
        m = p.mean(axis=(1, 2), keepdims=True)
        p = (p - m) / max(float(p[0].std()), 1e-6)
    return np.ascontiguousarray(p, np.float32)

def _conv(a, k):
    return cv2.filter2D(a, cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE)

def features(p):
    b = _conv(p[0], G)
    mag = np.sqrt(_conv(b, SX) ** 2 + _conv(b, SX.T) ** 2)
    std = sliding_window_view(np.pad(b, 2, mode="edge"), (5, 5)).std(axis=(2, 3))
    return np.stack([b, mag, np.abs(_conv(b, LAP)), std, _conv(p[1], G), _conv(p[2], G)]).astype(np.float32)

def score_map(p, mean, sd, backend="auto"):
    """One scale. Returns (map, backend_used, milliseconds); falls back on failure."""
    order = backends() if backend == "auto" else [backend, "cpp", "numpy"]
    h, w = p.shape[1:]
    for name in order:
        if name == "numpy":
            t = time.perf_counter()
            raw = (np.abs(features(p) - mean) / sd).max(axis=0)
            return _conv(raw, G), "numpy", (time.perf_counter() - t) * 1000
        fn = LIBS.get(name)
        if fn:
            out, ms = np.empty((h, w), np.float32), np.zeros(1, np.float32)
            if fn(p, mean, sd, w, h, out, ms) == 0:
                return out, name, float(ms[0])

class StatDetector:
    def __init__(self, norm=False):
        self.norm, self.models = norm, {}

    def fit(self, images):
        """images: BGR arrays of normal parts."""
        for size in SCALES:
            n, mean, m2 = 0, 0.0, 0.0
            for im in images:  # Welford: constant memory
                f = features(planes(im, size, self.norm)).astype(np.float64)
                n += 1
                d = f - mean
                mean = mean + d / n
                m2 = m2 + d * (f - mean)
            sd = np.maximum(np.sqrt(m2 / n), 0.05 if self.norm else 0.01)
            self.models[size] = (np.ascontiguousarray(mean, np.float32), np.ascontiguousarray(sd, np.float32))
        return self

    def predict(self, bgr, backend="auto"):
        maps, ms, used = [], 0.0, None
        for size in SCALES:
            m, used, t = score_map(planes(bgr, size, self.norm), *self.models[size], backend)
            maps.append(m)
            ms += t
        up = cv2.resize(maps[1], (SCALES[0],) * 2, interpolation=cv2.INTER_LINEAR)
        return np.maximum(maps[0], up), {"backend": used, "ms": ms}
