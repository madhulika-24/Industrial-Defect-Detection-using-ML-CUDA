"""Common engine: fit, calibrate, predict (ml | stat | hybrid), evaluate."""
import cv2
import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from . import data
from .config import ML_METHODS, MODELS, NORMALISE_LIGHT, SEED
from .ml_detector import Dino, MLDetector, robust
from .stat_detector import StatDetector

METHODS = ML_METHODS + ["ensemble"]
_extractor = None

def extractor():
    global _extractor
    if _extractor is None:
        _extractor = Dino()
    return _extractor

class Engine:
    """One category. Pass extract=None to use DINO."""

    def __init__(self, dataset, extract=None):
        self.dataset, self.extract = dataset, extract
        self.stat = StatDetector(dataset in NORMALISE_LIGHT)
        self.ml, self.val, self.zstat = None, [], None

    def _feat(self, im):
        return (self.extract or extractor())(im)

    def fit(self, paths, use_ml=True):
        order = np.random.default_rng(SEED).permutation(len(paths))
        k = max(1, len(paths) // 5)  # 20% of normals held out for calibration
        self.val = [data.read(paths[i]) for i in order[:k]]
        train = [data.read(paths[i]) for i in order[k:]]
        self.stat.fit(train)
        maps = [self.stat.predict(i)[0] for i in self.val]
        self.zstat = robust(maps)
        self.stat_cal = maps
        self.ml, self.cal = None, {}
        if use_ml:
            self.ml = MLDetector().fit(np.stack([self._feat(i) for i in train]))
            self.val_feats = [self._feat(i) for i in self.val]
            self.ml.calibrate(self.val_feats)
        return self

    def _maps(self, mode, method, stat_map, feat, alpha):
        if mode == "stat":
            return stat_map
        m = self.ml.predict(feat, method)
        if mode == "ml":
            return m
        a, b = self.cal_z(method)
        return alpha * (m - a) / b + (1 - alpha) * (stat_map - self.zstat[0]) / self.zstat[1]

    def cal_z(self, method):
        if ("z", method) not in self.cal:
            self.cal["z", method] = robust([self.ml.predict(f, method) for f in self.val_feats])
        return self.cal["z", method]

    def thresholds(self, mode, method, alpha):
        """(pixel p99.9, image p95) from held-out normal images only."""
        key = (mode, method if mode != "stat" else "", alpha if mode == "hybrid" else 0)
        if key not in self.cal:
            maps = [self._maps(mode, method, s, self.val_feats[i] if mode != "stat" else None, alpha)
                    for i, s in enumerate(self.stat_cal)]
            self.cal[key] = (float(np.percentile(np.stack(maps), 99.9)),
                             float(np.percentile([m.max() for m in maps], 95)))
        return self.cal[key]

    def score(self, bgr, mode="hybrid", method="ensemble", alpha=0.5, backend="auto"):
        if mode not in ("ml", "stat", "hybrid") or method not in METHODS:
            raise ValueError("Unknown mode or method")
        if mode != "stat" and self.ml is None:
            raise ValueError("ML model not trained for this category")
        sm, info = self.stat.predict(bgr, backend) if mode != "ml" else (None, {})
        feat = self._feat(bgr) if mode != "stat" else None
        return self._maps(mode, method, sm, feat, float(np.clip(alpha, 0, 1))), info

    def predict(self, bgr, mode="hybrid", method="ensemble", alpha=0.5, backend="auto"):
        m, info = self.score(bgr, mode, method, alpha, backend)
        pix, img = self.thresholds(mode, method, alpha)
        defective = bool(m.max() > img)
        mask = ((m > pix) & defective).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        _, _, st, _ = cv2.connectedComponentsWithStats(mask)
        boxes = [[int(v) for v in s[:4]] for s in st[1:] if s[4] >= 20]
        return {"map": m, "score": float(m.max()), "threshold": img, "pixel_threshold": pix,
                "defective": defective, "boxes": boxes, "mask": mask, **info}

    def evaluate(self, test, mode="hybrid", method="ensemble", alpha=0.5):
        y, s, pm, pt = [], [], [], []
        rng = np.random.default_rng(SEED)
        per = max(1, 300000 // max(1, len(test)))
        for path, label, mask in test:
            m, _ = self.score(data.read(path), mode, method, alpha)
            y.append(label)
            s.append(float(m.max()))
            if label and mask is None:
                continue  # no ground truth: leave out of pixel metrics
            idx = rng.choice(m.size, min(per, m.size), replace=False)
            pm.append(m.ravel()[idx])
            pt.append(data.load_mask(mask, m.shape).ravel()[idx])
        y, s = np.array(y), np.array(s)
        pred = s > self.thresholds(mode, method, alpha)[1]
        out = {"dataset": self.dataset, "mode": mode, "method": method if mode != "stat" else "statistical",
               "alpha": alpha if mode == "hybrid" else None, "test_images": len(y),
               "recall": float(pred[y == 1].mean()) if (y == 1).any() else None,
               "precision": float(y[pred].mean()) if pred.any() else 0.0,
               "accuracy": float((pred == (y == 1)).mean()),
               "false_alarm_rate": float(pred[y == 0].mean()) if (y == 0).any() else None}
        for name, t, v in (("image", y, s), ("pixel", np.concatenate(pt), np.concatenate(pm))):
            ok = len(set(t.tolist())) == 2
            out[f"{name}_auroc"] = float(roc_auc_score(t, v)) if ok else None
            out[f"{name}_ap"] = float(average_precision_score(t, v)) if ok else None
        return out

    def save(self):
        MODELS.mkdir(exist_ok=True)
        ex, self.extract = self.extract, None
        joblib.dump(self, MODELS / f"{self.dataset}.joblib")
        self.extract = ex

def load_engine(dataset):
    path = MODELS / f"{dataset}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No model for '{dataset}'. Run: python -m backend.cli train {dataset}")
    return joblib.load(path)
