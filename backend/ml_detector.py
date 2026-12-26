"""Frozen DINO ViT-S/8 patch features + seven normal-only scorers + ensemble."""
import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM
from .config import ML_METHODS, SEED

class Dino:
    def __init__(self):
        import torch
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.hub.load("facebookresearch/dino:main", "dino_vits8").eval().to(self.device)

    def __call__(self, bgr):
        """-> (28, 28, 384)"""
        t = self.torch
        x = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        x = (x - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        x = t.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32)).to(self.device)
        with t.no_grad():
            tok = self.model.get_intermediate_layers(x, 1)[0][0, 1:]
        f = t.nn.functional.normalize(tok, dim=1).cpu().numpy()
        return f.reshape(28, 28, -1)

class MLDetector:
    def fit(self, feats):
        """feats: (images, gh, gw, dim) from normal fit images."""
        rng = np.random.default_rng(SEED)
        n, gh, gw, d = feats.shape
        X = feats.reshape(-1, d)
        bank = X[rng.choice(len(X), min(6000, len(X)), replace=False)]
        dim = min(32, d, len(bank) - 1)
        self.pca = PCA(dim, random_state=SEED).fit(bank)
        Z = self.pca.transform(bank)
        self.knn = NearestNeighbors(n_neighbors=1).fit(bank)
        self.km = MiniBatchKMeans(min(32, len(bank)), random_state=SEED, n_init=3).fit(bank)
        self.iso = IsolationForest(n_estimators=150, random_state=SEED).fit(bank)
        self.svm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(Z[:1200])
        self.gmm = GaussianMixture(min(16, len(Z)), covariance_type="diag", random_state=SEED, reg_covar=1e-5).fit(Z)
        P = self.pca.transform(X).reshape(n, gh * gw, dim)
        self.maha = []
        for i in range(gh * gw):
            c = LedoitWolf().fit(P[:, i])
            self.maha.append((c.location_, c.precision_))
        return self

    def raw(self, f, names=ML_METHODS):
        """f: (gh, gw, dim) -> {method: (gh, gw)}; higher = more anomalous."""
        gh, gw, d = f.shape
        X = f.reshape(-1, d)
        Z = self.pca.transform(X)
        fns = {
            "knn": lambda: self.knn.kneighbors(X)[0][:, 0],
            "pca": lambda: ((X - self.pca.inverse_transform(Z)) ** 2).sum(1),
            "kmeans": lambda: self.km.transform(X).min(1),
            "mahalanobis": lambda: np.array([np.sqrt(max((z - m) @ p @ (z - m), 0)) for z, (m, p) in zip(Z, self.maha)]),
            "gmm": lambda: -self.gmm.score_samples(Z),
            "one_class_svm": lambda: -self.svm.decision_function(Z),
            "isolation_forest": lambda: -self.iso.score_samples(X),
        }
        return {m: np.asarray(fns[m](), np.float32).reshape(gh, gw) for m in names}

    def calibrate(self, val_feats):
        """Median/MAD per method on normal validation patches (used by the ensemble)."""
        raws = [self.raw(f) for f in val_feats]
        self.stats = {m: robust([r[m] for r in raws]) for m in ML_METHODS}
        return self

    def predict(self, f, method="ensemble", size=256):
        if method == "ensemble":
            r = self.raw(f)
            m = np.mean([np.clip((r[k] - a) / b, -5, 20) for k, (a, b) in self.stats.items()], axis=0)
        else:
            m = self.raw(f, [method])[method]
        m = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.8)
        return cv2.resize(m, (size, size), interpolation=cv2.INTER_LINEAR)

def robust(maps):
    a = np.concatenate([np.ravel(m) for m in maps])
    med = float(np.median(a))
    mad = 1.4826 * float(np.median(np.abs(a - med)))
    return med, mad if mad > 1e-9 else float(a.std()) or 1.0
