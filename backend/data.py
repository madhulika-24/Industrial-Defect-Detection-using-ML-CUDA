"""Loaders for MVTec (train/good, test/*), VisA raw (Data/ + split_csv) and train/test good|bad layouts."""
import csv
import cv2
import numpy as np
from .config import DATA
EXT = {".png", ".jpg", ".jpeg", ".bmp"}

def read(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img

def _files(d):
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in EXT) if d.exists() else []

def load(name):
    """Return (train_normal_paths, [(path, label, mask_path|None)])."""
    root = DATA / name
    split = DATA / "split_csv" / "1cls.csv"
    if (root / "Data").exists() and split.exists():
        train, test = [], []
        for r in csv.DictReader(split.open()):
            if r["object"] != name:
                continue
            if r["split"] == "train":
                train.append(DATA / r["image"])
            else:
                test.append((DATA / r["image"], int(r["label"] != "normal"), DATA / r["mask"] if r["mask"] else None))
    else:
        train = _files(root / "train" / "good")
        test = []
        for p in _files(root / "test"):
            kind = p.parent.name
            mask = root / "ground_truth" / kind / f"{p.stem}_mask.png"
            test.append((p, int(kind != "good"), mask if mask.exists() else None))
    if len(train) < 5:
        raise FileNotFoundError(f"Need at least 5 normal training images for '{name}' under {root}")
    return train, test

def load_mask(path, shape):
    if path is None:
        return np.zeros(shape, np.uint8)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (cv2.resize(m, shape[::-1], interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
