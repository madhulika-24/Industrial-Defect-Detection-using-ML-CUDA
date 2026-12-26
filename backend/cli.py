"""python -m backend.cli train|evaluate|benchmark <dataset|image> [--stat-only]"""
import argparse
import csv
import json
from . import data
from .bench import benchmark
from .config import DATASETS, ROOT
from .engine import Engine, METHODS, load_engine

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["train", "evaluate", "benchmark"])
ap.add_argument("target")
ap.add_argument("--stat-only", action="store_true")
a = ap.parse_args()
if a.cmd == "benchmark":
    print(json.dumps(benchmark(data.read(a.target)), indent=2))
else:
    if a.target not in DATASETS:
        ap.error(f"dataset must be one of {DATASETS}")
    train, test = data.load(a.target)
    if a.cmd == "train":
        Engine(a.target).fit(train, use_ml=not a.stat_only).save()
        print("saved")
    else:
        e = load_engine(a.target)
        rows = [e.evaluate(test, "stat")]
        if e.ml is not None:
            rows += [e.evaluate(test, m, k) for m in ("ml", "hybrid") for k in METHODS]
        out = ROOT / "results" / f"{a.target}_metrics.csv"
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print("wrote", out)
