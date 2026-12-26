"""Time every available backend. python scripts/benchmark.py [image] -> results/benchmark_local.csv"""
import csv, platform, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import data
from backend.bench import benchmark

img = data.read(sys.argv[1]) if len(sys.argv) > 1 else np.random.default_rng(0).integers(0, 255, (512, 512, 3), np.uint8)
rows = benchmark(img, sizes=(256, 512, 1024, 2048), runs=5)
base = {r["size"]: r["ms"] for r in rows if r["backend"] == "cpp"} or {r["size"]: r["ms"] for r in rows if r["backend"] == "numpy"}
for r in rows:
    r["speedup_vs_cpu"] = round(base[r["size"]] / max(r["ms"], 1e-9), 2)
    r["machine"] = platform.processor() or platform.machine()
    print(r)
with (ROOT / "results" / "benchmark_local.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
