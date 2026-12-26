import numpy as np
from .stat_detector import backends, planes, score_map

def benchmark(bgr, sizes=(256, 512, 1024), runs=5):
    """Median time of one-scale scoring per backend, dummy model (mean 0, std 1)."""
    rows = []
    for n in sizes:
        p = planes(bgr, n, False)
        mean = np.zeros((6, n, n), np.float32)
        sd = np.ones_like(mean)
        for b in backends():
            res = [score_map(p, mean, sd, b) for _ in range(runs + 1)][1:]
            if res[0][1] == b:
                rows.append({"size": n, "backend": b, "ms": float(np.median([r[2] for r in res]))})
    return rows
