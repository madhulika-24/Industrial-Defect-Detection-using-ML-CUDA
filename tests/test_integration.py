"""API, dataset loaders, metrics, CPU fallback and website links (synthetic data, stand-in features)."""
import io, re, sys, tempfile
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from backend import app as A, data, stat_detector as S
from backend.engine import Engine
from test_backend import img, stub

def write(p, a):
    p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), a)

with tempfile.TemporaryDirectory() as d:
    d = Path(d); data.DATA = d
    for i in range(10):
        write(d / f"bottle/train/good/{i}.png", img())
        write(d / f"candle/Data/Images/Normal/{i}.png", img())
    write(d / "bottle/test/good/0.png", img()); write(d / "bottle/test/broken/0.png", img(True))
    write(d / "candle/Data/Images/Anomaly/0.png", img(True))
    (d / "split_csv").mkdir()
    (d / "split_csv/1cls.csv").write_text("object,split,label,image,mask\n" + "".join(
        f"candle,train,normal,candle/Data/Images/Normal/{i}.png,\n" for i in range(10)) +
        "candle,test,anomaly,candle/Data/Images/Anomaly/0.png,\n")
    assert len(data.load("candle")[0]) == 10 and data.load("candle")[1][0][1] == 1
    train, test = data.load("bottle")
    e = Engine("bottle", stub).fit(train)
    for mode in ("stat", "ml", "hybrid"):
        m = e.evaluate(test, mode, "knn")
        assert m["image_auroc"] == 1.0 and "false_alarm_rate" in m, m
    print("loaders and metrics ok")

A.cache["bottle"] = e
c = A.app.test_client()
raw = cv2.imencode(".png", img(True))[1].tobytes()
def post(url, **kw):
    return c.post(url, data={"dataset": "bottle", "image": (io.BytesIO(raw), "a.png"), **kw})
for mode in ("stat", "ml", "hybrid"):
    r = post("/api/detect", mode=mode)
    assert r.status_code == 200 and r.json["defective"] and r.json["overlay"], (mode, r.json)
assert len(post("/api/compare", mode="hybrid").json) == 8
assert post("/api/benchmark").status_code == 200
assert post("/api/detect", mode="bad").status_code == 400
assert post("/api/detect", dataset="nope").status_code == 400
assert post("/api/detect", alpha="x").status_code == 400
assert c.post("/api/detect", data={"dataset": "bottle"}).status_code == 400
assert c.get("/api/status").status_code == 200 and c.get("/api/results").json
print("api ok")

saved, S.LIBS = S.LIBS, {"cuda": lambda *a: 1, "cpp": None}
assert post("/api/detect", mode="stat", backend="cuda").json["backend"] == "numpy"
S.LIBS = saved
print("fallback ok")

missing = []
for page in ("dashboard.html", "gallery.html", "images.html"):
    for u in re.findall(r'(?:src|href)="([^"#$:]+)"', (ROOT / "web" / page).read_text(encoding="utf-8")):
        with c.get("/" + u) as r:
            if r.status_code != 200: missing.append((page, u))
assert not missing, missing
print("links ok\nall checks passed")
