"""Same driver.py and lists.json as the Kaggle run, on one Cloud Run GPU (docs/phases/p1-scene-words-prereg.md)."""
import json, os, pathlib, subprocess, sys, time, urllib.request, zipfile, shutil
from concurrent.futures import ThreadPoolExecutor
SRC, IN, CODE = pathlib.Path("/out/p1_scene"), pathlib.Path("/kaggle/input"), pathlib.Path("/kaggle/temp/code"); T0 = time.time()
say = lambda *a: print(round(time.time() - T0), "s", *a, flush=True)
def sh(*c, **k): say(" ".join(c)[:140]); subprocess.run(c, check=True, **k)
def fetch(u, f):
    for k in range(6):
        try:
            with urllib.request.urlopen(u, timeout=60) as r, open(f, "wb") as o: shutil.copyfileobj(r, o); n = int(r.headers["Content-Length"])
            assert f.stat().st_size == n; return n
        except Exception as e: err = e; time.sleep(2 ** k)
    raise RuntimeError(f"{u} {err}")
for d in (IN / "train2017", CODE): d.mkdir(parents=True, exist_ok=True)
pip = (sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir")
sh("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
sh("bash", "-c", "apt-get -qq update && apt-get -qq install -y git >/dev/null")
sh(*pip, "opencv-python-headless", "matplotlib", "scipy", "psutil", "polars", "ultralytics-thop", "ftfy", "regex", "requests", "pyyaml", "pillow", "pycocotools", "cython", "tqdm", "torchvision")
sh(*pip, "--no-deps", "ultralytics==8.4.259", "lvis", "git+https://github.com/ultralytics/CLIP.git")
for f in ("driver.py", "lists.json"): shutil.copyfile(SRC / f, CODE / f)
shutil.copyfile("/out/data/lvis_v1_val.json", IN / "lvis_v1_val.json")
z = pathlib.Path("/tmp/a.zip"); fetch("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", z)
with zipfile.ZipFile(z) as q:
    for n in ("captions_train2017.json", "captions_val2017.json"): (IN / n).write_bytes(q.read("annotations/" + n))
z.unlink(); sys.path.insert(0, str(CODE)); import driver
S, _ = driver.scenes(json.loads((IN / "lvis_v1_val.json").read_text()), json.loads((CODE / "lists.json").read_text())["scenes"])
need = sorted({i for a, b in S.values() if len(b) >= 100 for i in b}); say("images needed", len(need))
with ThreadPoolExecutor(48) as ex: say("GB", round(sum(ex.map(lambda i: fetch(f"http://images.cocodataset.org/train2017/{i:012d}.jpg", IN / "train2017" / f"{i:012d}.jpg"), need)) / 1e9, 2))
sh(sys.executable, str(CODE / "driver.py"), env={**os.environ, "OUT": str(SRC)}, cwd="/tmp"); say("all done")
