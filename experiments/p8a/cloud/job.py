"""One GPU instead of Kaggle's two; same paths, same stages, same code. job.py gen|verify|llm (docs/phases/p8a-llm-prompts-prereg.md, p8a-verifier-prereg.md)"""
import json, os, pathlib, shutil, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
OUT, IN, TMP, WORK = pathlib.Path("/out"), pathlib.Path("/kaggle/input"), pathlib.Path("/kaggle/temp"), pathlib.Path("/kaggle/working")
what, T0, PY = sys.argv[1], time.time(), sys.executable
say = lambda *a: print(round(time.time() - T0), "s", *a, flush=True)
def sh(*c, **k): say(" ".join(c)[:160]); subprocess.run(c, check=True, **k)
def save(src, tag):
    d = OUT / tag; d.mkdir(parents=True, exist_ok=True)
    for f in pathlib.Path(src).rglob("*"):
        if f.is_file(): g = d / f.relative_to(src); g.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(f, g)
    say("saved", tag)
def images():
    """The 15,000 tune2 and confirm images from the COCO site."""
    im = [x for x in json.loads((OUT / "data/meta.json").read_text())["images"] if x["set"] in ("tune2", "confirm")]
    for s in ("train2017", "val2017"): (IN / "coco" / s).mkdir(parents=True, exist_ok=True)
    def get(x):
        s, n = x["url"].rsplit("/", 2)[1:]; f = IN / "coco" / s / n
        for k in range(6):
            try:
                b = urllib.request.urlopen(x["url"], timeout=30).read(); assert b[:2] == b"\xff\xd8" and b[-2:] == b"\xff\xd9"; f.write_bytes(b); return len(b)
            except Exception as e: err = e; time.sleep(2 ** k)
        raise RuntimeError(f"{x['url']} {err}")
    with ThreadPoolExecutor(48) as ex: n = list(ex.map(get, im))
    say("images", len(n), round(sum(n) / 1e9, 2), "GB")
def hub(*names):
    from huggingface_hub import snapshot_download
    for n in names:
        for k in range(8):
            try: snapshot_download(n, ignore_patterns=["*.h5", "*.msgpack", "*.ot", "original/*"] + (["*.bin"] if "owlv2" not in n else [])); break
            except Exception as e: say("hub retry", n, str(e)[:120]); time.sleep(20 * (k + 1))
        else: raise SystemExit("hub failed")
def par(*cmds):
    P = [subprocess.Popen([PY, *c], cwd=TMP / "code") for c in cmds]
    while any(p.poll() is None for p in P):
        if any(p.poll() not in (None, 0) for p in P): [p.kill() for p in P]; raise SystemExit("a stage failed")
        time.sleep(3)
    assert all(p.returncode == 0 for p in P)
def trial_rate(t, n): say(f"trial took {t:.0f} s for {n} images")
for d in (IN, TMP / "code", WORK): d.mkdir(parents=True, exist_ok=True)
sh("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader")
sh(PY, "-m", "pip", "install", "-q", "--no-cache-dir", "transformers==5.20.2", "accelerate", "sentencepiece", "protobuf", "opencv-python-headless")
if what in ("llm", "timing"):
    sh(PY, "-m", "pip", "install", "-q", "--no-cache-dir", "--no-deps", "ultralytics==8.4.259"); sh(PY, "-m", "pip", "install", "-q", "--no-cache-dir", "matplotlib", "scipy", "psutil", "polars", "ultralytics-thop", "ftfy", "regex", "requests", "pyyaml", "pillow", "tqdm")
    sh("bash", "-c", "apt-get -qq update && apt-get -qq install -y git >/dev/null"); sh(PY, "-m", "pip", "install", "-q", "--no-cache-dir", "--no-deps", "git+https://github.com/ultralytics/CLIP.git")
shutil.copytree(OUT / "code", TMP / "code", dirs_exist_ok=True); shutil.copyfile(OUT / "data/lvis_v1_val.json", IN / "lvis_v1_val.json")
code = TMP / "code"
if what == "gen":
    hub("Qwen/Qwen2.5-7B-Instruct"); sh(PY, str(code / "gen.py")); save(WORK, "gen")
elif what == "timing":   # docs/phases/p8a-timing-plan.md
    import numpy as np
    shutil.copyfile(OUT / "data/dets.npz", IN / "dets.npz"); Z = np.load(IN / "dets.npz"); (IN / "coco/train2017").mkdir(parents=True, exist_ok=True)
    for u in [str(Z["urls"][p]) for p in Z["confirm_pos"] if "/train2017/" in str(Z["urls"][p])][:110]: (IN / "coco/train2017" / u.rsplit("/", 1)[1]).write_bytes(urllib.request.urlopen(u, timeout=30).read())
    sh(PY, str(code / "timing/driver.py")); save(WORK, "timing")
elif what == "verify":
    t = threading.Thread(target=images); t.start(); shutil.copyfile(OUT / "data/dets.npz", IN / "dets.npz"); hub("openai/clip-vit-base-patch32", "google/siglip-base-patch16-224"); t.join()
    import numpy as np
    for lim in (50, 10 ** 6):
        t = time.time(); par(*[("verify.py", "part", str(k), "3", str(lim)) for k in range(3)]); c = [json.loads((WORK / f"check{k}.json").read_text()) for k in range(3)]; say(json.dumps(c))
        assert all(x["corr"] >= 0.98 for y in c for x in y["agreement"].values()); trial_rate(time.time() - t, lim)
        A = [np.load(TMP / f"part{k}.npz") for k in range(3)]
        for key in A[0].files:
            v = A[0][key]
            for a in A[1:]: v = np.where(np.isnan(v), a[key], v)
            say(key, len(v), "missing", int(np.isnan(v).sum())); np.save(WORK / f"{key}.npy", v)
        save(WORK, "verify_trial" if lim == 50 else "verify")
elif what == "llm":
    t = threading.Thread(target=images); t.start(); hub("google/owlv2-base-patch16"); t.join()
    for n, k in ((24, "trial"), (13000, "full")):
        a, b, t = str(TMP / k), str(WORK / k), time.time(); par(("driver.py", "yw", str(n), a), ("driver.py", "owl", str(n), a)); trial_rate(time.time() - t, n)
        par(("driver.py", "check", str(min(200, n)), a)); par(("driver.py", "eval", str(n), a, b)); par(("driver.py", "pairs", b)); save(WORK / k, f"llm/{k}")
say("all done")
