"""P1 evidence round on Modal (docs/research/meta/readiness/p1-experiments-prereg.md).
usage: modal run modal_x.py::put_inputs ; modal run modal_x.py::prep ; modal run modal_x.py::exp_a ; modal run modal_x.py::exp_b ; modal run modal_x.py::exp_c
Volume p1x: in/ (draws.json extended by prep, emb.npz, img_order.json, lvis_v1_val.json, names.json), cache/{tr,va} image cache, out/<tag>/ results."""
import modal, os, re, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
img = (modal.Image.from_registry("pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime")
       .apt_install("git", "libgl1", "libglib2.0-0")
       .pip_install("numpy<2", "ultralytics", "lvis", "pycocotools", "setuptools", "opencv-python-headless", "transformers", "git+https://github.com/ultralytics/CLIP.git")
       .env({"YOLO_CONFIG_DIR": "/tmp/yolo", "HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"})
       .add_local_dir(HERE, "/app"))
vol = modal.Volume.from_name("p1x", create_if_missing=True)
app = modal.App("p1x")
SRC = os.path.expanduser("~/research-store/edgeovd/p1r3_smoke/in")


@app.local_entrypoint()
def put_inputs():
    with vol.batch_upload(force=True) as b:
        for f in os.listdir(SRC):
            b.put_file(os.path.join(SRC, f), "/in/" + f)
        b.put_file(os.path.expanduser("~/research-store/edgeovd/p1r3/yw_main/fp32.json"), "/in/fp32_yw.json")
        for f in os.listdir(os.path.expanduser("~/research-store/edgeovd/p1r3/yw_main")):
            if re.match(r"yw_n(8|128)_s\d\.json$", f): b.put_file(os.path.expanduser("~/research-store/edgeovd/p1r3/yw_main/") + f, "/out/R2/" + f)


@app.function(image=img, cpu=2, memory=8192, timeout=3600, volumes={"/vol": vol})
def prep():
    """Extend draws.json with n=8 seeds 10-19 by the committed rule; assert seeds 0-9 reproduce the committed ids."""
    import json, zipfile, urllib.request, numpy as np
    z = "/tmp/tr.zip"
    urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip", z)
    zf = zipfile.ZipFile(z); tr = json.load(zf.open(zf.namelist()[0]))
    ids = sorted(im["id"] for im in tr["images"]); assert len(ids) == 100170, len(ids)
    D = json.load(open("/vol/in/draws.json"))
    if "lvis_n8_s10" in D["draws"]: return "already"
    for s in range(20):
        r = np.random.default_rng([8, s]); d = sorted(ids[j] for j in r.choice(len(ids), 8, replace=False).tolist())
        k = f"lvis_n8_s{s}"
        if s < 10: assert D["draws"][k]["ids"] == d, k
        else: D["draws"][k] = {"pool": "lvis_train", "size": 8, "seed": s, "ids": d}
    json.dump(D, open("/vol/in/draws.json", "w")); vol.commit()
    return "ok", sum(1 for k in D["draws"] if k.startswith("lvis_n8_"))


def _setup():
    import shutil
    w = "/tmp/w"; os.makedirs(w + "/in", exist_ok=True)
    for f in os.listdir("/vol/in"): shutil.copy("/vol/in/" + f, w + "/in/" + f)
    for sub, d in (("tr", "tr"), ("va", "va")):
        os.makedirs(f"/vol/cache/{d}", exist_ok=True)
        if not os.path.exists(f"{w}/{sub}"): os.symlink(f"/vol/cache/{d}", f"{w}/{sub}")
    return w


@app.function(image=img, gpu="L4", cpu=4, memory=16384, timeout=3 * 3600, volumes={"/vol": vol})
def run(tag: str, draws: str, cfg: str = "minmax,mer", n_eval: int = 500):
    """draws: space separated 'size:seed'. One run_study process per draw; results to /vol/out/<tag>."""
    import shutil
    w = _setup(); out = f"/vol/out/{tag}"; os.makedirs(out, exist_ok=True)
    if os.path.exists("/vol/in/fp32_yw.json") and not os.path.exists(out + "/fp32.json"): shutil.copy("/vol/in/fp32_yw.json", out + "/fp32.json")  # stored 500-image FP32 value, not rerun
    for ds in draws.split():
        size, seed = ds.split(":")
        with open(f"{out}/log_n{size}_s{seed}.txt", "a") as lg:
            p = subprocess.Popen(["python3", "/app/run_study.py", "yw", w, out, f"--sizes={size}", f"--seeds={seed}", f"--cfg={cfg}", f"--n_eval={n_eval}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                lg.write(line); lg.flush()
                if "WARNING" not in line: print(line, end="")
            p.wait()
        vol.commit()


@app.function(image=img, gpu="L4", cpu=4, memory=16384, timeout=2 * 3600, volumes={"/vol": vol})
def mech(pairs: str, tag: str = "C", n_img: int = 50):
    """pairs: space separated 'size:seed:dir' where dir is the volume folder with the stored draw json (ranges)."""
    w = _setup(); out = f"/vol/out/{tag}"; os.makedirs(out, exist_ok=True)
    r = subprocess.run(["python3", "/app/mech.py", w, out, pairs, str(n_img)], text=True)
    vol.commit(); return r.returncode


@app.local_entrypoint()
def exp_a():
    D = "8:0 8:1 8:2 128:7"
    r1 = run.remote("A1", D); r2 = run.remote("A2", D)


@app.local_entrypoint()
def exp_b():
    a = run.spawn("B1", " ".join(f"8:{s}" for s in range(10, 15))); b = run.spawn("B2", " ".join(f"8:{s}" for s in range(15, 20)))
    a.get(); b.get()


@app.local_entrypoint()
def prep_main():
    print(prep.remote())


@app.local_entrypoint()
def exp_c():
    p = " ".join([f"8:{s}:R2" for s in range(10)] + [f"8:{s}:{'B1' if s < 15 else 'B2'}" for s in range(10, 20)] + [f"128:{s}:R2" for s in range(10)])
    print(mech.remote(p))
