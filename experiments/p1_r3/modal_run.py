"""Run the P1 baseline round on Modal L4. usage: modal run modal_run.py::main --model yw --seeds "0 1 2 3 4" --cfg minmax,p9999,ada_minmax,ada_mer
Input volume p1b (in/ = draws.json, emb.npz, img_order.json, lvis_v1_val.json, names.json; out/<model>/fp32.json)."""
import modal, os, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
img = (modal.Image.from_registry("pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime")
       .apt_install("git", "libgl1", "libglib2.0-0")
       .pip_install("numpy<2", "ultralytics", "lvis", "pycocotools", "setuptools", "opencv-python-headless", "transformers", "git+https://github.com/ultralytics/CLIP.git")
       .env({"YOLO_CONFIG_DIR": "/tmp/yolo", "HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"})
       .add_local_dir(HERE, "/app"))
vol = modal.Volume.from_name("p1b", create_if_missing=True)
app = modal.App("p1b")


@app.function(image=img, gpu="L4", cpu=4, memory=16384, timeout=4 * 3600, volumes={"/vol": vol})
def run(model: str, seeds: str, cfg: str, sizes: str = "8,128", n_eval: int = 500):
    import shutil
    w = "/tmp/w"; os.makedirs(w + "/in", exist_ok=True)
    for f in os.listdir("/vol/in"): shutil.copy("/vol/in/" + f, w + "/in/" + f)
    out = f"/vol/out/{model}"; os.makedirs(out, exist_ok=True)
    for sd in seeds.split():
        with open(f"{out}/log_s{sd}.txt", "a") as lg:
            p = subprocess.Popen(["python3", "/app/run_study.py", model, w, out, f"--sizes={sizes}", f"--seeds={sd}", f"--cfg={cfg}", f"--n_eval={n_eval}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                lg.write(line); lg.flush()
                if "WARNING" not in line: print(line, end="")
            p.wait()
        vol.commit()


@app.local_entrypoint()
def main(model: str, seeds: str, cfg: str, sizes: str = "8,128", n_eval: int = 500):
    run.remote(model, seeds, cfg, sizes, n_eval)
