"""Modal port of the Colab regeneration (RUNBOOK.md + notebook cells 2-6 and the x86 baseline of cell 7). CPU only, nothing private uploaded.
usage: modal run experiments/p1_phone/regen/modal_regen.py   (runs draws s7, s9, s0 in 3 parallel containers, then one bundle container)
Volume p1regen holds the outputs; fetch with: modal volume get p1regen bundle_out <dest>. Delete the volume and app afterwards.
Same code path as Colab: colab_setup.sh pins, fetch_calib.py, make_colab_script.py, regen_run.py (draw list filtered per container), verify_regen.py, notebook cell 6/7."""
import json, os, pathlib, re, subprocess, sys
import modal

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2] if len(HERE.parents) > 2 else HERE
W = "/content/p1regen"
img = (modal.Image.debian_slim(python_version="3.12")
       .apt_install("git", "curl", "unzip", "libgl1", "libglib2.0-0")
       .pip_install("torch==2.11.0", "torchvision", index_url="https://download.pytorch.org/whl/cpu", extra_index_url="https://pypi.org/simple")
       .pip_install("tensorflow==2.20.0", "ai-edge-litert==2.1.2", "ultralytics==8.4.191", "onnx2tf==2.6.9", "numpy==2.2.6", "lvis==0.5.3",
                    "onnx", "onnxsim", "onnxruntime", "tf_keras", "onnx_graphsurgeon", "sng4onnx", "pillow", "pycocotools", "opencv-python-headless", "git+https://github.com/ultralytics/CLIP.git")
       .env({"YOLO_CONFIG_DIR": "/tmp/yolo", "PYTHONUNBUFFERED": "1", "TF_CPP_MIN_LOG_LEVEL": "2"})
       .add_local_dir(str(HERE.parent), "/app/repo/experiments/p1_phone", copy=True, ignore=["__pycache__", "testlab"])
       .add_local_file(str(REPO / "configs/ovd_int8_v6_calsize_draws.json"), "/app/repo/configs/ovd_int8_v6_calsize_draws.json", copy=True)
       .add_local_file(str(REPO / "notebooks/kaggle/ovd_int8_v6_range/template_range.py"), "/app/repo/notebooks/kaggle/ovd_int8_v6_range/template_range.py", copy=True))
vol = modal.Volume.from_name("p1regen", create_if_missing=True)
app = modal.App("p1regen")
RG = "/app/repo/experiments/p1_phone/regen"


def sh(cmd, **k):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **k)


@app.function(image=img, cpu=4, memory=16384, timeout=5 * 3600, volumes={"/vol": vol})
def regen(draw: str):
    for d in ("input/coco/annotations", "input/coco/val2017", "input/coco/train2017", "temp", "working", "out"):
        os.makedirs(f"{W}/{d}", exist_ok=True)
    pathlib.Path(f"{W}/input/coco/annotations/instances_val2017.json").write_text("")
    sh(f"cd {W}/input/coco && curl -sL -O http://images.cocodataset.org/zips/val2017.zip && unzip -q -o val2017.zip && rm val2017.zip && ls val2017 | wc -l")
    sh(f"python {RG}/fetch_calib.py {W}")
    sh(f"cd {RG} && python make_colab_script.py --work {W}")
    full = json.load(open(f"{RG}/regen_cfg.json"))
    flt = dict(full); flt["configs"] = [c for c in full["configs"] if c["name"] == draw]; assert len(flt["configs"]) == 1
    t = open(f"{RG}/regen_run.py").read(); a, b = json.dumps(full), json.dumps(flt)
    assert t.count(a) == 1; open(f"{RG}/regen_run_{draw}.py", "w").write(t.replace(a, b))
    os.chdir(W)
    with open(f"{W}/run.log", "w") as lg:
        p = subprocess.Popen(["python", f"{RG}/regen_run_{draw}.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            lg.write(line); lg.flush()
            if any(s in line for s in ("cfg_", "retry", "Error", "error")) and "WARNING" not in line: print(line[:600], end="", flush=True)
        p.wait()
    assert p.returncode == 0, p.returncode
    dst = f"/vol/out_{draw}"; sh(f"rm -rf {dst}; mkdir -p {dst}; cp -r {W}/working/out/. {dst}/; cp {W}/run.log {dst}/run.log")
    if draw.endswith("s7"):
        sh(f"cp {W}/working/common.py {W}/working/params.pt {W}/working/jobs_first.json {dst}/")
        sh(f"cp $(find {W} -name lvis_v1_val.json | head -1) {dst}/lvis_v1_val.json")
        J = json.load(open(f"{W}/working/jobs_first.json")); os.makedirs(f"{dst}/imgs", exist_ok=True)
        for pth in J["paths"][:100]: sh(f"cp {pth} {dst}/imgs/")
    vol.commit()
    return p.returncode


@app.function(image=img, cpu=4, memory=16384, timeout=3 * 3600, volumes={"/vol": vol})
def bundle():
    vol.reload()
    out = f"{W}/working/out"; os.makedirs(f"{out}/final", exist_ok=True); os.makedirs(f"{W}/temp/lvisval", exist_ok=True); os.makedirs(f"{W}/input/coco/val2017", exist_ok=True)
    rep = {}
    for d in ("lvis_n128_s7", "lvis_n128_s9", "lvis_n128_s0"):
        sh(f"cp -r /vol/out_{d}/. {out}/ 2>/dev/null || true")
        rep.update({k: v for k, v in json.load(open(f"/vol/out_{d}/ovd_int8_v6_p1phone_report.json")).items() if k.startswith("cfg_")})
    json.dump(rep, open(f"{out}/ovd_int8_v6_p1phone_report.json", "w"))
    s7 = "/vol/out_lvis_n128_s7"
    sh(f"cp {s7}/common.py {s7}/params.pt {s7}/jobs_first.json {W}/working/; cp {s7}/lvis_v1_val.json {W}/temp/lvisval/; cp {s7}/imgs/* {W}/input/coco/val2017/")
    r = subprocess.run(["python", f"{RG}/verify_regen.py", out], capture_output=True, text=True); print(r.stdout, r.stderr[-1500:], flush=True)
    pathlib.Path(f"{W}/verify.txt").write_text(r.stdout)
    if "ALL PASS" not in r.stdout:
        sh(f"mkdir -p /vol/bundle_out; cp {W}/verify.txt /vol/bundle_out/; cp {out}/*.json /vol/bundle_out/ 2>/dev/null || true"); vol.commit(); return "FAIL"
    nb = json.load(open("/app/repo/experiments/p1_phone/p1_phone_colab.ipynb"))
    code = re.search(r'code = r"""(.*?)"""\n', "".join(nb["cells"][12]["source"]), re.S).group(1)
    code = code.replace('shapes = [list(o["shape"]) for o in outs]', 'shapes = [[int(v) for v in o["shape"]] for o in outs]')  # new litert returns np.int32
    pathlib.Path("/content/mk_bundle.py").write_text(code); sh("python -I /content/mk_bundle.py")
    sh(f"python {RG}/../ap_from_outputs.py --bundle /content/p1_phone_bundle --params /content/p1_phone_bundle/params.pt --common /content/p1_phone_bundle/common.py --lvis {W}/temp/lvisval/lvis_v1_val.json --x86 --keep-ref 3 --out /content/p1_phone_bundle/x86_baseline.json 2>&1 | grep -v WARNING | tail -12")
    sh(f"rm -rf /vol/bundle_out; mkdir -p /vol/bundle_out; cp -r /content/p1_phone_bundle/. /vol/bundle_out/; cp {W}/verify.txt {out}/ovd_int8_v6_p1phone_report.json /vol/bundle_out/; cp -r {out}/final /vol/bundle_out/final")
    vol.commit(); return "OK"


@app.local_entrypoint()
def main():
    hs = [regen.spawn(d) for d in ("lvis_n128_s7", "lvis_n128_s9", "lvis_n128_s0")]
    print("regen rc", [h.get() for h in hs], flush=True)
    print("bundle", bundle.remote())


@app.local_entrypoint()
def bundle_only():
    print("bundle", bundle.remote())


@app.function(image=img, cpu=4, memory=16384, timeout=2 * 3600, volumes={"/vol": vol})
def baseline():
    vol.reload()
    sh("rm -rf /content/p1_phone_bundle; mkdir -p /content/p1_phone_bundle; cp -r /vol/bundle_out/. /content/p1_phone_bundle/; mkdir -p /content/p1regen/temp/lvisval")
    sh("python /app/repo/experiments/p1_phone/ap_from_outputs.py --bundle /content/p1_phone_bundle --params /content/p1_phone_bundle/params.pt --common /content/p1_phone_bundle/common.py --lvis /content/p1_phone_bundle/lvis_v1_val.json --x86 --keep-ref 3 --out /content/p1_phone_bundle/x86_baseline.json 2>&1 | grep -v WARNING | tail -12")
    sh("cp /content/p1_phone_bundle/x86_baseline.json /vol/bundle_out/; cp -r /content/p1_phone_bundle/ref /vol/bundle_out/ref")
    vol.commit()


@app.local_entrypoint()
def baseline_only():
    baseline.remote()
