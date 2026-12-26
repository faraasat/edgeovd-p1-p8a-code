"""Packs sizes.py, the prompt driver and the shared code into run.py."""
import base64, io, json, pathlib, tarfile
H = pathlib.Path(__file__).resolve().parent; R = H.parents[2]
b = io.BytesIO(); t = tarfile.open(fileobj=b, mode="w:gz")
for f in (H / "sizes.py", H.parent / "p8a_prompts/driver.py", *(R / "experiments/p8a" / x for x in ("capture.py", "evaluate.py", "selection_large.py", "small_set_test.py", "effect_shape.py"))): t.add(f, f.name)
for x in ("__init__", "cascade", "conformal"): t.add(R / f"src/llmcv/{x}.py", f"src/llmcv/{x}.py")
t.close()
(H / "run.py").write_text(f'''import base64, io, os, subprocess, sys, tarfile
os.makedirs("/kaggle/temp/code", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{base64.b64encode(b.getvalue()).decode()}"))).extractall("/kaggle/temp/code")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "git+https://github.com/ultralytics/CLIP.git"], check=True)
subprocess.run([sys.executable, "/kaggle/temp/code/sizes.py"], check=True)
''')
(H / "kernel-metadata.json").write_text(json.dumps(dict(id="<kaggle-user>/p8a-prompt-sizes", title="p8a-prompt-sizes", code_file="run.py", language="python", kernel_type="script", is_private="true", enable_gpu="true", enable_internet="true", machine_shape="NvidiaTeslaT4", dataset_sources=["awsaf49/coco-2017-dataset", "alexanderyyy/lvis-v1-valid"], competition_sources=[], kernel_sources=[]), indent=1))
