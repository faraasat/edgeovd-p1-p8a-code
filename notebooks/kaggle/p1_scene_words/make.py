"""Packs driver.py and lists.json into run.py."""
import base64, io, json, pathlib, tarfile
H = pathlib.Path(__file__).resolve().parent; b = io.BytesIO(); t = tarfile.open(fileobj=b, mode="w:gz"); [t.add(H / f, f) for f in ("driver.py", "lists.json")]; t.close()
(H / "run.py").write_text(f'''import base64, io, os, subprocess, sys, tarfile
os.makedirs("/kaggle/temp/code", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{base64.b64encode(b.getvalue()).decode()}"))).extractall("/kaggle/temp/code")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "lvis", "git+https://github.com/ultralytics/CLIP.git"], check=True)
subprocess.run([sys.executable, "/kaggle/temp/code/driver.py"], check=True)
''')
(H / "kernel-metadata.json").write_text(json.dumps(dict(id="<kaggle-user>/p1-scene-words", title="p1-scene-words", code_file="run.py", language="python", kernel_type="script", is_private="true", enable_gpu="true", enable_internet="true", machine_shape="NvidiaTeslaT4", dataset_sources=["awsaf49/coco-2017-dataset", "alexanderyyy/lvis-v1-valid"])))
