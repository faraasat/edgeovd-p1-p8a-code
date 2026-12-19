"""Build payload/ for the test APK (run on Colab, not on the Mac).
usage: python prep_payload.py MODELS_DIR IMAGES_DIR TEXT_BIN N_IMAGES THREADS model1.tflite model2.tflite ...
 - images: first N sorted *.jpg, letterboxed to 640 exactly as scripts/bench/p1_phone_arm_common.py, stored uint8.
 - TEXT_BIN: the 1203x512 float32 LVIS prompt tensor (same bytes the TECNO run fed as second input).
 - models: the original (not the ':'-renamed) files; the Java Interpreter finds inputs by index and shape.
 Writes sha1 of every payload file to payload/SHA1.txt (record in the manifest)."""
import sys, json, hashlib, pathlib, shutil
import numpy as np
from PIL import Image
md, idr, txt, n, thr, *models = sys.argv[1:]
P = pathlib.Path(__file__).parent / "payload"; P.mkdir(exist_ok=True)
def letterbox(im, size=640):
    w, h = im.size; r = min(size/w, size/h); nw, nh = round(w*r), round(h*r)
    c = Image.new("RGB", (size, size), (114, 114, 114)); c.paste(im.resize((nw, nh), Image.BILINEAR), ((size-nw)//2, (size-nh)//2))
    return np.asarray(c, dtype=np.uint8)
imgs = sorted(pathlib.Path(idr).glob("*.jpg"))[:int(n)]
names = []
for p in imgs:
    nm = f"img_{p.stem}.u8"; letterbox(Image.open(p).convert("RGB")).tofile(P/nm); names.append(nm)
shutil.copy(txt, P/"text.bin")
for m in models: shutil.copy(pathlib.Path(md)/m, P/m)
json.dump({"models": models, "images": names, "threads": int(thr)}, open(P/"manifest.json", "w"))
open(P/"SHA1.txt", "w").write("".join(f"{hashlib.sha1(f.read_bytes()).hexdigest()}  {f.name}\n" for f in sorted(P.iterdir()) if f.name != "SHA1.txt"))
print("payload MB:", sum(f.stat().st_size for f in P.iterdir())/1e6)
