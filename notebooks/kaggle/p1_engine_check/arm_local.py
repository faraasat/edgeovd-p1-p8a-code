"""Raw outputs of XNNPACK against built-in kernels on this machine. Usage: arm_local.py LIB_ROOT MODEL_DIR IMAGE_DIR OUT_JSON   (child mode: one release)"""
import glob, hashlib, json, os, subprocess, sys
N = 8


def child(lib, models, images, out):
    sys.path.insert(0, lib)
    import numpy as np
    from PIL import Image
    from ai_edge_litert.interpreter import Interpreter, OpResolverType as O
    import ai_edge_litert; assert ai_edge_litert.__file__.startswith(lib)
    def lb(p, s=640):
        im = Image.open(p).convert("RGB"); w, h = im.size; r = min(s / w, s / h); nw, nh = round(w * r), round(h * r); c = Image.new("RGB", (s, s), (114, 114, 114))
        c.paste(im.resize((nw, nh), Image.BILINEAR), ((s - nw) // 2, (s - nh) // 2)); return (np.asarray(c, np.float32) / 255.0)[None]
    X = [lb(p) for p in sorted(glob.glob(images + "/*.jpg"))[:N]]; assert len(X) == N; res = {}
    for m in sorted(glob.glob(models + "/*.tflite")):
        Y = {}
        for k, t in (("OPT", O.BUILTIN_WITHOUT_DEFAULT_DELEGATES), ("XNN", O.AUTO)):
            it = Interpreter(model_path=m, num_threads=1, experimental_op_resolver_type=t); it.allocate_tensors(); i = it.get_input_details()[0]; Y[k] = []
            for x in X:
                assert tuple(i["shape"]) == x.shape and i["dtype"] == np.float32, (i["shape"], i["dtype"])
                it.set_tensor(i["index"], x); it.invoke(); Y[k].append([it.get_tensor(o["index"]).copy() for o in it.get_output_details()])
        c = [[float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) for a, b in zip(p, q)] for p, q in zip(Y["OPT"], Y["XNN"])]
        res[os.path.basename(m)[:-7]] = {"worst_corr": round(min(map(min, c)), 4), "mean_corr": round(float(np.mean(c)), 4), "max_abs": round(max(float(abs(a - b).max()) for p, q in zip(Y["OPT"], Y["XNN"]) for a, b in zip(p, q)), 3),
            **{k + "_sha": hashlib.sha1(b"".join(a.tobytes() for p in Y[k] for a in p)).hexdigest()[:8] for k in Y}}
    json.dump(res, open(out, "w"))


if sys.argv[1] == "child": child(*sys.argv[2:6]); sys.exit()
root, models, images, out = sys.argv[1:5]; vs = sorted((v for v in os.listdir(root) if os.path.isdir(f"{root}/{v}/ai_edge_litert")), key=lambda v: [int(x) for x in v.split(".")]); R = {}
ps = []
for v in vs:
    ps.append((v, subprocess.Popen([sys.executable, __file__, "child", f"{root}/{v}", models, images, f"{root}/{v}.json"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)))
    if len(ps) % 5 == 0: [p.wait() for _, p in ps]
for v, p in ps:
    e = p.communicate()[1]; R[v] = json.load(open(f"{root}/{v}.json")) if p.returncode == 0 else {"error": e[-300:]}
    print(v, R[v].get("error") or {k[5:]: (r["worst_corr"], r["mean_corr"], r["max_abs"], r["OPT_sha"], r["XNN_sha"]) for k, r in R[v].items()})
json.dump(R, open(out, "w"), indent=1)
