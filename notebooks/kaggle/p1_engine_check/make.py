"""Builds the Kaggle scripts from the pilot's S0 script (same detector code) and body.py."""
import json, pathlib, re
H = pathlib.Path(__file__).parent; P = H.parent / "p1_loss_limit"; T = (P / "S0/run.py").read_text(); sha = {k: v for d in json.loads((P / "cloud_fresh/tflite_sha1.json").read_text()).values() for k, v in d.items()}
def sub(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:80]); return t.replace(a, b)
i = T.index("\nimport onnx\n"); T = T[:i] + "\nimport numpy as np, gzip\n"
T, n = re.subn(r'^pip\("ultralytics".*?"pillow"\)$', 'pip("ultralytics==8.4.191", "lvis==0.5.3", "ai-edge-litert==2.1.2", "git+https://github.com/ultralytics/CLIP.git")', T, flags=re.S | re.M); assert n == 1
T = sub(T, '"onnx2tf", ', "") if '"ultralytics", "torch", "onnx2tf", ' in T else T
T = sub(T, 'if sys.argv[8] == "XNN23": sys.path.insert(0, "/opt/l23")      # same file, newer runtime (2.3.0)', 'import os, hashlib; sys.path.insert(0, os.environ["LRT_DIR"])')
T = sub(T, 'assert ai_edge_litert.__file__.startswith("/opt/l23") == (sys.argv[8] == "XNN23"), ai_edge_litert.__file__', 'assert ai_edge_litert.__file__.startswith(os.environ["LRT_DIR"]), ai_edge_litert.__file__; H = hashlib.sha1()')
T = sub(T, '"XNN": OpResolverType.AUTO, "XNN23": OpResolverType.AUTO', '"XNN": OpResolverType.AUTO')
T = sub(T, 'it.set_tensor(inp["index"], x[None]); it.invoke()', 'it.set_tensor(inp["index"], x[None]); it.invoke(); [H.update(it.get_tensor(o["index"]).tobytes()) for o in outs]')
T = sub(T, 'json.dump(res, open(out, "w"))\n\'\'\'', 'open(out + ".sha", "w").write(H.hexdigest()); json.dump(res, open(out, "w"))\n\'\'\'')
for part, n in (("smoke", 12), ("versions", 100), ("trigger", 100), ("recheck", 100)):
    s = sub(T, '"first": ev_all[:N_EVAL], "sub": ev_all[:min(300, N_EVAL)]', f'"first": ev_all[:{n}]') + f'\nPART = "{part}"\nSHA = json.loads(\'\'\'{json.dumps({k: sha[k] for k in ("lvis_n8_s4_minmax", "lvis_n128_s7_minmax", "lvis_n128_s4_mer", "lvis_n128_s4_p9999")})}\'\'\')\n' + f"MINI = {(H / 'minimal_bmm.py').read_text()!r}\n" + (H / "body.py").read_text()
    compile(s, part, "exec"); o = H / part; o.mkdir(exist_ok=True); (o / "run.py").write_text(s); slug = f"edgeovd-engine-check-{part}"
    (o / "kernel-metadata.json").write_text(json.dumps({"id": f"<kaggle-user>/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_internet": "true",
        "dataset_sources": ["awsaf49/coco-2017-dataset", "alexanderyyy/lvis-v1-valid", "<kaggle-user>/edgeovd-int8-engine-check"], "competition_sources": [], "kernel_sources": []}))
print("ok")
