"""Builds smoke/ and full/ Kaggle scripts: OWL-ViT pilot template (set-up code only) + tail.py."""
import json, pathlib
H = pathlib.Path(__file__).parent; P = H.parent / "owlvit_int8_pilot"; T = (P / "pilot/run.py").read_text(); assert T.count("\nFL = {}\n") == 1; T = T[:T.index("\nFL = {}\n")] + "\n"
for part in ("smoke", "full"):
    s = T + f'PART = "{part}"\n' + (H / "tail.py").read_text(); compile(s, part, "exec"); o = H / part; o.mkdir(exist_ok=True); (o / "run.py").write_text(s); n = f"edgeovd-engine-second-{part}"
    k = json.loads((P / "pilot/kernel-metadata.json").read_text()); k.update(id=f"<kaggle-user>/{n}", title=n, kernel_sources=["<kaggle-user>/edgeovd-owlvit-int8-diag", "<kaggle-user>/edgeovd-owlvit-int8-pilot"]); (o / "kernel-metadata.json").write_text(json.dumps(k))
