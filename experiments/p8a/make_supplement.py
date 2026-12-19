"""Build the supplementary bundle for P8-null A in $RESEARCH_STORE (not published anywhere).
  python experiments/p8a/make_supplement.py
Copies code, protocols, small result files and the trace script, writes README.md and MANIFEST.tsv (sha256), zips."""
import hashlib, os, pathlib, shutil, zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
store = pathlib.Path(os.environ.get("RESEARCH_STORE", pathlib.Path.home() / "research-store"))
out = store / "edgeovd" / "p8a-supplement"
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
items = [
    "papers/P8-null-A-edge-levers/trace_check.py", "papers/P8-null-A-edge-levers/number-trace.md",
    "papers/P8-null-A-edge-levers/main.tex", "papers/P8-null-A-edge-levers/refs_A.bib", "papers/P8-null-A-edge-levers/assemble.py", "papers/P8-null-A-edge-levers/mutation_test.py",
    "papers/P8-null-A-edge-levers/main_skeleton.tex", "papers/P8-null-A-edge-levers/parts", "papers/P8-null-A-edge-levers/recall_by_rank.pdf", "papers/P8-null-A-edge-levers/fate_by_iou.pdf",
    "experiments/p8a", "src/llmcv/cascade.py", "src/llmcv/decode_levers.py", "scripts/levers", "scripts/llmcv",
    "docs/phases/p8a-generality-prereg.md", "docs/phases/p8-decode-levers.md", "docs/phases/p8-prompt-levers.md",
    "results/p8a", "results/levers", "scripts/p8a_add_norm_ci.py", "docs/research/scout/eval_audit_feasibility.json",
]
for it in items:
    p = ROOT / it
    if not p.exists():
        continue
    d = out / "repo" / it
    d.parent.mkdir(parents=True, exist_ok=True)
    if p.is_dir():
        shutil.copytree(p, d, ignore=shutil.ignore_patterns("__pycache__", "*.pt", "*.npz"))
    else:
        shutil.copy(p, d)
(out / "README.md").write_text("""# Supplementary material: P8-null A (training-free levers for open-vocabulary detection)

Contents (paths mirror the research repository):
- `repo/papers/P8-null-A-edge-levers/trace_check.py`: re-reads every committed result file and asserts each number printed in main.tex; `number-trace.md` is its output. Run `python3 trace_check.py` from a checkout that has the same `results/` layout (needs only the Python standard library and git history for the git checks; those are skipped without history).
- `repo/papers/P8-null-A-edge-levers/`: `assemble.py` builds main.tex from `parts/` and the summary; `mutation_test.py` checks that no printed number can change unnoticed (0 survivors).
- `repo/experiments/p8a/`: capture (GPU, two detectors), evaluate (CPU, LVIS Fixed AP, paired and category bootstrap), analyze (summary and figures), Dockerfile and run.sh used on Cloud Run, make_supplement.py.
- `repo/src/llmcv/`: numpy evaluator `cascade.py` (LvisFast) and NMS/selection code `decode_levers.py`.
- `repo/scripts/levers`, `repo/scripts/llmcv`: scripts of the 21-row study. `repo/scripts/p8a_add_norm_ci.py` adds the normal intervals of Table 3 to the summary.
- `repo/docs/phases/`: the protocols (registrations and amendments).
- `repo/results/p8a/summary.json`, `repo/results/levers/`: small result files read by the trace.
Raw detection pools (about 3 GB) are not included; they can be regenerated with `capture.py` (about two GPU-hours on one L4) from LVIS v1 val annotations and COCO images. Licences: YOLO-World weights are used through ultralytics (AGPL-3.0) for measurement only; OWLv2 is Apache-2.0; LVIS annotations CC BY 4.0; COCO images are subject to the Flickr terms.
This bundle is not publicly released. It is available to reviewers on request.
""")
rows = []
for f in sorted(out.rglob("*")):
    if f.is_file():
        rows.append(f"{f.relative_to(out)}\t{f.stat().st_size}\t{hashlib.sha256(f.read_bytes()).hexdigest()}")
(out / "MANIFEST.tsv").write_text("path\tbytes\tsha256\n" + "\n".join(rows) + "\n")
z = store / "edgeovd" / "p8a-supplement.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(out.rglob("*")):
        if f.is_file():
            zf.write(f, f.relative_to(out))
print(z, z.stat().st_size, len(rows), "files")
