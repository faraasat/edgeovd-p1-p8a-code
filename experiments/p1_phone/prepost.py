"""Part 3 of docs/phases/p1-phone-extra-prereg.md. python3 prepost.py JAR IMGDIR OUT.json"""
import json, os, pathlib, re, statistics as st, sys, time
from phone_common import *
JAR, IM, OUT = sys.argv[1], pathlib.Path(sys.argv[2]).expanduser(), pathlib.Path(sys.argv[3]).expanduser(); D = W + "pp"
gt = json.load(open(pathlib.Path(__file__).resolve().parents[2] / "data/p13_coco_ann/annotations/instances_val2017.json"))
ids = [i for i in sorted(x["id"] for x in gt["images"])[:500] if (IM / f"{i:012d}.jpg").exists()][:20]; assert len(ids) == 20
sh(f"mkdir -p {D}"); push(JAR, W + "prepost.jar"); [push(IM / f"{i:012d}.jpg", f"{D}/{i:012d}.jpg") for i in ids]
path, ins, outs = prepare("yw_v4_r1_int8_full.tflite"); print(ins, outs)
def tok(s):  # upper case: channels first; the reordering is not timed
    if s[1] == s[2] and s[3] in (64, 80): return ("b" if s[3] == 64 else "c") + str(s[1])
    assert s[2] == s[3] and s[1] in (64, 80), s; return ("B" if s[1] == 64 else "C") + str(s[2])
order = ",".join(tok(o["shape"]) for o in outs)
java = lambda n: sh(f"CLASSPATH={W}prepost.jar app_process /system/bin PrePost {D} {n} {order}")
java(0)
for i in ids: r = sh(cmd(path, ins[0], f"{D}/{i:012d}.in", f"{D}/{i:012d}.out", "--use_xnnpack=true")); assert "Inference (avg)" in r, r[-500:]
o = java(5); rows = [l.split()[1:] for l in o.splitlines() if l.startswith("ROW")]; assert len(rows) == 100, o[-1500:]
q = lambda v: dict(median=round(st.median(v), 2), p95=round(sorted(v)[int(.95 * len(v))], 2), min=round(min(v), 2), max=round(max(v), 2))
c = [[float(x) for x in r[2:]] for r in rows]; names = ["jpeg", "letterbox", "tail_0.001", "tail_0.25"]
m = [float(re.search(r"Inference \(avg\): ([0-9.e+]+)", sh(f"{R}benchmark_model --graph={R}head_n80_fp32_input.tflite --num_runs=15 --warmup_runs=3 --num_threads=4 --use_xnnpack=true")).group(1)) / 1000 for _ in range(3)]
res = dict(date=time.strftime("%Y-%m-%d %H:%M"), ids=ids, order=order, passes=5, parts={n: q([x[k] for x in c]) for k, n in enumerate(names)},
 total_app=q([x[0] + x[1] + x[3] for x in c]), total_scoring=q([x[0] + x[1] + x[2] for x in c]), no_jpeg_app=q([x[1] + x[3] for x in c]), candidates={"0.001": q([x[4] for x in c]), "0.25": q([x[6] for x in c])}, kept={"0.001": q([x[5] for x in c]), "0.25": q([x[7] for x in c])}, matching_ms=m, rows=rows)
OUT.write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k != "rows"})
