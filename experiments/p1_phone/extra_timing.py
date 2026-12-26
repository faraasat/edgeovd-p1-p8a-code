"""Rules: docs/phases/p1-phone-extra-prereg.md (parts 1 and 2). python3 extra_timing.py OUT.json [rounds]"""
import json, pathlib, re, struct, subprocess, sys, tempfile, time, statistics as st
A = str(pathlib.Path.home() / "Library/Android/sdk/platform-tools/adb"); R = "/data/local/tmp/"
OUT = pathlib.Path(sys.argv[1]); ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
def ready():
    while subprocess.run([A, "get-state"], capture_output=True, text=True).stdout.strip() != "device": time.sleep(5)
def sh(c): ready(); r = subprocess.run([A, "shell", c], capture_output=True, text=True); return r.stdout + r.stderr
cat = lambda n: subprocess.run([A, "exec-out", "cat", f"{R}yw5_n{n}_int8cc.tflite"], capture_output=True).stdout
ready(); b80, b300 = cat(80), cat(300); w = lambda b, i: struct.unpack_from("<i", b, i)[0]
pos = [i for i in range(0, len(b80), 4) if b80[i:i+4] != b300[i:i+4] and w(b80, i) == 80 and w(b300, i) == 300]
def patch(n):
    b = bytearray(b80)
    for i in pos: struct.pack_into("<i", b, i, n)
    return bytes(b)
p = patch(300); left = [i for i in range(0, len(p), 4) if p[i:i+4] != b300[i:i+4]]
assert len(pos) == 22 and left == [2516, 2520], (len(pos), left)
for n in (150, 600):
    f = pathlib.Path(tempfile.mkdtemp()) / "m"; f.write_bytes(patch(n)); subprocess.run([A, "push", str(f), f"{R}yw5_n{n}_int8cc.tflite"], capture_output=True, check=True)
X, F, G = "--use_xnnpack=true", "--use_xnnpack=true --xnnpack_force_fp16=true", "--use_gpu=true"
CFG = [(f"int8_n{n}", f"yw5_n{n}_int8cc.tflite", X) for n in (80, 150, 300, 600, 1203)] + [
 ("yw_fp32_cpu", "yoloworld_s_fp32.tflite", X), ("yw_fp32_fp16math", "yoloworld_s_fp32.tflite", F), ("yw_fp32_gpu", "yoloworld_s_fp32.tflite", G),
 ("yw_dyn_cpu", "yoloworld_s_dynamic.tflite", X), ("yw_dyn_fp16math", "yoloworld_s_dynamic.tflite", F),
 ("rf_fp32_fp16math", "b4_fp32.tflite", F), ("rf_fp32_gpu", "b4_fp32.tflite", G)]
temp = lambda: int((re.search(r"temperature: (\d+)", sh("dumpsys battery")) or [0, -10])[1]) / 10
res = dict(date=time.strftime("%Y-%m-%d %H:%M"), device="TECNO CE7j mt6768 Android 11", threads=4, runs=15, warmup=3, patched_words=len(pos), rows=[])
for r in range(ROUNDS):
    k = r * 5 % len(CFG)
    for name, m, fl in CFG[k:] + CFG[:k]:
        for _ in range(3):  # a USB drop loses the run: repeat it, count it
          t = temp(); o = sh(f"{R}benchmark_model --graph={R}{m} --num_runs=15 --warmup_runs=3 --num_threads=4 {fl}")
          if "Inference (avg)" in o or "ERROR" in o: break
          res["usb_drops"] = res.get("usb_drops", 0) + 1
        a = re.search(r"Inference \(avg\): ([0-9.e+]+)", o); nodes = re.findall(r"Replacing (\d+) out of (\d+) node", o)
        res["rows"].append(dict(round=r, name=name, ms=round(float(a.group(1)) / 1000, 2) if a else None, temp=t, nodes=nodes, err=None if a else o[-400:]))
        print(r, name, res["rows"][-1]["ms"], t, nodes, flush=True); OUT.write_text(json.dumps(res, indent=1)); time.sleep(10)
med = {n: st.median([x["ms"] for x in res["rows"] if x["name"] == n and x["ms"]] or [float("nan")]) for n, _, _ in CFG}
xs = (80, 300, 1203); ys = [med[f"int8_n{n}"] for n in xs]; mx, my = st.mean(xs), st.mean(ys)
c = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); t0 = my - c * mx
res.update(median_ms=med, line=dict(t0=t0, slope=c, check={n: dict(measured=med[f"int8_n{n}"], line=t0 + c * n, pct=100 * (med[f"int8_n{n}"] / (t0 + c * n) - 1)) for n in (150, 600)}))
OUT.write_text(json.dumps(res, indent=1)); print(json.dumps(res["median_ms"]), json.dumps(res["line"]))
