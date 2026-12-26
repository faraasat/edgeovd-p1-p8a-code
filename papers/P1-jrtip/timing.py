"""Real-time quantities for the JRTIP version of P1, from stored phone runs. No new measurement.
python3 papers/P1-jrtip/timing.py  -> results/p1_phone/timing_budget.json and ESM_2.csv
Raw A07 list: $RESEARCH_STORE/edgeovd/p1_phone/phone_out_a07_n50/*.latency_us.txt (copied into the json once)."""
import json, os, pathlib, statistics as st, csv
R = pathlib.Path(__file__).resolve().parents[2] / "results"; A = R / "android"; OUT = R / "p1_phone/timing_budget.json"
RAW = pathlib.Path(os.path.expanduser(os.environ.get("RESEARCH_STORE", "~/research-store"))) / "edgeovd/p1_phone/phone_out_a07_n50"
TF = 1000 / 30
def med(f, d="cpu"): return json.loads((A / f"{f}.json").read_text())["delegates"][d]["median_ms"]
def budget(c): return dict(ms=round(c, 3), rate=round(1000 / c, 2), age_lo=round(c), age_hi=round(c + TF), stale=round(2 * c + TF), speed=round(1000 / (3 * (c + TF)), 2))
cfg = {"yw80_fp32": med("ovd_v5_yw5_n80_fp32"), "yw80_fp32_ladder": med("yoloworld_s_fp32_v80"), "yw80_fp16": med("yoloworld_s_fp32_v80", "cpu_fp16"),
 "yw80_dyn": med("yoloworld_s_dynamic_v80"), "yw80_dyn_fp16": med("yoloworld_s_dynamic_v80", "cpu_fp16"), "yw80_gpu": med("yoloworld_s_fp32_v80_gpu_nnapi", "gpu"),
 "yw80_cut": med("yoloworld_s_int8_cut_v4"), "yw80_floathead": med("yoloworld_s_int8_embbox_v4"), "yw80_int8": med("ovd_v5_yw5_n80_int8cc"), "yw300_int8": med("ovd_v5_yw5_n300_int8cc"),
 "yw1203_int8": med("ovd_v5_yw5_n1203_int8cc"), "yw1203_fp32": med("ovd_v5_yw5_n1203_fp32"), "rf_fp32": med("rfdetr_s_gpu_b4_fp32"), "rf_fp16": med("rfdetr_s_gpu_b4_fp32", "cpu_fp16"),
 "rf_gpu": med("rfdetr_s_gpu_b4_fp32", "gpu"), "rf_dyn_fp16": med("rfdetr_s_tanh_dynamic_int8", "cpu_fp16")}
c = (cfg["yw1203_int8"] - cfg["yw80_int8"]) / 1123; t0 = cfg["yw80_int8"] - 80 * c
if RAW.exists():
    raw = {f.name.split(".")[0]: [round(float(x) / 1000, 3) for x in f.read_text().split()] for f in sorted(RAW.glob("*.latency_us.txt"))}
else: raw = json.loads(OUT.read_text())["a07_cold_ms"]
def q(v): v = sorted(v); n = len(v); return dict(n=n, min=v[0], median=round(st.median(v), 3), p90=v[int(.9 * n)], p95=v[int(.95 * n)], max=v[-1], mean=round(st.mean(v), 1))
rep = {r["name"]: [x["avg_ms"] for x in r["reps"]] for r in json.loads((A / "p5_latency_v2.json").read_text())["results"] if r["name"].startswith("yw5")}
res = dict(frame_ms=TF, budgets={k: budget(v) for k, v in cfg.items()}, prompt=dict(t0=round(t0, 1), c=round(c, 4), max_prompts={str(D): int((D - t0) / c) for D in (330, 340, 350, 360, 370)}),
 repeats=rep, a07=dict({k: q(v) for k, v in raw.items()}, all=q(sum(raw.values(), []))), a07_over_2000=sum(x > 2000 for v in raw.values() for x in v), a07_over_1500=sum(x > 1500 for v in raw.values() for x in v), a07_under_500=sum(x < 500 for v in raw.values() for x in v), a07_cold_ms=raw)
OUT.write_text(json.dumps(res, indent=1))
if __name__ == "__main__":
    for k, v in res.items():
        if k != "a07_cold_ms": print(k, json.dumps(v))
    with open(R / "p1_phone/a07_cold_latency.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["build", "image_position", "cold_latency_ms"]); [w.writerow([k, i + 1, x]) for k, v in raw.items() for i, x in enumerate(v)]
