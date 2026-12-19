"""Check the regenerated files against stored evidence, rename + hash them, and print the MANIFEST.tsv rows.
Usage: python verify_regen.py WORK_OUT_DIR   (the out/ dir of regen_run.py). Stdlib only; run in Colab after regen_run.py.
Stored evidence (all first-1000 LVIS-minival AP, x 100):
  minmax s7: OPT 21.50 (range study), REF 21.83 (calsize), std-convert sha1 2307342c54d2...
  minmax s9: OPT 22.88, REF 22.54, sha1 f40584aca164...
  minmax s0: REF 26.83 (v6, calvar summary), sha1 e755cb95a3fe...; OPT per-draw value not stored (OPT-REF mean |diff| over 10 draws 0.223)
  mer s7:    OPT 28.94
Tolerance: 0.5 AP = the pre-registered kernel-path caveat bar of docs/phases/p1-range-estimators.md (mean |OPT-REF| over n=128 draws was 0.22).
PASS = scale control true AND AP within tolerance. sha1 equality with the stored std-convert file is reported separately (exact reproduction, a bonus)."""
import hashlib, json, pathlib, shutil, sys
OUT = pathlib.Path(sys.argv[1]); TOL = 0.5
STORE = OUT / "final"   # download this folder to the Mac: ~/research-store/edgeovd/p1_phone/
REP = json.load(open(next(OUT.glob("ovd_int8_v6_p1phone_report.json"))))
SPEC = [  # file, draw, est, stored AP, stored kind, stored std sha1, source file in OUT
    ("p1ph_minmax_n128_s7.tflite", "lvis_n128_s7", "minmax", 21.50, "OPT", "2307342c54d2a7375a7de53fc0db501d68845bd5", "lvis_n128_s7_minmax_std.tflite"),
    ("p1ph_minmax_n128_s9.tflite", "lvis_n128_s9", "minmax", 22.88, "OPT", "f40584aca164f3769404e2c8eced5fee7357a7d4", "lvis_n128_s9_minmax_std.tflite"),
    ("p1ph_minmax_n128_s0.tflite", "lvis_n128_s0", "minmax", 26.83, "REF", "e755cb95a3fe" , "lvis_n128_s0_minmax_std.tflite"),
    ("p1ph_mer_n128_s7.tflite", "lvis_n128_s7", "mer", 28.94, "OPT", None, "lvis_n128_s7_mer_requant.tflite"),
]
rows, ok_all = [], True
for fn, draw, est, ap, kind, sha_ref, src in SPEC:
    r = REP["cfg_" + draw]; ev = r["evals"].get(f"{est}|first|OPT", {})
    ctrl = bool(r.get("control_minmax_requant_scales_equal_standard_convert")) and bool(r.get("per_image_global_equals_converter_calibration"))
    got = ev.get("AP"); got = None if got is None else round(got * 100, 2)
    ap_ok = got is not None and abs(got - ap) <= TOL
    sha1_std = r.get("std_tflite_sha1"); sha1_eq = (sha1_std or "").startswith(sha_ref) if sha_ref else None
    p = OUT / src; sha256 = hashlib.sha256(p.read_bytes()).hexdigest()
    ok = ctrl and ap_ok; ok_all &= ok
    print(f"{fn}: control={ctrl} AP stored({kind})={ap} regenerated(OPT)={got} within_{TOL}={ap_ok} std_sha1_equals_stored={sha1_eq} sha256={sha256[:16]}.. -> {'PASS' if ok else 'FAIL'}")
    STORE.mkdir(parents=True, exist_ok=True); shutil.copy(p, STORE / fn)
    rows.append(f"p1_phone\t~/research-store/edgeovd/p1_phone/{fn}\t{p.stat().st_size // 1024} KB\t{sha256}\texperiments/p1_phone/regen/regen_run.py (INT8 YOLO-World S v2 {est} n=128 seed {draw[-1]}; regenerated for the phone check; AP {got} vs stored {ap} {kind})\t-")
print("ALL PASS" if ok_all else "SOME FAILED; do not use the failed files")
print("\n".join(rows))
print("# append the rows above to results/edgeovd/MANIFEST.tsv in the repo (tab-separated)")
