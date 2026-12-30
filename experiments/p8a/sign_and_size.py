"""How far can a small LVIS set be trusted: direction against size of a change. Descriptive, written after the subset runs.
Usage: sign_and_size.py small_set_test.json prompt_sizes.json OUT. Reads stored summaries only (40 random subsets per size)."""
import json, sys

NAMES = {"P1": "Budget 100 to 300, YOLO-World", "P2": "Budget 100 to 300, OWLv2", "P3": "Class-agnostic NMS, YOLO-World", "P4": "Class-agnostic NMS, OWLv2",
         "P5": "Threshold 0.05, YOLO-World", "P6": "Photo prompt, OWLv2", "P7": "Synonym mean, OWLv2"}
SIZES = ("500", "1000", "2000", "4000", "8000")

if __name__ == "__main__":
    a, b = (json.load(open(p))["contrasts"] for p in sys.argv[1:3])
    rows = {**{NAMES.get(k, k): v for k, v in a.items()}, **b}
    out = {}
    for k, v in rows.items():
        f = v["full_d"]
        out[k] = {"full": f, **{n: {"mean_over_full": round(v["by_size"][n]["d"] / f, 3), "wrong_sign_pct": v["by_size"][n].get("wrong_sign_pct")} for n in SIZES if n in v["by_size"]}}
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    for k, v in out.items():
        print(f"{k:38s} {v['full']:8.3f} ", *(f"{v[n]['mean_over_full']:.2f}/{v[n]['wrong_sign_pct']}" for n in SIZES if n in v))
