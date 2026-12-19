#!/usr/bin/env python3
"""Trace check for papers/P1-bench-tmlr/main.tex.

1. Re-reads every result key behind the vocabulary rows
   (scripts/p8_vocab_trace.py).
2. Checks that every \\cite key exists in the bibliographies, every \\ref has a \\label,
   and every results/ path named in the paper exists in the repository.
3. Generality study (results/p1_gen, gen_text.py): every number in Section "sec:gen" is rebuilt from the OWLv2 summaries.
4. R2 cap-lifted control: every number in the detection-cap sentences is rebuilt from
   results/p1_r2/summary_cap{1000,10000}.json and must appear in main.tex verbatim.
Run from anywhere: python3 papers/P1-bench-tmlr/trace_check.py
"""
import json, os, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
tex = Path(os.environ.get("TRACE_TEX", HERE / "main.tex")).read_text()
fails = []

for script in ("scripts/p8_vocab_trace.py",):
    r = subprocess.run([sys.executable, str(ROOT / script)], capture_output=True, text=True, cwd=ROOT)
    tail = (r.stdout + r.stderr).strip().splitlines()[-1:]
    print(script, "->", tail[0] if tail else "(no output)")
    if r.returncode != 0 or "failures: []" not in (r.stdout + r.stderr):
        fails.append(f"{script} reported failures")

bib = "".join((HERE / f).read_text() for f in ("refs_shared.bib", "refs_p1.bib"))
keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
cited = set()
for m in re.finditer(r"\\cite[a-z]*\{([^}]*)\}", tex):
    cited.update(k.strip() for k in m.group(1).split(","))
missing = sorted(cited - keys)
print(f"citations: {len(cited)} keys, missing: {missing}")
fails += [f"missing bib key {k}" for k in missing]

labels = set(re.findall(r"\\label\{([^}]*)\}", tex))
refs = set(re.findall(r"\\(?:ref|pageref)\{([^}]*)\}", tex))
undef = sorted(refs - labels)
print(f"refs: {len(refs)}, undefined: {undef}")
fails += [f"undefined ref {k}" for k in undef]

paths = set()
for m in re.finditer(r"results/(?:\\allowbreak\s*)?([A-Za-z0-9_./\\]+?)(?=[,;)\s]|$)", tex):
    pth = m.group(1).replace("\\allowbreak", "").replace("\\_", "_").replace("\\", "").rstrip(".")
    paths.add("results/" + pth)
absent = []
for pth in sorted(paths):
    if not (ROOT / pth).exists() and not list((ROOT).glob(pth + "*")):
        absent.append(pth)
print(f"results paths named: {len(paths)}, not found: {absent}")
fails += [f"missing path {p}" for p in absent]

# ---- R2 cap-lifted control (results/p1_r2) ----
def r2_sentences():
    d = {c: json.load(open(ROOT / f"results/p1_r2/summary_cap{c}.json")) for c in (1000, 10000)}
    def m(x):  # signed LaTeX math number, two decimals
        s = f"{x:.2f}"
        return f"${s}$" if x >= 0 else f"$-{s[1:]}$"
    def a(x): return f"{x:.2f}"
    def g(c, sp, n, arm="std", k="dAP"): return d[c][sp]["sizes"][str(n)][arm][k]
    def iv(c, sp, n, arm="std"):
        lo, hi = g(c, sp, n, arm, "lo"), g(c, sp, n, arm, "hi")
        f = lambda v: f"{v:.2f}" if v >= 0 else f"-{abs(v):.2f}"
        return f"$[{f(lo)},{f(hi)}]$"
    def ap(c, sp, n): return d[c][sp]["sizes"][str(n)]["std"]["AP_E"]
    def cfg(c, sp, n): return d[c][sp]["configs"][f"v{n}/std"]["AP_E"]
    def neg(x): return f"$-{abs(x):.2f}$" if x < 0 else f"${x:.2f}$"
    t1, t10 = g(1000, "test", 1203), g(10000, "test", 1203)
    share = (t1 - t10) / t1
    assert 0.4 <= share <= 0.6, f"cap share {share:.2f} no longer 'about half'"
    assert 1.55 <= abs(t10) < 1.65 and abs(t10) > 0 and g(10000, "test", 1203, "std", "hi") < 0
    assert g(10000, "test", 320, "std", "hi") > 0
    assert abs(g(10000, "test", 1203, "ctrl") - g(1000, "test", 1203, "ctrl")) < 0.1
    return [
        f"(80 prompts and 1\\,203 prompts: tune {a(cfg(1000,'tune',80))} and {a(cfg(1000,'tune',1203))}, test {a(cfg(1000,'test',80))} and {a(cfg(1000,'test',1203))})",
        f"the STD drop at 1\\,203 prompts is {neg(t1)} AP at the 1\\,000 cap (interval {iv(1000,'test',1203)}) and {neg(t10)} at 10\\,000 ({iv(10000,'test',1203)})",
        f"about {abs(t10):.1f} AP is left, with an interval that still excludes 0",
        f"On tune the STD drop goes from {neg(g(1000,'tune',1203))} to {neg(g(10000,'tune',1203))} ({iv(10000,'tune',1203)})",
        f"The CTRL drop on test barely moves ({neg(g(1000,'test',1203,'ctrl'))} at 1\\,000 and {neg(g(10000,'test',1203,'ctrl'))} at 10\\,000)",
        f"At 320 prompts the STD drop on test is {neg(g(1000,'test',320))} at 1\\,000 and {neg(g(10000,'test',320))} at 10\\,000, and the second interval ({iv(10000,'test',320)}) includes 0. The rerun has one draw of added classes at each intermediate size, no interval is attached to the difference between caps",
        f"removes about half of the larger drop and leaves {abs(t10):.1f} AP. On the phone GPU",
        f"A control with the cap raised to 10\\,000 shows that about half of the test-split loss comes from the cap and {a(abs(t10))} AP remains",
        f"leaves {a(abs(t10))} AP (CI {neg(g(10000,'test',1203,'std','lo'))} to {neg(g(10000,'test',1203,'std','hi'))})",
    ]

# every sentence must be present exactly once; the checker for old text (3.11, 1.53) is the vocabulary trace above
for s in r2_sentences():
    n = tex.count(s)
    if n != 1:
        fails.append(f"R2 sentence not found exactly once ({n}): {s[:70]}")
print("R2 sentences checked:", len(r2_sentences()))

# ---- generality study (results/p1_gen, OWLv2): sentences and table rows rebuilt from the summaries ----
sys.path.insert(0, str(HERE))
import gen_text
try:
    gs = gen_text.SENTS()   # also asserts the pre-registered rules G0-G3 on the data
    rows = gen_text.table().split("\n")
except AssertionError as e:
    gs, rows = [], []
    fails.append(f"generality pre-registered rule failed on data: {e}")
for s in gs + rows:
    n = tex.count(s)
    if n != 1:
        fails.append(f"generality text not found exactly once ({n}): {s[:70]}")
print("generality sentences and rows checked:", len(gs) + len(rows))


# ---- round 2: simulated INT8 (results/p1_r3, gen_text_r2.py): paragraphs and table rows rebuilt from the summaries ----
import gen_text_r2
try:
    g2 = gen_text_r2.SENTS() + gen_text_r2.table().split("\n")   # also asserts the pre-registered rules on the data
except AssertionError as e:
    g2 = []; fails.append(f"round-2 rule assertion failed: {e}")
for s in g2:
    n = tex.count(s)
    if n != 1:
        fails.append(f"round-2 text not found exactly once ({n}): {s[:70]}")
print("round-2 paragraphs and rows checked:", len(g2))

# ---- baseline round (results/p1_r4, gen_text_r3.py): stronger-baseline paragraphs and table rows rebuilt from the summary ----
import gen_text_r3
try:
    g3 = gen_text_r3.SENTS() + gen_text_r3.table().split("\n")   # asserts the pre-registered rules on the data
except AssertionError as e:
    g3 = []; fails.append(f"baseline-round rule assertion failed: {e}")
for s in g3:
    n = tex.count(s)
    if n != 1:
        fails.append(f"baseline-round text not found exactly once ({n}): {s[:70]}")
print("baseline-round paragraphs and rows checked:", len(g3))

# ---- second phone (results/p1_phone, gen_text_phone.py): paragraphs and table rows rebuilt from the summaries ----
import gen_text_phone
try:
    g4 = gen_text_phone.SENTS() + gen_text_phone.table().split("\n") + gen_text_phone.table3().split("\n")   # asserts the direction and range claims on the data
except AssertionError as e:
    g4 = []; fails.append(f"second-phone assertion failed: {e}")
for s in g4:
    n = tex.count(s)
    if n != 1:
        fails.append(f"second-phone text not found exactly once ({n}): {s[:70]}")
print("second-phone paragraphs and rows checked:", len(g4))

# ---- evidence round (results/p1_x, gen_text_x.py): determinism, 20-draw study, mechanism ----
import gen_text_x
try:
    g5 = gen_text_x.SENTS()   # asserts the pre-registered thresholds on the data
except AssertionError as e:
    g5 = []; fails.append(f"evidence-round assertion failed: {e}")
for s in g5:
    n = tex.count(s)
    if n != 1:
        fails.append(f"evidence-round text not found exactly once ({n}): {s[:70]}")
print("evidence-round paragraphs checked:", len(g5))

print("FAILURES:" if fails else "CLEAN", fails if fails else "")
sys.exit(1 if fails else 0)
