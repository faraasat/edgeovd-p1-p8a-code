"""Text of the generality subsection (Section 'sec:gen') of main.tex, built from results/p1_gen/*.json.
trace_check.py checks that every pinned sentence in SENTS() appears exactly once in main.tex; `python3 gen_text.py` prints the subsection."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
D = {(d, c): json.load(open(ROOT / f"results/p1_gen/owlv2_{d}_cap{c}_summary.json")) for d in ("lvis", "oi") for c in (1000, 10000)}
YW = {c: json.load(open(ROOT / f"results/p1_r2/summary_cap{c}.json")) for c in (1000, 10000)}
BIG = {"lvis": "1203", "oi": "601"}

def m(x):
    s = f"{abs(x):.2f}"
    return f"${s}$" if round(x, 2) >= 0 and x >= 0 else (f"$-{s}$" if round(x, 2) != 0 else "$0.00$")
def iv(lo, hi):
    f = lambda v: f"{v:.2f}" if v >= 0 else f"-{abs(v):.2f}"
    return f"$[{f(lo)},{f(hi)}]$"
def g(d, c, sp, n=None, arm="std", k="dAP"):
    return D[(d, c)][sp]["sizes"][n or BIG[d]][arm][k]
def ap80(d, c, sp): return D[(d, c)][sp]["sizes"]["80"]["std"]["AP_E"]
def cell(d, c, sp):
    return f"{m(g(d,c,sp))} {iv(g(d,c,sp,k='lo'), g(d,c,sp,k='hi'))}"
def yw(c, sp): return YW[c][sp]["sizes"]["1203"]["std"]["dAP"]

def checks():
    for d in ("lvis", "oi"):
        for sp in ("tune", "test"):
            assert abs(g(d, 10000, sp)) <= 0.05 and abs(g(d, 10000, sp, arm="ctrl")) <= 0.05, "G0"
            assert g(d, 1000, sp, k="hi") < 0, "G3/G1 interval"
            for n in D[(d, 1000)][sp]["sizes"]:
                assert abs(g(d, 1000, sp, n, "ctrl")) <= 0.05, "G2"
    for sp in ("tune", "test"):
        assert g("lvis", 1000, sp, k="hi") < -0.5, "G1"

def SENTS():
    checks()
    S = []
    S.append(f"On LVIS the STD drop at 1\\,203 prompts is {cell('lvis',1000,'tune')} AP on tune and {cell('lvis',1000,'test')} on test")
    S.append(f"on LVIS the STD change at 1\\,203 prompts is {m(g('lvis',10000,'tune'))} on tune and {m(g('lvis',10000,'test'))} on test")
    S.append(f"On Open Images the STD drop at 601 prompts is {cell('oi',1000,'tune')} AP on tune and {cell('oi',1000,'test')} on test")
    S.append(f"on Open Images the change at 601 prompts is {m(g('oi',10000,'tune'))} on tune and {m(g('oi',10000,'test'))} on test")
    S.append(f"For YOLO-World S the changes were {m(yw(1000,'tune'))} and {m(yw(1000,'test'))} AP at the same cap and {m(yw(10000,'tune'))} and {m(yw(10000,'test'))} at 10\\,000")
    return S

def table():
    rows = []
    for d, nm in (("lvis", "LVIS"), ("oi", "Open Images")):
        for sp in ("tune", "test"):
            rows.append(f"{nm}, {sp} ({BIG[d]} prompts) & {ap80(d,1000,sp):.2f} & {cell(d,1000,sp)} & {cell(d,10000,sp)} & {m(g(d,1000,sp,arm='ctrl'))}\\\\")
    return "\n".join(rows)

if __name__ == "__main__":
    print(table()); print(SENTS())
