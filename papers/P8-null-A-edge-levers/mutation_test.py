"""Mutation test for trace_check.py. Reports survivors (mutations the trace does not catch); exit 1 if any.
 (a) Text mutations: every registered number that trace_check scans in main_skeleton.tex and parts/*.tex is replaced, one at
     a time, by a value that is not registered; the assembled paper must then show an untraced number.
 (b) Value mutations: every assemble.py token has its source value in results/p8a/summary.json perturbed, one at a time;
     the matching trace row must then fail.
  python3 papers/P8-null-A-edge-levers/mutation_test.py"""
import copy, pathlib, re, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trace_check as T
import assemble as A

SRC_FILES = [HERE / "main_skeleton.tex"] + sorted((HERE / "parts").glob("*.tex"))
reg = T.registered()
survivors, tested = [], 0
orig_paper = T.PAPER
tmp = pathlib.Path(tempfile.mkdtemp()) / "main.tex"


def assembled_with(path, new_text):
    old = path.read_text()
    path.write_text(new_text)
    try:
        return A.assemble()[0]
    finally:
        path.write_text(old)


for p in SRC_FILES:
    txt = p.read_text()
    mask = lambda m: "#" * len(m.group(0))
    masked = re.sub(r"@\{[^}]*\}", mask, txt)
    masked = re.sub(r"\\(?:cite[pt]?|ref|label|bibliography|bibliographystyle|eqref|texttt|url|href|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}", mask, masked)
    masked = re.sub(r"\\begin\{(?:longtable|tabular)\}\{[^}]*\}|L\{[0-9.]+cm\}|(?m:^%.*$)|(?<!\\)%.*", mask, masked)
    masked = masked.replace("SmolVLM-256M", "SmolVLM-####")
    masked = re.sub(r"\{[0-9.]+(?:cm|pt|\\linewidth)\}|width=[0-9.]+", mask, masked)
    for m in re.finditer(r"(?<![A-Za-z_\\#])(\d+(?:\.\d+)?)", masked):
        tok = m.group(1)
        if ("." not in tok and float(tok) <= 10) or float(tok) == 0 or (2018 <= float(tok) <= 2026 and "." not in tok):
            continue
        k = 1
        while True:
            new = (f"{float(tok) + 0.37 * k:.{len(tok.split('.')[1])}f}" if "." in tok else str(int(tok) + 7919 * k))
            if round(float(new), 6) not in reg:
                break
            k += 1
        tmp.write_text(assembled_with(p, txt[:m.start(1)] + new + txt[m.end(1):]))
        T.PAPER = tmp
        tested += 1
        if not T.lint():
            survivors.append((p.name, tok, new, txt[max(0, m.start(1) - 25):m.end(1) + 8]))
T.PAPER = orig_paper

base = T.J(T.P8S)
for n, (path, fmt, printed) in enumerate(T._TOK):
    mut = copy.deepcopy(base)
    o = mut
    keys = path.split("/")
    for k in keys[:-1]:
        o = o[int(k)] if isinstance(o, list) else o[k]
    last = int(keys[-1]) if isinstance(o, list) else keys[-1]
    o[last] = o[last] + 1.0 if isinstance(o[last], float) and abs(o[last]) < 1000 else o[last] + 13
    T._cache[T.P8S] = mut
    row = [f for f in T.FNS if f[0] == f"P8A.tok{n}"][0]
    ok, _ = T.run_fn(row)
    tested += 1
    if ok:
        survivors.append(("summary.json", path, "value perturbed"))
    T._cache[T.P8S] = base

print(f"mutations tested: {tested}; survivors: {len(survivors)}")
for s in survivors:
    print("SURVIVOR", s)
sys.exit(1 if survivors else 0)
