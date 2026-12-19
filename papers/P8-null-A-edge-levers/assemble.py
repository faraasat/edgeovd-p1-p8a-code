"""Assemble main.tex from main_skeleton.tex + parts/*.tex + results/p8a/summary.json.
Tokens in parts: @{path|fmt}; path is a '/'-separated key path into summary.json; fmt is
  s<d>  signed, d decimals, math-wrapped ($+1.23$)    f<d>  plain d decimals    p<d>  value x100, d decimals    i  integer with \\, thousands
Writes main.tex and tokens.json (list of [path, fmt, printed]) that trace_check.py re-verifies.
  python3 assemble.py [--check]   (--check: fail if main.tex differs from the assembled text)"""
import json, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S = json.loads((ROOT / "results/p8a/summary.json").read_text())


def lookup(path):
    o = S
    for k in path.split("/"):
        o = o[int(k)] if isinstance(o, list) else o[k]
    return o


def fmt_val(v, fmt):
    if fmt == "i":
        return f"{int(round(v)):,}".replace(",", "\\,")
    kind, d = fmt[0], int(fmt[1:])
    if kind == "a":
        return f"{abs(v):.{d}f}"
    if kind == "a":
        return f"{abs(v):.{d}f}"
    if kind == "p":
        return f"{v*100:.{d}f}"
    s = f"{abs(v):.{d}f}" if kind == "s" else f"{v:.{d}f}"
    if kind == "s":
        return f"${'-' if round(v, d) < 0 else '+'}{s}$"
    return s


def assemble():
    skel = (HERE / "main_skeleton.tex").read_text()
    toks = []

    def sub_tokens(text):
        def rep(m):
            path, fmt = m.group(1).split("|")
            printed = fmt_val(lookup(path), fmt)
            toks.append([path, fmt, printed])
            return printed
        return re.sub(r"@\{([^}|@]+\|[a-z][0-9]*)\}", rep, text)

    def part(m):
        return sub_tokens((HERE / "parts" / f"{m.group(1)}.tex").read_text().strip("\n"))
    return re.sub(r"@@([A-Z0-9_]+)@@", part, skel), toks


if __name__ == "__main__":
    out, toks = assemble()
    if "--check" in sys.argv:
        ok = (HERE / "main.tex").read_text() == out
        print("main.tex matches assembled parts" if ok else "MISMATCH: main.tex differs from parts")
        sys.exit(0 if ok else 1)
    (HERE / "main.tex").write_text(out)
    (HERE / "tokens.json").write_text(json.dumps(toks, indent=0))
    print("wrote main.tex,", len(toks), "tokens")
