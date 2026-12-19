"""Standalone check for P8-null A that needs only files in this repository.
Re-reads every printed value recorded in tokens.json (path into results/p8a/summary.json, format, printed text)
and fails if the stored summary no longer produces the same printed text.
  python3 papers/P8-null-A-edge-levers/verify_tokens.py
The full trace (trace_check.py) additionally needs the manuscript, protocol documents, git history and result files of
other analysis lines; see README.md."""
import json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import assemble as A

toks = json.loads((HERE / "tokens.json").read_text())
bad = []
for path, fmt, printed in toks:
    got = A.fmt_val(A.lookup(path), fmt)
    if got != printed:
        bad.append((path, fmt, printed, got))
print(f"{len(toks)} printed values re-derived from results/p8a/summary.json; mismatches: {len(bad)}")
for b in bad[:20]:
    print("MISMATCH", b)
sys.exit(1 if bad else 0)
