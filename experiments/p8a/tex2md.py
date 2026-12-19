"""Convert papers/P8-null-A-edge-levers/main.tex to the Markdown that the gradworkbench entry holds.
  python tex2md.py main.tex refs_A.bib out.md
Handles only the constructs used in this paper (sections, paragraphs, emph/textbf/texttt, itemize/enumerate,
table/longtable/tabular, figure captions, \\cite, \\ref, inline math kept as $...$)."""

import re
import sys

tex, bibf, outf = sys.argv[1:4]
s = open(tex).read()
bib = open(bibf).read()

# ---- bibliography
entries = {}
for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", bib, re.S):
    f = {k.lower(): v for k, v in re.findall(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", m.group(3))}
    entries[m.group(2).strip()] = f


def fmt_authors(a):
    names = [x.strip() for x in a.split(" and ") if x.strip() and x.strip() != "others"]
    out = []
    for n in names[:6]:
        if "," in n:
            fam, giv = [t.strip() for t in n.split(",", 1)]
            out.append(f"{giv} {fam}".strip())
        else:
            out.append(n)
    return ", ".join(out) + (" et al." if len(names) > 6 or " others" in a else "")


def clean(x):
    x = x.replace("\\&", "&").replace("\\_", "_").replace("{", "").replace("}", "").replace("--", "–")
    return x


def fmt_ref(k):
    f = entries[k]
    venue = f.get("booktitle") or f.get("journal") or f.get("howpublished") or ""
    r = f"{fmt_authors(clean(f.get('author', '')))}. {clean(f.get('title', ''))}. {clean(venue)}, {f.get('year', '')}."
    if f.get("doi"):
        r += f" doi:{f['doi']}"
    if f.get("note"):
        r += f" {clean(f['note'])}."
    return r


body = s[s.index("\\begin{document}") + len("\\begin{document}"): s.index("\\bibliographystyle")]
title = re.search(r"\\title\{(.*?)\}\n", s, re.S).group(1)
body = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("%"))
body = re.sub(r"(?<!\\)%.*", "", body)
body = body.replace("\\maketitle", "")
body = body.replace("\\begin{abstract}", "## Abstract\n").replace("\\end{abstract}", "")
body = re.sub(r"\\begin\{center\}|\\end\{center\}", "", body)

# ---- numbering and labels
labels, sec, sub, tab, fig = {}, 0, 0, 0, 0
out_lines = []
for tok in re.finditer(r"\\(section\*?|subsection)\{(.*?)\}(?:\\label\{(.*?)\})?|\\label\{(.*?)\}|\\begin\{(table|longtable|figure)\*?\}", body):
    pass
# first pass: assign numbers in order of appearance
pos = []
for m in re.finditer(r"\\section\{[^}]*\}\\label\{([^}]*)\}|\\subsection\{[^}]*\}\\label\{([^}]*)\}|\\begin\{(table|figure)\}|\\begin\{longtable\}|\\label\{([^}]*)\}|\\section\{|\\subsection\{", body):
    pos.append(m)
cur_tab = cur_fig = 0
for m in re.finditer(r"\\section\{|\\subsection\{|\\begin\{table\}|\\begin\{figure\}|\\begin\{longtable\}|\\label\{([^}]*)\}", body):
    t = m.group(0)
    if t == "\\section{":
        sec += 1
        sub = 0
        last = ("sec", f"{sec}")
    elif t == "\\subsection{":
        sub += 1
        last = ("sec", f"{sec}.{sub}")
    elif t in ("\\begin{table}", "\\begin{longtable}"):
        tab += 1
        last = ("tab", f"{tab}")
    elif t == "\\begin{figure}":
        fig += 1
        last = ("fig", f"{fig}")
    else:
        labels[m.group(1)] = last
        continue


def ref(m):
    kind, n = labels.get(m.group(1), ("sec", "?"))
    return {"sec": f"Section {n}", "tab": f"Table {n}", "fig": f"Figure {n}"}[kind]


# ---- citations numbered by first appearance
order = []


def cite(m):
    ks = [k.strip() for k in m.group(1).split(",")]
    ns = []
    for k in ks:
        if k not in order:
            order.append(k)
        ns.append(str(order.index(k) + 1))
    return "[" + ",".join(ns) + "]"


body = re.sub(r"Section~\\ref\{([^}]*)\}", lambda m: ref(m), body)
body = re.sub(r"Table~\\ref\{([^}]*)\}", lambda m: ref(m), body)
body = re.sub(r"Figure~\\ref\{([^}]*)\}", lambda m: ref(m), body)
body = re.sub(r"Recommendation~\\ref\{[^}]*\}", "Recommendation 10", body)
body = re.sub(r"\\ref\{([^}]*)\}", lambda m: ref(m).split(" ", 1)[1], body)
body = re.sub(r"~?\\cite[pt]?\{([^}]*)\}", lambda m: " " + cite(m) if m.group(0).startswith("~") else cite(m), body)

# ---- tables
tcount = [0]


def table(m):
    env = m.group(1)
    inner = m.group(0)
    cap = re.search(r"\\caption\{((?:[^{}]|\{[^{}]*\})*)\}", inner, re.S)
    tcount[0] += 1
    caption = cap.group(1) if cap else ""
    inner = re.sub(r"\\caption\{((?:[^{}]|\{[^{}]*\})*)\}(?:\\label\{[^}]*\})?", "", inner, flags=re.S)
    inner = re.sub(r"\\label\{[^}]*\}", "", inner)
    inner = re.sub(r"\\begin\{(?:table|longtable|tabular)\}\*?(\[[^\]]*\])?(\{(?:[^{}]|\{[^{}]*\})*\})?", "", inner)
    inner = re.sub(r"\\end\{(?:table|longtable|tabular)\}", "", inner)
    inner = re.sub(r"\\(?:toprule|midrule|bottomrule|endhead|endfirsthead|endfoot|centering|small|footnotesize|setlength\{[^}]*\}\{[^}]*\})", "", inner)
    inner = re.sub(r"\\\\\s*\[\d+pt\]", r"\\\\", inner)
    rows = [r.strip() for r in inner.split("\\\\") if r.strip()]
    seen, md = set(), []
    for r in rows:
        cells = [c.strip() for c in r.split("&")]
        key = tuple(cells)
        if key in seen:
            continue
        seen.add(key)
        md.append(cells)
    if not md:
        return ""
    w = max(len(r) for r in md)
    lines = [f"**Table {tcount[0]}.** {caption}", "", "| " + " | ".join(md[0] + [""] * (w - len(md[0]))) + " |", "|" + "---|" * w]
    for r in md[1:]:
        lines.append("| " + " | ".join(r + [""] * (w - len(r))) + " |")
    return "\n" + "\n".join(lines) + "\n"


body = re.sub(r"\{\\small\\setlength\{\\tabcolsep\}\{3pt\}\s*(\\begin\{(longtable)\}.*?\\end\{longtable\})\}", lambda m: m.group(1), body, flags=re.S)
body = re.sub(r"\\begin\{(table|longtable)\}.*?\\end\{\1\}", table, body, flags=re.S)


def figure(m):
    cap = re.search(r"\\caption\{((?:[^{}]|\{[^{}]*\})*)\}", m.group(0), re.S)
    return f"\n**Figure.** {cap.group(1) if cap else ''}\n"


body = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", figure, body, flags=re.S)

# ---- headings and lists
sec = sub = 0


def head(m):
    global sec, sub
    lvl, t = m.group(1), m.group(2)
    t = re.sub(r"\\label\{[^}]*\}", "", t)
    if lvl == "section*":
        return f"\n## {t}\n"
    if lvl == "section":
        sec += 1
        sub = 0
        return f"\n## {sec} {t}\n"
    sub += 1
    return f"\n### {sec}.{sub} {t}\n"


body = re.sub(r"\\(section\*?|subsection)\{((?:[^{}]|\{[^{}]*\})*)\}(?:\\label\{[^}]*\})?", head, body)
body = re.sub(r"\\label\{[^}]*\}", "", body)
body = re.sub(r"\\paragraph\{([^}]*)\}", lambda m: "**" + m.group(1) + "**", body)


def lists(m):
    kind = m.group(1)
    items = re.split(r"\\item\s*", m.group(2))[1:]
    return "\n" + "\n".join((f"{i + 1}. " if kind == "enumerate" else "- ") + it.strip() for i, it in enumerate(items)) + "\n"


body = re.sub(r"\\begin\{(enumerate|itemize)\}(.*?)\\end\{\1\}", lists, body, flags=re.S)

# ---- inline
for _ in range(3):
    body = re.sub(r"\\emph\{((?:[^{}]|\{[^{}]*\})*)\}", r"*\1*", body)
    body = re.sub(r"\\textbf\{((?:[^{}]|\{[^{}]*\})*)\}", r"**\1**", body)
    body = re.sub(r"\\texttt\{((?:[^{}]|\{[^{}]*\})*)\}", r"`\1`", body)
body = body.replace("\\_", "_").replace("\\%", "%").replace("\\&", "&").replace("``", '"').replace("''", '"')
body = re.sub(r"(\d)\\,(\d)", r"\1,\2", body)
body = body.replace("\\,", "").replace("\\ ", " ").replace("~", " ").replace("\\emergencystretch=3em", "")
body = body.replace("{\\small", "").replace("\\raggedright", "")
body = re.sub(r"\n{3,}", "\n\n", body)
body = re.sub(r"\\cdot", "·", body)

refs = "\n".join(f"[{i + 1}] {fmt_ref(k)}" for i, k in enumerate(order))
res = f"# {title}\n{body.strip()}\n\n## References\n\n{refs}\n"
open(outf, "w").write(res)
print("wrote", outf, len(res.split()), "words;", len(order), "refs")
