"""Turns the raw LLM answers into prompt texts by the rules of docs/phases/p8a-llm-prompts-prereg.md. No hand edits.
clean.py RAW.json OUT.json"""
import json, random, re, sys

def items(t):
    m = re.search(r"\[.*?\]", t, re.S)
    try: v = json.loads(m.group(0))
    except Exception: v = re.findall(r'"([^"\n]+)"', t)
    return [re.sub(r"\s+", " ", str(x)).strip(" .,;").lower() for x in v if isinstance(x, (str, int, float))]

def keep(v, most, ban=()):
    out = []
    for x in v:
        if x and len(x.split()) <= most and x not in out and x not in ban: out.append(x)
    return out[:5]

def build(raw):
    n = raw["names"]; low = [x.lower() for x in n]; every = set(low)
    syn = [keep(items(t), 5, every) for t in raw["syn_raw"]]
    desc = [keep(items(t), 8) for t in raw["desc_raw"]]
    r = random.Random(0); p = list(range(len(n)))
    while any(i == j for i, j in enumerate(p)): r.shuffle(p); p = fix(p)
    words = [w for d in desc for x in d for w in x.split()]
    rand = [[" ".join(r.choice(words) for _ in x.split()) for x in d] for d in desc]
    T = {"lsyn": [[a, *s] for a, s in zip(n, syn)], "ldesc": [[a, *(f"{a}, {x}" for x in d)] for a, d in zip(n, desc)],
         "lswap": [[a, *(f"{a}, {x}" for x in desc[p[i]])] for i, a in enumerate(n)], "lrand": [[a, *(f"{a}, {x}" for x in d)] for a, d in zip(n, rand)]}
    c = lambda v: [sum(len(x) == k for x in v) for k in range(6)]
    return {"names": n, "texts": T, "perm": p, "stats": {"classes_by_number_of_synonyms_0_to_5": c(syn), "classes_by_number_of_features_0_to_5": c(desc),
            "synonyms_dropped_as_other_class": sum(x in every and x != low[i] for i, t in enumerate(raw["syn_raw"]) for x in items(t))}}

def fix(p):
    """Swap any fixed point with its neighbour."""
    for i in range(len(p)):
        if p[i] == i: j = (i + 1) % len(p); p[i], p[j] = p[j], p[i]
    return p

if __name__ == "__main__":
    d = build(json.load(open(sys.argv[1]))); assert all(i != j for i, j in enumerate(d["perm"])) and sorted(d["perm"]) == list(range(len(d["names"])))
    json.dump(d, open(sys.argv[2], "w"), indent=0); print(d["stats"])
