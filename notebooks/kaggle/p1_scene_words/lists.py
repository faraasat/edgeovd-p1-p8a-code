"""lists.py OUT.json RAW.json : one request per scene and model, free APIs (docs/phases/p1-scene-words-prereg.md)"""
import json, os, pathlib, re, sys, time, urllib.request, urllib.error
SC = ["kitchen", "bathroom", "bedroom", "living room", "office", "restaurant", "street", "beach", "park", "airport"]; K = 57
cats = json.load(open("data/p13_lvis_val_ann/lvis_v1_val.json"))["categories"]; N = [c["name"].replace("_", " ") for c in sorted(cats, key=lambda c: c["id"])]; assert len(set(N)) == 1203
key = lambda f, w: next(l.split("=", 1)[1].strip().strip("\"'") for l in open(pathlib.Path.home() / f) if "=" in l and w in l.upper() and "KEY" in l.upper())
Q = 'A phone app detects objects in photos taken in this place: {}. It can look for only {} kinds of object. From the list below, choose the {} kinds most likely to be seen there. Copy each name exactly as written. Answer with a JSON array of {} strings only.\n\nList: {}'
def post(u, h, b): return json.load(urllib.request.urlopen(urllib.request.Request(u, json.dumps(b).encode(), {"Content-Type": "application/json", "User-Agent": "curl/8.4", **h}), timeout=300))
def ask(m, q):
    if m.startswith("gemma"): r = post(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent", {"x-goog-api-key": key(".gemini.env", "")}, {"contents": [{"role": "user", "parts": [{"text": q}]}], "generationConfig": {"temperature": 0}}); return "".join(p.get("text", "") for p in r["candidates"][0]["content"]["parts"] if not p.get("thought"))
    return post("https://api.groq.com/openai/v1/chat/completions", {"Authorization": "Bearer " + key(".groq.env", "")}, {"model": m, "temperature": 0, "messages": [{"role": "user", "content": q}], **({"reasoning_effort": "low"} if "gpt-oss" in m else {})})["choices"][0]["message"]["content"]
def parse(t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S); a = re.findall(r'"([^"]+)"', t[t.find("["):]); s, seen = [], {n.lower(): n for n in N}
    got = [seen.get(x.strip().lower().replace("_", " ")) for x in a]; return list(dict.fromkeys(g for g in got if g))[:K], sum(g is None for g in got), len(a)
raw = json.load(open(sys.argv[2])) if os.path.exists(sys.argv[2]) else {}; only = sys.argv[3:] or ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "gemma-4-31b-it"]
for m in only:
    for s in SC:
        if f"{m}|{s}" in raw: continue
        for k in range(3):
            try: t = ask(m, Q.format(s, K, K, K, ", ".join(N))); assert parse(t)[0]; raw[f"{m}|{s}"] = t; break
            except urllib.error.HTTPError as e: print(m, s, e.code, e.read()[:160], flush=True); time.sleep(65)
            except Exception as e: print(m, s, repr(e)[:160], flush=True); time.sleep(10)
        json.dump(raw, open(sys.argv[2], "w"), indent=0); print(m, s, [len(x) if isinstance(x, list) else x for x in parse(raw.get(f"{m}|{s}", ""))], flush=True); time.sleep(20 if "/" in m else 5)
json.dump({"scenes": SC, "k": K, "prompt": Q, "lists": {k: parse(v)[0] for k, v in raw.items()}}, open(sys.argv[1], "w"), indent=0)
