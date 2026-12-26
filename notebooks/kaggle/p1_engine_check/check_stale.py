import json,glob,os,gzip,hashlib,itertools,collections
S=os.path.expanduser("~/research-store/edgeovd/p1_loss_limit")
def load(f):
    d=json.load(gzip.open(f)); g=collections.defaultdict(list)
    if isinstance(d,dict): raise SystemExit((f,list(d)[:3]))
    for x in d: g[x[0]].append(x[1:])
    return {k:hashlib.md5(json.dumps(v).encode()).hexdigest() for k,v in g.items()}
for run in ("full","fresh","engine_versions/out","engine_smoke"):
    dirs=[S+"/"+run] if "engine" in run else sorted(glob.glob(S+f"/{run}/S*/"))
    top=[];n=0
    for d in dirs:
        L={os.path.basename(f)[5:-8]:load(f) for f in glob.glob(d+"/**/dets_*.json.gz",recursive=True)}
        for a,b in itertools.combinations(L,2):
            c=set(L[a])&set(L[b])
            if not c: continue
            n+=1; top.append((round(sum(L[a][i]==L[b][i] for i in c)/len(c),3),len(c),a,b))
    top.sort(reverse=True); 
    if run=="engine_versions/out": top=[t for t in top if "2.1.5" in t[2]+t[3] and t[0]>.2 and t[2].split("_2.")[0]!=t[3].split("_2.")[0]]
    print(run,"pairs",n); [print("  ",t) for t in top[:6]]
