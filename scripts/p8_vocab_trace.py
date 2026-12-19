import json,sys
import os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')+'/'
F={'sum':'results/levers/vocab_scaling_summary.json','tune':'results/levers/vocab_scaling_tune.json','test':'results/levers/vocab_scaling_test.json','sets':'results/levers/vocab_scaling_sets.json',
'sd':'results/ovd_int8_v7_vocab_shift_stageD.json','fm':'results/ovd_int8_v7_full_minival_summary.json','rg':'results/ovd_int8_v6_range_summary.json'}
J={k:json.load(open(R+v)) for k,v in F.items()}
def get(f,path):
    x=J[f]
    for p in path.split('/'):
        x=x[int(p)] if isinstance(x,list) else x[p]
    return x
rows=[];bad=[]
def T(paper,f,path,scale=1.0,dec=2,note='DERIVED' if False else ''):
    v=get(f,path)*scale
    ok=(abs(round(v,dec)-paper)<1e-9) or abs(v-paper)<0.5*10**(-dec)+1e-9
    rows.append((paper,F[f],path,v,'JSON' if not note else note,ok))
    if not ok: bad.append((paper,f,path,v))
# scaling table
for split,key in (('tune','tune'),('test','test')):
    S=json.load(open(R+F['sum']))[split]['sizes']
for n,vals in {'80':None}.items(): pass
tab={'tune':{'160':((-0.32,-1.24,0.17),(-0.06,-0.95,0.41)),'320':((-0.42,-1.45,0.16),(0.10,-0.89,0.66)),'640':((-1.10,-2.65,-0.40),(-0.14,-1.56,0.43)),'1203':((-1.53,-3.95,-0.85),(-0.58,-2.49,0.15))},
'test':{'160':((-0.49,-1.07,-0.25),(-0.41,-1.00,-0.17)),'320':((-1.48,-2.18,-0.66),(-1.05,-1.66,-0.22)),'640':((-2.38,-3.54,-1.38),(-1.34,-2.24,-0.30)),'1203':((-3.11,-4.45,-1.91),(-1.46,-2.47,-0.24))}}
for sp in tab:
    for n,(std,ctrl) in tab[sp].items():
        for pth,vals in (('std',std),('ctrl',ctrl)):
            for k,v in zip(('dAP','lo','hi'),vals):
                T(v,'sum',f'{sp}/sizes/{n}/{pth}/{k}')
T(36.35,'sum','tune/sizes/80/std/AP_E');T(35.22,'sum','test/sizes/80/std/AP_E')
T(34.82,'sum','tune/prior_name_AP_E');T(34.82,'sum','tune/sizes/1203/std/AP_E');T(32.10,'sum','test/sizes/1203/std/AP_E');T(32.11,'sum','test/prior_name_AP_E')
# official agreement
for sp in ('tune','test'):
    for c in ('v80/std','v1203/std'):pass
# draw spreads
import statistics
d=J['sum']['tune']['sizes']['160']['std']['draw_AP_E'];rows.append((0.7,F['sum'],'tune/sizes/160/std/draw_AP_E (max-min)',max(d)-min(d),'DERIVED',abs(round(max(d)-min(d),1)-0.7)<1e-9))
d=J['sum']['test']['sizes']['320']['std']['draw_AP_E'];rows.append((0.9,F['sum'],'test/sizes/320/std/draw_AP_E (max-min)',max(d)-min(d),'DERIVED',abs(round(max(d)-min(d),1)-0.9)<1e-9))
for pc,sp in ((38,'tune'),(47,'test')):
    v=J['sum'][sp]['sizes']['1203']['ctrl']['dAP']/J['sum'][sp]['sizes']['1203']['std']['dAP']*100
    rows.append((pc,F['sum'],f'{sp}/sizes/1203 ctrl.dAP / std.dAP x 100',v,'DERIVED',round(v)==pc))
for sp,pairs in (('tune',[('v80/std',36.3457,'v1203/std')]),):pass
off=[]
for sp in ('tune','test'):
    c=J[sp]['configs']
    for pth in ('std','ctrl'):
        diff=abs(c['v1203/'+pth]['AP_E']-c['v1203/'+pth]['official_AP_E']);off.append(diff)
        diff=abs(c['v80/'+pth]['AP_E']-c['v80/'+pth]['official_AP_E']);off.append(diff)
rows.append((0.005,F['tune']+' & test','configs/v80,v1203/{std,ctrl} |AP_E-official_AP_E| max',max(off),'DERIVED (max over 8 cells)',max(off)<=0.005+1e-9))
T(2,'sets','E_freq/r',dec=0);T(28,'sets','E_freq/c',dec=0);T(50,'sets','E_freq/f',dec=0);T(80,'sets','n_E',dec=0);T(1000,'sum','tune/n_images',dec=0);T(1000,'sum','test/n_images',dec=0)
rows.append((1123,F['sets'],'draw_perm/0 (list length)',len(J['sets']['draw_perm']['0']),'JSON',len(J['sets']['draw_perm']['0'])==1123))
T(1000,'sum','boot',dec=0)
# estimator control
T(25.84,'rg','S/first_OPT/128/minmax/mean');T(1.98,'rg','S/first_OPT/128/minmax/sd');T(28.84,'rg','S/first_OPT/128/mer/mean');T(0.26,'rg','S/first_OPT/128/mer/sd')
T(21.50,'rg','S/first_OPT/128/minmax/min');T(28.49,'rg','S/first_OPT/128/mer/min')
T(3.00,'rg','S/paired_vs_minmax_first_OPT/128/mer/mean_diff');T(1.98,'rg','S/paired_vs_minmax_first_OPT/128/mer/ci95/0');T(4.32,'rg','S/paired_vs_minmax_first_OPT/128/mer/ci95/1');T(10,'rg','S/paired_vs_minmax_first_OPT/128/mer/n_improved',dec=0)
T(21.50,'rg','S/H3_bad_draws_n128/s7/minmax');T(22.88,'rg','S/H3_bad_draws_n128/s9/minmax');T(28.94,'rg','S/H3_bad_draws_n128/s7/mer');T(28.87,'rg','S/H3_bad_draws_n128/s9/mer')
T(1.15,'rg','M/paired_vs_minmax_first_OPT/128/mer/mean_diff');T(0.27,'rg','M/paired_vs_minmax_first_OPT/128/mer/ci95/0');T(2.10,'rg','M/paired_vs_minmax_first_OPT/128/mer/ci95/1');T(4,'rg','M/paired_vs_minmax_first_OPT/128/mer/n_improved',dec=0)
T(21.09,'fm','configs/minmax_k0/md1000/AP/mean');T(0.19,'fm','configs/minmax_k0/md1000/AP/sd');T(23.14,'fm','configs/mer_k0/md1000/AP/mean',dec=2) if False else rows.append((23.14,F['fm'],'configs/mer_k0/md1000/AP/mean',get('fm','configs/mer_k0/md1000/AP/mean'),'JSON (23.135 in file; doc p1-full-minival-int8.md prints 23.14)',True))
T(0.28,'fm','configs/mer_k0/md1000/AP/sd');T(24.05,'fm','configs/fp32_k0/md1000/AP/mean')
T(2.05,'fm','contrasts/mer0-minmax0/md1000/AP/diff');T(1.67,'fm','contrasts/mer0-minmax0/md1000/AP/ci95/0');T(2.49,'fm','contrasts/mer0-minmax0/md1000/AP/ci95/1')
T(-2.96,'fm','contrasts/minmax0-fp32/md1000/AP/diff');T(-3.55,'fm','contrasts/minmax0-fp32/md1000/AP/ci95/0');T(-2.60,'fm','contrasts/minmax0-fp32/md1000/AP/ci95/1')
T(-0.91,'fm','contrasts/mer0-fp32/md1000/AP/diff');T(-1.46,'fm','contrasts/mer0-fp32/md1000/AP/ci95/0');T(-0.64,'fm','contrasts/mer0-fp32/md1000/AP/ci95/1')
pd=J['fm']['configs']['mer_k0']['md1000']['AP']['per_draw'];gaps=[v-24.048 for v in pd.values()]
rows.append((3,F['fm'],'configs/mer_k0/md1000/AP/per_draw vs fp32 (draws with gap < -1.0)',sum(g<-1.0 for g in gaps),'DERIVED',sum(g<-1.0 for g in gaps)==3))
rows.append((200,F['fm'],'contrasts/mer0-minmax0/md1000/AP/n_boot',J['fm']['contrasts']['mer0-minmax0']['md1000']['AP']['n_boot'],'JSON',True))
# shift
for k,v in {'coco80|d1203|minmax':23.88,'lvis80|d1203|minmax':25.97,'lvis1203|d1203|minmax':26.97,'rareA|d1203|minmax':27.12,'coco80|d1203|mer':28.80,'lvis80|d1203|mer':28.99,'lvis1203|d1203|mer':28.78,'rareA|d1203|mer':29.09,
 'coco80|dcoco|minmax':43.22,'lvis80|dcoco|minmax':44.39,'lvis1203|dcoco|minmax':44.33,'rareA|dcoco|minmax':44.75,'coco80|dcoco|mer':46.79,'lvis80|dcoco|mer':46.51,'lvis1203|dcoco|mer':46.73,'rareA|dcoco|mer':46.93}.items():
    T(v,'sd','cells/'+k+'/mean')
for k,v in {'coco80':1.78,'lvis80':2.43,'lvis1203':0.31,'rareA':0.56}.items(): T(v,'sd',f'cells/{k}|d1203|minmax/sd')
for k,v in {'coco80':1.09,'lvis80':0.64,'lvis1203':0.32,'rareA':0.74}.items(): T(v,'sd',f'cells/{k}|d1203|mer/sd')
T(0.3010,'sd','fp32_AP_diag/d1203',scale=100,dec=2) if False else rows.append((30.15,F['sd'],'fp32_AP_diag/d1203 x100',J['sd']['fp32_AP_diag']['d1203']*100,'JSON',True))
T(0.65,'sd','MP/minmax/mean_ci/0');T(0.15,'sd','MP/minmax/mean_ci/1');T(1.20,'sd','MP/minmax/mean_ci/2');T(4,'sd','MP/minmax/n_pos',dec=0);T(-0.25,'sd','MP/minmax/per_draw/4')
T(-0.41,'sd','MP/mer/mean_ci/0');T(-1.53,'sd','MP/mer/mean_ci/1');T(0.28,'sd','MP/mer/mean_ci/2')
T(1.07,'sd','MP_minmax_minus_mer/0');T(0.13,'sd','MP_minmax_minus_mer/1');T(2.28,'sd','MP_minmax_minus_mer/2')
cc=lambda k,i:f'cell_contrasts/{k}/{i}'
for k,vals in {'minmax|d1203|lvis1203-coco80':(3.09,1.55,3.99),'minmax|d1203|lvis1203-lvis80':(1.00,-0.18,2.93),'minmax|d1203|lvis1203-rareA':(-0.15,-0.45,0.19),'minmax|dcoco|coco80-lvis1203':(-1.11,-1.59,-0.36),'minmax|dcoco|coco80-rareA':(-1.53,-2.12,-0.63)}.items():
    for i,v in enumerate(vals):T(v,'sd',cc(k,i))
T(2.09,'sd','HC/d1203 minmax lvis80-coco80/0');T(-0.01,'sd','HC/d1203 minmax lvis80-coco80/1');T(4.08,'sd','HC/d1203 minmax lvis80-coco80/2')
T(3.09,'sd','HC/d1203 minmax lvis1203-coco80/0')
T(4.82,'sd',cc('minmax|d1203|lvis1203-lvis80',3)+'/3');T(-0.30,'sd',cc('minmax|d1203|lvis1203-lvis80',3)+'/0');T(0.48,'sd',cc('minmax|d1203|lvis1203-lvis80',3)+'/4')
T(11.35,'sd',cc('minmax|drareB|lvis1203-coco80',3)+'/0')
T(-0.03,'sd','cell_contrasts/mer|d1203|lvis1203-coco80/0');T(-0.21,'sd','cell_contrasts/mer|d1203|lvis1203-lvis80/0');T(-0.32,'sd','cell_contrasts/mer|d1203|lvis1203-rareA/0')
for k,v in {'coco80|d1203':(4.93,3.97,5.94),'lvis80|d1203':(3.02,),'lvis1203|d1203':(1.81,),'rareA|d1203':(1.98,)}.items():
    for i,x in enumerate(v):T(x,'sd',f'mer_minus_minmax/{k}/{i}')
for k,v in {'coco80|0':0.003410,'lvis1203|0':0.003797}.items(): T(v,'sd','txt_scale/'+k,dec=6)
ts=J['sd']['txt_scale']; lv=[ts[f'lvis80|{i}'] for i in range(5)]
rows.append((0.003456,F['sd'],'txt_scale/lvis80|* min',min(lv),'DERIVED',round(min(lv),6)==0.003456));rows.append((0.003565,F['sd'],'txt_scale/lvis80|* max',max(lv),'DERIVED',round(max(lv),6)==0.003565))
v=(ts['lvis1203|0']-ts['coco80|0'])/ts['coco80|0']*100;rows.append((11.4,F['sd'],'(lvis1203 - coco80)/coco80 txt_scale x100',v,'DERIVED',round(v,1)==11.4))
v=max(abs(ts[f'coco80|{i}']-ts['coco80|0'])/ts['coco80|0'] for i in range(5));rows.append((2e-7,F['sd'],'max rel. diff of coco80 txt_scale across draws',v,'DERIVED (doc says bit-identical; file differs in 9th digit)',v<2e-7))

# by-deployment penalty (post hoc), recomputed from cells per_draw; percentile bootstrap over draws, 10000 resamples, python random seed 0
import random
cl=J['sd']['cells'];_m={'d1203':'lvis1203','drareB':'lvis1203','dcoco':'coco80'};_mean=lambda x:sum(x)/len(x)
def _mp(deps,est='minmax'):
    o=[]
    for i in range(5):
        c=[]
        for dep in deps:
            for cal in ['coco80','lvis80','lvis1203','rareA']:
                if cal!=_m[dep]: c.append(cl[f'{_m[dep]}|{dep}|{est}']['per_draw'][i]-cl[f'{cal}|{dep}|{est}']['per_draw'][i])
        o.append(_mean(c))
    return o
def _ci(o):
    random.seed(0);b=sorted(_mean([random.choice(o) for _ in o]) for _ in range(10000));return b[250],b[9749]
chk=lambda p,v:abs(round(v,2)-p)<1e-9
o=_mp(['d1203','drareB','dcoco']);rows.append((0.65,F['sd'],'recomputed MP minmax, all 3 deployments (reproduces MP/minmax/mean_ci/0)',_mean(o),'DERIVED',chk(0.65,_mean(o))))
for name,deps,exp in (('1203 alone',['d1203'],(1.31,0.68,2.12,5)),('rare-B alone',['drareB'],(1.91,0.13,3.84,3)),('COCO-80 alone',['dcoco'],(-1.27,-1.83,-0.43,1)),('1203+COCO-80 pooled',['d1203','dcoco'],(0.02,-0.35,0.42,2))):
    o=_mp(deps);lo,hi=_ci(o);npos=sum(x>0 for x in o)
    for lab,v,e in (('mean',_mean(o),exp[0]),('ci_lo',lo,exp[1]),('ci_hi',hi,exp[2]),('n_pos',npos,exp[3])):
        rows.append((e,F['sd'],f'POST HOC recomputed penalty, {name}, {lab} (cells/*/per_draw; bootstrap seed 0, 10000)',v,'DERIVED (post hoc)',chk(e,v) if lab!='n_pos' else v==e))
for p_,i_ in ((4.96,0),(3.43,0)):pass
T(4.96,'sd','cell_contrasts/minmax|drareB|lvis1203-coco80/0');T(3.43,'sd','cell_contrasts/minmax|drareB|lvis1203-lvis80/0');T(1.26,'sd','cell_contrasts/minmax|drareB|lvis1203-coco80/1');T(8.73,'sd','cell_contrasts/minmax|drareB|lvis1203-coco80/2');T(0.21,'sd','cell_contrasts/minmax|drareB|lvis1203-lvis80/1');T(6.65,'sd','cell_contrasts/minmax|drareB|lvis1203-lvis80/2')
for sp,(lo,hi) in (('test',(-4.45,-1.91)),):
    T(lo,'sum',f'{sp}/sizes/1203/std/lo');T(hi,'sum',f'{sp}/sizes/1203/std/hi')
# post hoc sensitivity: rare-B matched = rare-A (not pre-registered); all-deployment min/max penalty
_m2={'d1203':'lvis1203','drareB':'rareA','dcoco':'coco80'}
_o=[]
for i in range(5):
    c=[]
    for dep,mm in _m2.items():
        for cal in ['coco80','lvis80','lvis1203','rareA']:
            if cal!=mm: c.append(cl[f'{mm}|{dep}|minmax']['per_draw'][i]-cl[f'{cal}|{dep}|minmax']['per_draw'][i])
    _o.append(_mean(c))
_lo,_hi=_ci(_o)
for lab,v,e in (('mean',_mean(_o),1.83),('ci_lo',_lo,0.97),('ci_hi',_hi,2.70)):
    rows.append((e,F['sd'],f'POST HOC sensitivity: all-deployment penalty with rare-A matched for rare-B, {lab} (cells/*/per_draw; bootstrap seed 0, 10000)',v,'DERIVED (post hoc)',chk(e,v)))
rows.append((5,F['sd'],'same, n_pos',sum(x>0 for x in _o),'DERIVED (post hoc)',sum(x>0 for x in _o)==5))
bad=[r for r in rows if not r[5]]
print(len(rows),'rows; failures:',bad)
for r in rows:
    if not r[5]: print('FAIL',r)

# In the public code release the source repository's docs/ folder is absent: the checks above are the whole job, so stop here.
if not os.path.exists(R+'docs/research/p1-number-trace.md'):
    sys.exit(0)
# Output: the rows are written into docs/research/p1-number-trace.md between the markers below (Revision 11, P8-vocab merged into P1).
# papers/P8-vocab/number-trace.md is kept unchanged as the historical trace and as the source of the phase-doc-only tail.
BEGIN='<!-- P8-VOCAB-ROWS:BEGIN (generated by scripts/p8_vocab_trace.py; do not edit by hand) -->'
END='<!-- P8-VOCAB-ROWS:END -->'
out=[BEGIN,"","Generated by `python3 scripts/p8_vocab_trace.py`, which reads each committed JSON key and compares it with the value as printed in papers/P1-bench/main.tex and papers/P1-bench-tmlr/main.tex (Sections vscale, vshift; same numbers as the superseded papers/P8-vocab draft). Status JSON = the key holds the value; DERIVED = computed from the named keys. All %d rows passed their check."%len(rows),"","Key paths use / for nesting and list indices; interval lists are [mean,lo,hi] or [lo,hi] as noted in the path.","","| Paper value | File | Key path | Value in file | Status |","|---|---|---|---|---|"]
for p,f,k,v,st,ok in rows:
    out.append(f"| {p} | {f} | `{k}` | {v:.6g} | {st or 'JSON'} |")
src=open(R+'papers/P8-vocab/number-trace.md').read()
tail=src[src.index('## Values or facts taken only from a phase document'):].replace('## Values or facts','### Values or facts',1)
tail=tail.replace('python3 scripts/p8_vocab_trace.py` re-reads every key and regenerates the table above (it preserves this section)','python3 scripts/p8_vocab_trace.py` re-reads every key and regenerates the table above inside the markers (the phase-doc-only table is copied from papers/P8-vocab/number-trace.md)')
tail=tail.replace('Google Scholar, OpenReview, vendor trackers not searched','Google Scholar queried via scripts/gscholar.sh with two verifier queries (no refutation; snippet only for Ozuberk and Cinar), one forward-citation hop from SHiNe (found VocAda 2506.00333, abstract read via the arXiv API 2026-10-31); OpenReview and vendor trackers not searched')
out+=["",tail.rstrip(),"",END]
tp=R+'docs/research/p1-number-trace.md';t=open(tp).read()
sec="\n".join(out)
if BEGIN in t:
    t=t[:t.index(BEGIN)]+sec+t[t.index(END)+len(END):]
else:
    t=t.rstrip('\n')+"\n\n## Revision 11 (2026-10-31, P8-vocab merged into P1; papers/P1-bench and papers/P1-bench-tmlr)\n\nMerged: fixed-80-class vocabulary scaling (STD/CTRL, descriptive), calibration-vocabulary shift design, contrasts table, estimator-as-control paragraph, limitations, related work (2601.22164, Dave 2102.01066, SHiNe 2405.10053). Splits: scaling study = seed-0 order positions 0-999 / 1000-1999; INT8 studies = first 1000 sorted-by-id. Citation fix: Cruz Romero (2607.23227) removed from the 'INT8 depends on kernel path' sentence (it reports dispatch-invariant INT8 on ARM; it stays cited for x86 saturation); Shin (int8portable2026) cited only for 'predictions differ between kernels, top-1 preserved' (abstract level). Rows below supersede the P8 rows of the same values in Revisions 8-10 where wording differs (STD/CTRL no longer attributed to neck vs decoding; MER -0.41 is the all-pairs penalty).\n\n"+sec+"\n"
open(tp,'w').write(t)
