#!/usr/bin/env python3
import json, math
import numpy as np
from collections import defaultdict
rng=np.random.default_rng(20261223)
rows=[json.loads(l) for l in open('revision2_results.jsonl')]
D={}
for r in rows:
    p=r['key'].split('|'); D[(p[1],p[2],p[3],p[4])]=r
variants=sorted(set(k[0] for k in D))
def cells(v): return {(f,t,s):D[(v,f,t,s)]['bacc'] for (vv,f,t,s) in D if vv==v}
PROP='abl_aug_only'
pc=cells(PROP)
print('== means ==')
for v in sorted(variants,key=lambda v:-np.mean(list(cells(v).values()))):
    c=cells(v); vals=np.array(list(c.values()))
    foldm=[np.mean([c[(f,t,s)] for t in set(k[1] for k in c) for s in ('s0','s1','s2')]) for f in sorted(set(k[0] for k in c))]
    print(f"{v} n={len(vals)} mean={vals.mean():.2f} sd={vals.std(ddof=1):.2f} foldmeans={[round(x,2) for x in foldm]} worstfold={min(foldm):.2f}")
print('\n== paired vs proposed (prop - variant), hier bootstrap folds>tasks (seed-avg cells) ==')
folds=[f'f{i}' for i in range(6)]; tasks=sorted(set(k[1] for k in pc))
def hier(diff):  # diff dict (fold,task)->seed-avg diff
    boots=[]
    for _ in range(10000):
        fs=rng.choice(folds,size=len(folds),replace=True); vals=[]
        for f in fs:
            ts=rng.choice(tasks,size=len(tasks),replace=True)
            vals += [diff[(f,t)] for t in ts]
        boots.append(np.mean(vals))
    return np.percentile(boots,[2.5,97.5])
for v in variants:
    if v==PROP or v.startswith('method_speed'): continue
    c=cells(v); diffs=np.array([pc[k]-c[k] for k in pc])
    dsa={(f,t):np.mean([pc[(f,t,s)]-c[(f,t,s)] for s in ('s0','s1','s2')]) for f in folds for t in tasks}
    lo,hi=hier(dsa)
    w=int((diffs>0.01).sum()); ti=int((np.abs(diffs)<=0.01).sum()); lo_=int((diffs<-0.01).sum())
    print(f"{v}: margin={diffs.mean():+.2f} hierCI=[{lo:.2f},{hi:.2f}] W/T/L={w}/{ti}/{lo_}")
print('\n== factorial ==')
for v in ['abl_no_augadv','abl_aug_only','abl_adv_only','method_full']:
    print(v, round(np.mean(list(cells(v).values())),2))
print('\n== speed (paired vs proposed checkpoints; note speed models = abl_aug_only ckpts) ==')
for f in ['0.95','0.97','0.99','1.01','1.03','1.05']:
    c=cells(f'method_speed{f}'); d=np.array([c[k]-pc[k] for k in pc])
    print(f, round(np.mean(list(c.values())),2), 'paired change', round(d.mean(),2))
print('\n== per-class recall proposed ==')
rec=np.array([D[(PROP,f,t,s)]['recall'] for f in folds for t in tasks for s in ('s0','s1','s2')])
print('overall healthy/outer/inner', np.round(rec.mean(0)*100,2))
for i,f in enumerate(folds):
    r=np.array([D[(PROP,f,t,s)]['recall'] for t in tasks for s in ('s0','s1','s2')])
    b=np.mean([pc[(f,t,s)] for t in tasks for s in ('s0','s1','s2')])
    print(f, 'bacc',round(b,2),'recall',np.round(r.mean(0)*100,2))
print('\n== per-task proposed ==')
for t in tasks:
    print(t, round(np.mean([pc[(f,t,s)] for f in folds for s in ('s0','s1','s2')]),2))
print('\n== uncertainty proposed ==')
vals=np.array(list(pc.values())); mean=vals.mean()
seedm=[np.mean([pc[(f,t,s)] for f in folds for t in tasks]) for s in ('s0','s1','s2')]
foldm=[np.mean([pc[(f,t,s)] for t in tasks for s in ('s0','s1','s2')]) for f in folds]
u_rep=np.std(seedm,ddof=1)/math.sqrt(3); u_bear=np.std(foldm,ddof=1)/math.sqrt(6)
drops=[]
for f in ['0.99','1.01']:
    c=cells(f'method_speed{f}'); drops.append(np.mean([pc[k]-c[k] for k in pc]))
speed_drop=np.mean(drops); u_speed=speed_drop/math.sqrt(3)
n_test=sum(D[(PROP,f,t,s)]['n_test'] for f in folds for t in tasks for s in ('s0','s1','s2'))
p=mean/100; u_fin=100*math.sqrt(p*(1-p)/n_test)
uc=math.sqrt(u_rep**2+u_bear**2+u_speed**2+u_fin**2)
print(json.dumps(dict(mean=round(mean,2),seed_means=[round(x,2) for x in seedm],seed_sd=round(float(np.std(seedm,ddof=1)),2),
 u_repeatability=round(float(u_rep),3),fold_means=[round(x,2) for x in foldm],fold_sd=round(float(np.std(foldm,ddof=1)),2),
 u_bearing=round(float(u_bear),3),speed_drop_1pct=round(float(speed_drop),2),u_speed_rect=round(float(u_speed),3),
 u_finite=round(float(u_fin),3),n_test=n_test,combined_uc=round(uc,2),expanded_k2=round(2*uc,2),
 interval=[round(mean-2*uc,2),round(mean+2*uc,2)]),indent=1))
# HUST if present
try:
    hrows=[json.loads(l) for l in open('hust_results.jsonl')]
    print('\n== HUST n=',len(hrows),'==')
    HD={}
    for r in hrows:
        p=r['key'].split('|'); HD[(p[1],p[2],p[3],p[4])]=r['bacc']
    hv=sorted(set(k[0] for k in HD))
    for v in hv:
        c={k[1:]:val for k,val in HD.items() if k[0]==v}
        print(v,len(c),round(np.mean(list(c.values())),2))
    if PROP in hv:
        pch={k[1:]:val for k,val in HD.items() if k[0]==PROP}
        hfolds=sorted(set(k[0] for k in pch)); htasks=sorted(set(k[1] for k in pch))
        for v in hv:
            if v==PROP: continue
            c={k[1:]:val for k,val in HD.items() if k[0]==v}
            common=[k for k in pch if k in c]
            d=np.array([pch[k]-c[k] for k in common])
            dsa={(f,t):np.mean([pch[(f,t,s)]-c[(f,t,s)] for s in ('s0','s1','s2') if (f,t,s) in pch and (f,t,s) in c])
                 for f in hfolds for t in htasks}
            boots=[]
            for _ in range(10000):
                fs=rng.choice(hfolds,size=len(hfolds),replace=True); vv=[]
                for f in fs:
                    ts=rng.choice(htasks,size=len(htasks),replace=True); vv+=[dsa[(f,t)] for t in ts]
                boots.append(np.mean(vv))
            lo,hi=np.percentile(boots,[2.5,97.5])
            print(f"HUST margin vs {v}: {d.mean():+.2f} hierCI=[{lo:.2f},{hi:.2f}] n={len(common)}")
except FileNotFoundError:
    pass
