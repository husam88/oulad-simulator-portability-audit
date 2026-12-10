"""Per-course forecast checks (Section V-C and VI-B): medians, courses won, results without BBBJ, fixed
engagement cutpoints, and 2014B runs fitted on 2013B only."""
import numpy as np, pandas as pd
import d02_rq123 as q
D=q.load(28); W1=np.ones(D["n_stu"])[D["sid"]]
_,S1,_=q.tiers(D,W1,False,False); _,S1F,_=q.tiers(D,W1,True,False)
k,K,tr,rid,last,mid=D["k"],D["K"],D["train"],D["rid"],D["last"],D["mid"]
runs=np.array(D["runs"]); run=runs[rid]
pres=np.array([r[-1] for r in runs])[rid]; yb=np.array([r[4:] for r in runs])[rid]
course=np.array([r[:3]+r[-1] for r in runs])[rid]
E=(D["end"]=="Success").astype(float)
nine=sorted(set(course[tr])&set(course[~tr]))
def run_models(st, trmask_for):
    T=q.targets(D,st,12); rows=[]
    for c in nine:
        r14=[r for r in runs if r[:3]+r[-1]==c and "2014" in r][0]; r13=r14.replace("2014","2013")
        i=list(runs).index(r14); trm=trmask_for(r14)
        def fit(x=None,nX=0):
            ch=q.Chain(12,cal=True,m=5.0,kmax=D["kmax"],nX=nX)
            codes=ch.codes(st,k,last,x=x) if nX else ch.codes(st,k,last)
            return ch.fit(codes,T,trm*1.0)
        x=mid*2+(pres=="J").astype(int)
        p=fit(); cc=fit(x,2*len(D["mods"]))
        _,_,start,Kr=q.run_obs(D,st,12,W1,i)
        m14=(run==r14)&(k==1); m13=(run==r13)&(k==1)
        pi=np.bincount(st[m14],minlength=12)/m14.sum()
        look=0
        for s in range(12):
            a=trm&(k==1)&(st==s); pool=E[a].mean() if a.any() else 0
            n=(m13&(st==s)).sum(); look+=pi[s]*(E[m13&(st==s)].sum()+5*pool)/(n+5)
        rows.append(dict(c=c,obs=E[m14].mean(),pooled=p.roll(start,Kr)[0],aware=cc.roll(start,Kr,int(mid[rid==i][0]*2+(r14[-1]=="J")))[0],last=E[m13].mean(),lookup=look))
    return pd.DataFrame(rows).set_index("c")
def summ(t,label):
    print("\n==",label)
    for sub,d in (("all 9",t),("no BBBJ",t.drop(index="BBBJ"))):
        for m in ("pooled","aware","last","lookup"):
            e=100*(d[m]-d.obs).abs()
            print(f"  {sub:8s} {m:7s} mean {e.mean():5.2f} median {e.median():5.2f} r {np.corrcoef(d.obs,d[m])[0,1]:5.2f}")
    ea=(t.aware-t.obs).abs(); el=(t["last"]-t.obs).abs()
    print("  aware beats last year on",int((ea<el).sum()),"of 9; lookup beats last year on",int(((t.lookup-t.obs).abs()<el).sum()),"of 9")
alltr=lambda r: tr
prosp=lambda r: tr&(pres=="B") if r.endswith("B") else tr
summ(run_models(S1,alltr),"primary")
summ(run_models(S1F,alltr),"fixed 2013 engagement cutpoints")
summ(run_models(S1,prosp),"prospective: 2014B runs fitted on 2013B only")
