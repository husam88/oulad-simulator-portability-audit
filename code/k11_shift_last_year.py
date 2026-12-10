"""Correlation of last year's course rates with the fitted course shift, days 84 to 140 (Section V-C)."""
import numpy as np, pandas as pd, statsmodels.api as sm
import d02_rq123 as q
D=q.load(28); W1=np.ones(D["n_stu"])[D["sid"]]
_,S1,_=q.tiers(D,W1,False,False)
k,tr,rid=D["k"],D["train"],D["rid"]; runs=np.array(D["runs"])
course=np.array([r[:3]+r[-1] for r in runs])[rid]; E=(D["end"]=="Success").astype(float)
nine=sorted(set(course[tr])&set(course[~tr]))
def shift(m):
    g=pd.DataFrame(dict(s=S1[m],u=course[m],y=E[m])).groupby(["s","u"]).y.agg(["sum","count"]).reset_index()
    X=np.c_[pd.get_dummies(g.s.astype(str)).astype(float).values,pd.get_dummies(g.u).astype(float)[nine[1:]].values]
    f=sm.GLM(np.c_[g["sum"],g["count"]-g["sum"]],X,family=sm.families.Binomial()).fit()
    return pd.Series(np.r_[0.0,f.params[-8:]],index=nine)
lev=lambda m: pd.Series(E[m]).groupby(course[m]).mean().reindex(nine)
for k0 in (3,4,5):
    m=(k==k0)&np.isin(course,nine)
    s13,s14=shift(m&tr),shift(m&~tr); l13,l14=lev(tr&(k==1)&np.isin(course,nine)),lev(~tr&(k==1)&np.isin(course,nine))
    print(28*k0,"last-year rate vs 2014 shift %.3f | 2014 rate vs 2014 shift %.3f | 2013 rate vs 2013 shift %.3f"%(l13.corr(s14),l14.corr(s14),l13.corr(s13)))
