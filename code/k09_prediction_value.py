"""Individual prediction: 2014 log loss of course intercepts and of the interaction beyond them, with module-level
intervals (Table S11). Prints its results.
"""
import sys, warnings
pass
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
import d02_rq123 as q
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 200)
from paths import RAW
D = q.load(28)
p = D["p"].copy()
W1 = np.ones(D["n_stu"])[D["sid"]]
S0, S1, _ = q.tiers(D, W1, False, False)
_, S1F, _ = q.tiers(D, W1, True, False)
k, tr, rid = D["k"], D["train"], D["rid"]
runs = np.array(D["runs"])
mods = np.array([r[:3] for r in runs])[rid]; pres = np.array([r[-1] for r in runs])[rid]
course = np.char.add(mods, pres)
E = (D["end"] == "Success").astype(float)
rng = np.random.default_rng(1)
both = sorted(set(course[tr]) & set(course[~tr]))
print("courses", both)


def devs(st, y, c, base=None):
    """cell deviations as in h01; base is optional fitted prob for residualised version."""
    f = pd.DataFrame(dict(s=st, c=c, y=y))
    pl = f.groupby("s").y.mean()
    g = f.groupby(["s", "c"]).y.agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= 30]
    g["dev"] = g["mean"] - g.s.map(pl)
    g["dev_in"] = g.dev - g.groupby("c").dev.transform("mean")
    return g


def add_fit(st, y, c):
    """logit y ~ state + course, returns fitted prob."""
    X = pd.get_dummies(pd.DataFrame(dict(s=st.astype(str), c=c)), drop_first=True).astype(float)
    X.insert(0, "i", 1.0)
    m = sm.GLM(y, X.values, family=sm.families.Binomial()).fit()
    return m.predict(X.values)


def joinr(a, b, col):
    j = a.merge(b, on=["s", "c"], suffixes=("13", "14"))
    return j, np.corrcoef(j[col + "13"], j[col + "14"])[0, 1]


def perm_null(j, col, n=5000):
    """2014 column reassigned across courses; requires a different module. Compare same-state pairs."""
    cs = sorted(j.c.unique()); out = []
    t13 = {c: j[j.c == c].set_index("s")[col + "13"] for c in cs}
    t14 = {c: j[j.c == c].set_index("s")[col + "14"] for c in cs}
    for _ in range(n):
        pi = rng.permutation(cs)
        if any(a[:3] == b[:3] for a, b in zip(cs, pi)):
            continue
        x, y = [], []
        for a, b in zip(cs, pi):
            i = t13[a].index.intersection(t14[b].index)
            x += list(t13[a].loc[i]); y += list(t14[b].loc[i])
        out.append(np.corrcoef(x, y)[0, 1])
    return np.array(out)


print("\n== T1 repeat, and what one logit intercept per course can do")
res_store = {}
for k0 in (2, 3, 4):
    P, G = {}, {}
    for yr, ym in ((13, tr), (14, ~tr)):
        m = ym & (k == k0)
        fit = add_fit(S1[m], E[m], course[m])
        g = devs(S1[m], E[m], course[m])
        fa = pd.DataFrame(dict(s=S1[m], c=course[m], p=fit, y=E[m]))
        pl = fa.groupby("s").y.mean()
        cell = fa.groupby(["s", "c"]).p.mean().rename("padd").reset_index()
        g = g.merge(cell, on=["s", "c"])
        g["add"] = g.padd - g.s.map(pl)                  # deviation one intercept implies
        g["add_in"] = g["add"] - g.groupby("c")["add"].transform("mean")
        g["res"] = g.dev - g["add"]                      # interaction beyond one intercept
        G[yr] = g
    j = G[13].merge(G[14], on=["s", "c"], suffixes=("13", "14"))
    r = lambda a, b: np.corrcoef(j[a], j[b])[0, 1]
    print(f"day {28*k0}: cells {len(j)}  raw r {r('dev13','dev14'):.3f}  mean-removed r {r('dev_in13','dev_in14'):.3f}")
    print(f"   2013 one-intercept-implied dev vs 2014 observed dev: raw r {r('add13','dev14'):.3f}, mean-removed r {r('add_in13','dev_in14'):.3f}")
    print(f"   within 2014, R2 of observed dev on implied dev {r('add14','dev14')**2:.3f}; mean-removed {r('add_in14','dev_in14')**2:.3f}")
    print(f"   interaction residual: SD13 {100*j.res13.std():.2f} SD14 {100*j.res14.std():.2f}, repeat r {r('res13','res14'):.3f}  (obs dev SD14 {100*j.dev14.std():.2f})")
    for col in ("dev", "dev_in", "res"):
        nu = perm_null(j, col)
        ob = r(col + "13", col + "14")
        print(f"   off-module label swap, {col}: n {len(nu)} null mean {nu.mean():.3f} q97.5 {np.quantile(nu,.975):.3f} max {nu.max():.3f}, obs {ob:.3f}, p {(1+(nu>=ob).sum())/(1+len(nu)):.4f}")
    res_store[k0] = j
    if k0 == 4:
        print("   by course r raw/mean-removed:")
        rows = []
        for c, gg in j.groupby("c"):
            rows.append((c, len(gg), np.corrcoef(gg.dev13, gg.dev14)[0, 1], np.corrcoef(gg.dev_in13, gg.dev_in14)[0, 1], np.corrcoef(gg.res13, gg.res14)[0, 1], 100*gg.dev14.mean()))
        print(pd.DataFrame(rows, columns="c cells r_dev r_in r_res meandev14".split()).round(2).to_string(index=False))
        for mo in sorted(set(j.c.str[:3])):
            gg = j[j.c.str[:3] != mo]
            print(f"   drop {mo}: raw {np.corrcoef(gg.dev13,gg.dev14)[0,1]:.3f} in {np.corrcoef(gg.dev_in13,gg.dev_in14)[0,1]:.3f} res {np.corrcoef(gg.res13,gg.res14)[0,1]:.3f}")

print("\n== T1b repeat without enrolments of students also in 2013")
s13 = set(D["sid"][tr])
keep = ~np.isin(D["sid"], list(s13)) | tr
print("share of 2014 course-rows from students also in 2013:", round(1 - keep[~tr].mean(), 3))
for k0 in (2, 3, 4):
    a = devs(S1[tr & (k == k0)], E[tr & (k == k0)], course[tr & (k == k0)])
    m = (~tr) & (k == k0) & keep
    b = devs(S1[m], E[m], course[m])
    j, r0 = joinr(a, b, "dev"); _, r1 = joinr(a, b, "dev_in")
    print(f"day {28*k0}: raw {r0:.3f} mean-removed {r1:.3f} cells {len(j)}")

print("\n== T2 predictive value on 2014, nine courses: log loss, % gain over S1 (2013 fit)")
def ll(y, pr):
    pr = np.clip(pr, 1e-6, 1 - 1e-6); return -(y*np.log(pr) + (1-y)*np.log(1-pr))
for k0 in (2, 3, 4, 5):
    a = tr & (k == k0); b = (~tr) & (k == k0) & np.isin(course, both)
    Xa = pd.get_dummies(pd.DataFrame(dict(s=S1[a].astype(str), c=course[a]))).astype(float)
    Xb = pd.get_dummies(pd.DataFrame(dict(s=S1[b].astype(str), c=course[b]))).astype(float).reindex(columns=Xa.columns, fill_value=0.0)
    sc = [c for c in Xa if c.startswith("s_")]
    m0 = sm.GLM(E[a], Xa[sc].values, family=sm.families.Binomial()).fit()
    p0 = m0.predict(Xb[sc].values)
    m1 = sm.GLM(E[a], Xa.iloc[:, 1:].values, family=sm.families.Binomial()).fit()
    p1 = m1.predict(Xb.iloc[:, 1:].values)
    # saturated with shrink to additive
    pa = pd.Series(m1.predict(Xa.iloc[:, 1:].values)); fa = pd.DataFrame(dict(s=S1[a], c=course[a], y=E[a], p=pa.values))
    tab = fa.groupby(["s", "c"]).agg(sy=("y", "sum"), n=("y", "size"), sp=("p", "sum")).reset_index()
    fb = pd.DataFrame(dict(s=S1[b], c=course[b], p=p1)).merge(tab, on=["s", "c"], how="left").fillna(0)
    out = {}
    for mm in (10, 50, 200):
        # add (observed-expected) cell residual, shrunk
        out[mm] = np.clip(fb.p + (fb.sy - fb.sp) / (fb.n + mm), 1e-4, 1 - 1e-4).values
    # last-year course rate alone, no state
    rate = pd.Series(E[a]).groupby(course[a]).mean()
    p_r = pd.Series(course[b]).map(rate).values
    y = E[b]; l0 = ll(y, p0); base = l0.mean()
    print(f"day {28*k0}: S1 {base:.4f} | +course intercept {100*(l0-ll(y,p1)).mean()/base:.2f}% | +interaction m=10 {100*(l0-ll(y,out[10])).mean()/base:.2f}% m=50 {100*(l0-ll(y,out[50])).mean()/base:.2f}% m=200 {100*(l0-ll(y,out[200])).mean()/base:.2f}% | course rate only {100*(l0-ll(y,p_r)).mean()/base:.2f}%")
    d = pd.Series((ll(y, p1) - ll(y, out[50]))).groupby(pd.Series(course[b]).str[:3].values).mean()
    h = stats.t.ppf(.975, 5) * d.std(ddof=1) / np.sqrt(6)
    print(f"   interaction m=50 beyond intercept, module means t(5): {100*d.mean()/base:.2f}% [{100*(d.mean()-h)/base:.2f}, {100*(d.mean()+h)/base:.2f}] better in {(d>0).sum()} of 6")

print("\n== T3 how much within-state course spread survives finer measures and intake")
info = pd.read_csv(str(RAW / "studentInfo.csv"), na_values="?")
p2 = p.merge(info[["code_module", "code_presentation", "id_student", "gender", "highest_education", "imd_band", "age_band", "disability"]], on=["code_module", "code_presentation", "id_student"], how="left")
assert len(p2) == len(p)
cats = pd.get_dummies(p2[["gender", "highest_education", "imd_band", "age_band", "disability"]].fillna("NA"), drop_first=True).astype(float).values
intake = np.c_[cats, np.minimum(p2.num_of_prev_attempts.values, 3), np.log(p2.studied_credits.values), p2.date_registration.fillna(p2.date_registration.median()).values / 100]
mean0 = p2.mean0.fillna(0).values / 100
fine = np.c_[mean0, mean0**2, mean0**3, p2.n_missing.values / np.maximum(p2.n_due.values, 1), np.log1p(p2.clicks_w28.values), np.log1p(p2.clicks_w28.values)**2, np.log1p(p2.clicks.values), np.log1p(p2.clicks_pre.values), p2.active_days.values / 28]
Sdum = pd.get_dummies(S1.astype(str)).astype(float).values


def within_spread(st, y, r_):
    f = pd.DataFrame(dict(s=st, r=r_, y=y))
    g = f.groupby(["s", "r"]).y.agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= 30]; g = g[g.groupby("s")["r"].transform("count") >= 2]
    mu = (g["mean"]*g["count"]).groupby(g.s).transform("sum") / g["count"].groupby(g.s).transform("sum")
    return 100*np.sqrt(np.average((g["mean"]-mu)**2, weights=g["count"]))


def std(x, m):
    return (x - x[m].mean(0)) / (x[m].std(0) + 1e-9)


rows = []
for k0 in (2, 3, 4):
    a = tr & (k == k0); b = (~tr) & (k == k0)
    res = {}
    for lab, Z in (("S1 only", np.zeros((len(E), 0))), ("+intake", intake), ("+fine state", fine), ("+both", np.c_[intake, fine])):
        Zs = std(Z, a) if Z.shape[1] else Z
        X = np.c_[Sdum, Zs]
        m = sm.GLM(E[a], X[a], family=sm.families.Binomial()).fit()   # fitted on 2013, no course term
        pa, pb = m.predict(X[a]), m.predict(X[b])
        res[lab] = (E[a] - pa, E[b] - pb)
        sa, sb = within_spread(S1[a], E[a]-pa, rid[a]), within_spread(S1[b], E[b]-pb, rid[b])
        ga, gb = devs(S1[a], E[a]-pa, course[a]), devs(S1[b], E[b]-pb, course[b])
        j, r0 = joinr(ga, gb, "dev"); _, r1 = joinr(ga, gb, "dev_in")
        ll0 = ll(E[b], pb).mean()
        rows.append(dict(day=28*k0, model=lab, spread13=sa, spread14=sb, r_raw=r0, r_in=r1, ll14=ll0))
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n== T4 which outcome carries the spread (primary S1, 2014)")
for k0 in (2, 3, 4):
    m = (~tr) & (k == k0)
    W_ = (D["end"][m] == "Withdrawn").astype(float); F_ = (D["end"][m] == "Fail").astype(float)
    nw = D["end"][m] != "Withdrawn"
    print(f"day {28*k0}: Success {within_spread(S1[m],E[m],rid[m]):.2f}  Withdrawn {within_spread(S1[m],W_,rid[m]):.2f}  Fail {within_spread(S1[m],F_,rid[m]):.2f}  Success|not withdrawn {within_spread(S1[m][nw],E[m][nw],rid[m][nw]):.2f}")

print("\n== T5 design facts by run: assessments and position in course")
ass = pd.read_csv(str(RAW / "assessments.csv"), na_values="?")
courses = pd.read_csv(str(RAW / "courses.csv"))
ass["run"] = ass.code_module + "_" + ass.code_presentation
t = ass.groupby("run").apply(lambda g: pd.Series(dict(TMA=(g.assessment_type == "TMA").sum(), CMA=(g.assessment_type == "CMA").sum(), Exam=(g.assessment_type == "Exam").sum(), w_TMA=g.weight[g.assessment_type == "TMA"].sum(), w_CMA=g.weight[g.assessment_type == "CMA"].sum(), w_Exam=g.weight[g.assessment_type == "Exam"].sum())))
ps = pd.DataFrame(dict(run=runs[rid], k=k, nd=p.n_due.values, s0=S0, E=E, end=D["end"], K=D["K"]))
e = ps[ps.k == 4].groupby("run").agg(nd112=("nd", "median"), nowork=("s0", lambda x: (x == 0).mean()), low=("s0", lambda x: (x == 1).mean()), mid=("s0", lambda x: (x == 2).mean()), hi=("s0", lambda x: (x == 3).mean()), Su=("E", "mean"), n112=("E", "size"), K=("K", "first"))
e["n28"] = ps[ps.k == 1].groupby("run").size()
e["alive112"] = e.n112 / e.n28
e["S_all"] = ps[ps.k == 1].groupby("run").E.mean()
print(t.join(e).round(2).to_string())

print("\n== T6 tier meaning: Success by exact score band within tier, 2014, day 112, by course (tier 40-69.99, 70+)")
m = (~tr) & (k == 4) & (S0 >= 2)
f = pd.DataFrame(dict(c=course[m], s0=S0[m], sc=p.mean0.values[m], y=E[m]))
print(f.groupby(["c", "s0"]).agg(mean_score=("sc", "mean"), su=("y", "mean"), n=("y", "size")).unstack("s0").round(2).to_string())
