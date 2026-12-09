"""Rival forms of the interaction (Section V-A, Table S2): other links, weighted r, higher cell minimums, a
one-parameter scale term and one steepness per course, each with 1,000 simulated data sets. Fixed seed.
Writes results/k06_report.txt.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path

from paths import RESULTS as HERE
pass
import d02_rq123 as q

SEED, DRAWS = 2026, 1000
M5 = ["CCC", "DDD", "EEE", "FFF", "GGG"]
rep = open(HERE / "k06_report.txt", "w", encoding="utf-8")


def say(*a):
    print(*a, file=rep, flush=True)


seen = []
warnings.simplefilter("always")
warnings.showwarning = lambda m, c, *a, **k: seen.append(f"{c.__name__}: {str(m)[:70]}")

D = q.load(28)
W1 = np.ones(D["n_stu"])[D["sid"]]
_, S1, _ = q.tiers(D, W1, False, False)
k, K, tr, rid, last = D["k"], D["K"], D["train"], D["rid"], D["last"]
runs = np.array(D["runs"])
mods = np.array([r[:3] for r in runs])[rid]
pres = np.array([r[-1] for r in runs])[rid]
course = np.char.add(mods, pres)
E = (D["end"] == "Success").astype(float)
LK = dict(logit=sm.families.links.Logit(), probit=sm.families.links.Probit(), cloglog=sm.families.links.CLogLog())


def cells(m, unit):
    g = pd.DataFrame(dict(s=S1[m], u=unit[m], y=E[m])).groupby(["s", "u"]).y.agg(["sum", "count"]).reset_index()
    g.columns = ["s", "u", "y", "n"]
    return g


def parts(g):
    us, ss = sorted(g.u.unique()), sorted(g.s.unique())
    return np.array([us.index(u) for u in g.u]), np.array([ss.index(s) for s in g.s]), len(us), len(ss)


def glm(y, n, X, link="logit"):
    return sm.GLM(np.c_[y, n - y], X, family=sm.families.Binomial(link=LK[link])).fit(maxiter=100)


def additive(y, n, ui, si, nu, ns, link="logit"):
    X = np.c_[np.eye(nu)[ui], np.eye(ns)[si][:, 1:]]
    assert np.linalg.matrix_rank(X) == X.shape[1], "rank-deficient additive design"
    r = glm(y, n, X, link)
    return r.predict(X), np.r_[0, r.params[nu:]], r.params[:nu]


def scale_term(y, n, ui, si, nu, ns, iters=15):
    _, a, b = additive(y, n, ui, si, nu, ns)
    for _ in range(iters):
        ac, bc = a - np.average(a[si], weights=n), b - np.average(b[ui], weights=n)
        X = np.c_[np.eye(nu)[ui], np.eye(ns)[si][:, 1:], ac[si] * bc[ui]]
        r = glm(y, n, X)
        b, a, g = r.params[:nu], np.r_[0, r.params[nu:nu + ns - 1]], r.params[-1]
    return r.predict(X), g


def steepness(y, n, ui, si, nu, ns, iters=25):
    lam = np.ones(nu)
    for _ in range(iters):
        Xs = np.eye(ns)[si] * lam[ui][:, None]
        a = np.r_[0, glm(y, n, np.c_[np.eye(nu)[ui], Xs[:, 1:]]).params[nu:]]
        r2 = glm(y, n, np.c_[np.eye(nu)[ui], np.eye(nu)[ui] * a[si][:, None]])
        lam, b = r2.params[nu:], r2.params[:nu]
    return 1 / (1 + np.exp(-(b[ui] + lam[ui] * a[si]))), lam


def pr(a, b, mn=30):
    A_ = a.reset_index(drop=True).reset_index().rename(columns={"index": "ia"})
    B_ = b.reset_index(drop=True).reset_index().rename(columns={"index": "ib"})
    return A_[A_.n >= mn][["s", "u", "ia", "n"]].merge(B_[B_.n >= mn][["s", "u", "ib", "n"]], on=["s", "u"], suffixes=("a", "b"))


def run(a, b, lab, seed):
    rng = np.random.default_rng([SEED, seed])
    Pa, Pb = parts(a), parts(b)
    ya, na, yb, nb = a.y.values.astype(float), a.n.values.astype(float), b.y.values.astype(float), b.n.values.astype(float)
    P = pr(a, b)
    ma, mb = additive(ya, na, *Pa)[0], additive(yb, nb, *Pb)[0]
    ra, rb = (ya / na - ma)[P.ia], (yb / nb - mb)[P.ib]
    r0, c0 = np.corrcoef(ra, rb)[0, 1], 1e4 * np.cov(ra, rb)[0, 1]
    w = np.sqrt(P.na * P.nb)
    wc = lambda x, y: np.cov(x, y, aweights=w)[0, 1]
    say(f"\n{lab}: additive logit r {r0:.3f}, covariance {c0:.1f}, cells {len(P)}; size-weighted r {wc(ra, rb) / np.sqrt(wc(ra, ra) * wc(rb, rb)):.3f}")
    for mn in (50, 100):
        Q = pr(a, b, mn)
        say(f"  cell minimum {mn}: r {np.corrcoef((ya / na - ma)[Q.ia], (yb / nb - mb)[Q.ib])[0, 1]:.3f}, cells {len(Q)}")
    for l in ("probit", "cloglog"):
        say(f"  link {l}: r {np.corrcoef((ya / na - additive(ya, na, *Pa, l)[0])[P.ia], (yb / nb - additive(yb, nb, *Pb, l)[0])[P.ib])[0, 1]:.3f}")
    ta, ga = scale_term(ya, na, *Pa)
    tb, gb = scale_term(yb, nb, *Pb)
    ka, la = steepness(ya, na, *Pa)
    kb, lb = steepness(yb, nb, *Pb)
    ua, ub = sorted(a.u.unique()), sorted(b.u.unique())
    cm = [u for u in ua if u in ub]
    lam_r = np.corrcoef([la[ua.index(u)] for u in cm], [lb[ub.index(u)] for u in cm])[0, 1]
    for nm, fa, fb, ex in (("scale term", ta, tb, f"g {ga:.3f}, {gb:.3f}"), ("steepness", ka, kb, f"steepness r across {len(cm)} courses {lam_r:.3f}")):
        xa, xb = (ya / na - fa)[P.ia], (yb / nb - fb)[P.ib]
        c1 = 1e4 * np.cov(xa, xb)[0, 1]
        say(f"  {nm}, own residuals: r {np.corrcoef(xa, xb)[0, 1]:.3f}, covariance {c1:.1f}, fall {100 * (1 - c1 / c0):.1f}%; {ex}")
        out = []
        for _ in range(DRAWS):
            sa, sb = rng.binomial(na.astype(int), fa).astype(float), rng.binomial(nb.astype(int), fb).astype(float)
            try:
                out.append(np.corrcoef((sa / na - additive(sa, na, *Pa)[0])[P.ia], (sb / nb - additive(sb, nb, *Pb)[0])[P.ib])[0, 1])
            except Exception:
                pass
        out = np.array(out)
        say(f"    data from this form alone, additive analysis: r median {np.median(out):.3f}, 5th to 95th {np.quantile(out, .05):.3f} to {np.quantile(out, .95):.3f}; share at or above observed {np.mean(out >= r0):.4f}; usable draws {len(out)}")


say("== 1. Rival forms. Seed", SEED, "draws", DRAWS)
seed = 0
for k0 in (3, 4, 5):
    m5 = ~tr & (k == k0) & np.isin(mods, M5)
    run(cells(m5 & (pres == "J"), mods), cells(m5 & (pres == "B"), mods), f"2014J to 2014B, day {28 * k0}", seed)
    seed += 1
    run(cells(tr & (k == k0), course), cells(~tr & (k == k0), course), f"2013 to 2014, day {28 * k0}", seed)
    seed += 1

T = q.targets(D, S1, 12)


def chain(mask):
    ch = q.Chain(12, cal=True, m=5.0, kmax=D["kmax"])
    return ch.fit(ch.codes(S1, k, last), T, mask.astype(float))


pool = chain(tr)
byK = {x: chain(tr & (K == x)) for x in np.unique(K)}
both = sorted({r[:3] + r[-1] for r in runs if "2013" in r} & {r[:3] + r[-1] for r in runs if "2014" in r})
rows = []
for i, r in enumerate(runs):
    if "2014" not in r:
        continue
    ra, _, st, Kr = q.run_obs(D, S1, 12, W1, i)
    ra = np.array(ra)
    S_, F_, W_, _ = pool.roll(st, Kr)
    S2, F2, W2, _ = byK[Kr].roll(st, Kr)
    rows.append(dict(course=r[:3] + r[-1], in_2013=r[:3] + r[-1] in both, s_pool=100 * abs(S_ - ra[0]), mae_pool=100 * np.abs(np.array([S_, F_, W_]) - ra).mean(), s_within=100 * abs(S2 - ra[0]), mae_within=100 * np.abs(np.array([S2, F2, W2]) - ra).mean()))
c = pd.DataFrame(rows).set_index("course")
say("\n== 2. Pooled chain on the 2014 courses with no 2013 run. The course-aware chain backs off to the pooled chain on these courses")
new = c[~c.in_2013]
say(new.round(2).to_string())
say("means:", new.drop(columns="in_2013").mean().round(2).to_dict())
say("\n== 3. Within-length pooled chain, nine courses")
old = c[c.in_2013]
say(f"  Success error all {old.s_within.mean():.2f}, without BBBJ {old.drop('BBBJ').s_within.mean():.2f}, without AAAJ {old.drop('AAAJ').s_within.mean():.2f}; MAE all {old.mae_within.mean():.2f}")
say("\n== Warnings seen:", len(seen))
for w_, n_ in pd.Series(seen, dtype=object).value_counts().items():
    say(f"  {n_} x {w_}")
rep.close()
print("done")
