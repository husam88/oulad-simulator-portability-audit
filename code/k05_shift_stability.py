"""Stability of the fitted course shift between years and between presentations (Section V-A). No random draws.
Writes results/k05_report.txt.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path

from paths import RESULTS as HERE
pass
import d02_rq123 as q

M5 = ["CCC", "DDD", "EEE", "FFF", "GGG"]
rep = open(HERE / "k05_report.txt", "w", encoding="utf-8")


def say(*a):
    print(*a, file=rep, flush=True)


D = q.load(28)
W1 = np.ones(D["n_stu"])[D["sid"]]
_, S1, _ = q.tiers(D, W1, False, False)
k, tr, rid = D["k"], D["train"], D["rid"]
runs = np.array(D["runs"])
mods = np.array([r[:3] for r in runs])[rid]
pres = np.array([r[-1] for r in runs])[rid]
course = np.char.add(mods, pres)
E = (D["end"] == "Success").astype(float)
nine = sorted(set(course[tr]) & set(course[~tr]))


def shift(m, unit, units):
    g = pd.DataFrame(dict(s=S1[m], u=unit[m], y=E[m])).groupby(["s", "u"]).y.agg(["sum", "count"]).reset_index()
    X = np.c_[pd.get_dummies(g.s.astype(str)).astype(float).values, pd.get_dummies(g.u).astype(float)[units[1:]].values]
    fit = sm.GLM(np.c_[g["sum"], g["count"] - g["sum"]], X, family=sm.families.Binomial()).fit()
    assert fit.converged
    b = np.r_[0.0, fit.params[-(len(units) - 1):]]
    return pd.Series(b - b.mean(), index=units)


def level(m):
    return pd.Series(E[m]).groupby(course[m]).mean().reindex(nine)


say("courses:", ", ".join(nine))
say("\n== 1. Shift, logit scale, 2013 against 2014, nine courses")
rows, tabs = [], {}
for k0 in (2, 3, 4, 5):
    a = shift(tr & (k == k0) & np.isin(course, nine), course, nine)
    b = shift(~tr & (k == k0) & np.isin(course, nine), course, nine)
    tabs[k0] = (a, b)
    drop = {c: a.drop(c).corr(b.drop(c)) for c in nine}
    rows.append(dict(day=28 * k0, r=a.corr(b), spearman=a.corr(b, method="spearman"), drop_lo=min(drop.values()), drop_hi=max(drop.values()), no_AAAJ=drop["AAAJ"], no_BBBJ=drop["BBBJ"],
                     sd_2013=a.std(), sd_2014=b.std(), mean_abs_change=(a - b).abs().mean(), largest_change=(a - b).abs().idxmax()))
say(pd.DataFrame(rows).round(3).to_string(index=False))
say("\nDay 112 shifts")
say(pd.DataFrame(dict(y2013=tabs[4][0], y2014=tabs[4][1])).round(2).T.to_string())

say("\n== 2. Shift, 2014J against 2014B, five modules (n = 5)")
for k0 in (2, 3, 4, 5):
    m5 = ~tr & (k == k0) & np.isin(mods, M5)
    j, b = shift(m5 & (pres == "J"), mods, M5), shift(m5 & (pres == "B"), mods, M5)
    say(f"  day {28 * k0}: r {j.corr(b):.3f}")

say("\n== 3. Shift against overall course Success among all enrolments at day 28, same year, nine courses")
for k0 in (2, 3, 4, 5):
    r13 = tabs[k0][0].corr(level(tr & (k == 1) & np.isin(course, nine)))
    r14 = tabs[k0][1].corr(level(~tr & (k == 1) & np.isin(course, nine)))
    say(f"  day {28 * k0}: 2013 r {r13:.3f}, 2014 r {r14:.3f}")
rep.close()
print(open(HERE / "k05_report.txt", encoding="utf-8").read())
