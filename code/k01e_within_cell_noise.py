"""Noise floor corrected for student heterogeneity within cells (Section IV-B).
Writes results/k01e_report.txt and k01e_noise.csv.
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path

from paths import RESULTS as HERE
from paths import RAW
pass
import d02_rq123 as q
from p02_cross_presentation import M5

pd.set_option("display.width", 200)
D = q.load(28)
p = D["p"]
_, S1, _ = q.tiers(D, np.ones(D["n_stu"])[D["sid"]], False, False)
k, tr, rid = D["k"], D["train"], D["rid"]
runs = np.array(D["runs"])
mods = np.array([r[:3] for r in runs])[rid]
pres = np.array([r[-1] for r in runs])[rid]
course = np.char.add(mods, pres)
E = (D["end"] == "Success").astype(float)
info = pd.read_csv(str(RAW / "studentInfo.csv"), na_values="?")
p2 = p.merge(info[["code_module", "code_presentation", "id_student", "gender", "highest_education", "imd_band", "age_band", "disability"]], on=["code_module", "code_presentation", "id_student"], how="left")
cats = pd.get_dummies(p2[["gender", "highest_education", "imd_band", "age_band", "disability"]].fillna("NA"), drop_first=True).astype(float).values
intake = np.c_[cats, np.minimum(p2.num_of_prev_attempts.values, 3), np.log(p2.studied_credits.values), p2.date_registration.fillna(p2.date_registration.median()).values / 100]
mean0 = p2.mean0.fillna(0).values / 100
fine = np.c_[mean0, mean0 ** 2, mean0 ** 3, p2.n_missing.values / np.maximum(p2.n_due.values, 1), np.log1p(p2.clicks_w28.values), np.log1p(p2.clicks_w28.values) ** 2, np.log1p(p2.clicks.values), np.log1p(p2.clicks_pre.values), p2.active_days.values / 28]
Z = np.c_[intake, fine]


def ratio(unit, m, keys):
    Zs = (Z[m] - Z[m].mean(0)) / (Z[m].std(0) + 1e-9)
    Xs = pd.get_dummies(pd.DataFrame(dict(s=S1[m].astype(str), u=unit[m])), drop_first=True).astype(float).values
    X = np.c_[np.ones(m.sum()), Xs, Zs]
    keep = X.std(0) > 0
    keep[0] = True
    ph = sm.GLM(E[m], X[:, keep], family=sm.families.Binomial()).fit().predict(X[:, keep])
    g = pd.DataFrame(dict(s=S1[m], u=unit[m], p=ph)).groupby(["s", "u"]).p.agg(n="size", mean="mean", het=lambda x: (x * (1 - x)).sum()).reset_index()
    g["hom"] = g["mean"] * (1 - g["mean"]) / g.n
    g["het"] = g.het / g.n ** 2
    g = g.merge(keys, on=["s", "u"])
    return g.het.mean() / g.hom.mean()


v = pd.read_csv(HERE / "k01d_variances.csv")
m5 = np.isin(mods, M5) & ~tr
rows = []
for r_ in v.itertuples():
    k0 = r_.day // 28
    if r_.comparison.startswith("2014J"):
        unit, ma, mb = mods, m5 & (pres == "J") & (k == k0), m5 & (pres == "B") & (k == k0)
    else:
        unit, ma, mb = course, tr & (k == k0), (~tr) & (k == k0)
    ca = pd.DataFrame(dict(s=S1[ma], u=unit[ma])).groupby(["s", "u"]).size().rename("n").reset_index()
    cb = pd.DataFrame(dict(s=S1[mb], u=unit[mb])).groupby(["s", "u"]).size().rename("n").reset_index()
    keys = ca[ca.n >= 30].merge(cb[cb.n >= 30], on=["s", "u"])[["s", "u"]]
    ra, rb = ratio(unit, ma, keys), ratio(unit, mb, keys)
    na, nb = r_.null_a * ra, r_.null_b * rb
    sa, sb = r_.var_a - na, r_.var_b - nb
    rows.append(dict(comparison=r_.comparison, day=r_.day, r=r_.r, ratio_a=ra, ratio_b=rb, signal_a=sa, signal_b=sb, cov=r_.cov, cov_se=r_.cov_se, shared_sd=r_.shared_sd, cov_within=r_.cov <= min(sa, sb),
                     expected_r_if_all_shared=max(min(sa, sb), 0) / np.sqrt(r_.var_a * r_.var_b), reported_sd=np.sqrt(max(min(r_.cov, sa, sb), 0))))
t = pd.DataFrame(rows)
t.to_csv(HERE / "k01e_noise.csv", index=False)
with open(HERE / "k01e_report.txt", "w", encoding="utf-8") as f:
    f.write("Noise scaled for within-cell heterogeneity. Variances in points squared.\n" + t.round(2).to_string(index=False) + "\n")
print(open(HERE / "k01e_report.txt", encoding="utf-8").read())
