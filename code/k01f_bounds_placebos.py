"""Ceiling on the covariance (Section V-A) and the fall in shared variance from intake and finer measures with
jackknife intervals, leave-one-module-out ranges and placebos (Tables IV and S4).
Writes results/k01f_report.txt, k01f_bounds.csv and k01f_change.csv.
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
from scipy import stats
from joblib import Parallel, delayed

from paths import RESULTS as HERE
from paths import RAW
pass
from p02_cross_presentation import design, fit_add, pair, M5

pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 30)
SEED, PLACEBOS, ABC = 2026, 200, 60000


def abc_job(mJ, nJ, XJ, mB, nB, XB, iJ, iB, nk, P, tier, conc, shrink, seed, draws):
    rng = np.random.default_rng(seed)
    w = np.where(tier <= 1, .3, 1.0) if conc else np.ones(nk)
    w = w / np.sqrt(np.mean(w ** 2))
    out = np.zeros((draws, 5))
    for d in range(draws):
        ts, tp = rng.uniform(0, 8), rng.uniform(0, 6)
        sh = rng.normal(0, 1, nk) * w * ts / 100
        pJ = np.clip(mJ + sh[iJ] + rng.normal(0, tp / 100, len(iJ)), .001, .999)
        pB = np.clip(mB + sh[iB] + rng.normal(0, tp / 100, len(iB)), .001, .999)
        yJ = np.clip(nJ * pJ + np.sqrt(shrink[0]) * (rng.binomial(nJ.astype(int), pJ) - nJ * pJ), 0, nJ)
        yB = np.clip(nB * pB + np.sqrt(shrink[1]) * (rng.binomial(nB.astype(int), pB) - nB * pB), 0, nB)
        fJ, _, _ = fit_add(yJ, nJ, XJ, maxit=100)
        fB, _, _ = fit_add(yB, nB, XB, maxit=100)
        x, y = (yJ / nJ - fJ)[P["iJ"]], (yB / nB - fB)[P["iB"]]
        out[d] = ts, tp, 100 * x.std(ddof=1), 100 * y.std(ddof=1), np.corrcoef(x, y)[0, 1]
    return out


def table(s, u, y, Z):
    """Cell residuals, in points, from a row-level logit on state, unit and Z."""
    d = pd.get_dummies(pd.DataFrame(dict(s=s.astype(str), u=u)), drop_first=True).astype(float).values
    X = np.c_[np.ones(len(y)), d]
    if Z.shape[1]:
        X = np.c_[X, (Z - Z.mean(0)) / (Z.std(0) + 1e-9)]
    keep = X.std(0) > 0
    keep[0] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ph = sm.GLM(y, X[:, keep], family=sm.families.Binomial()).fit().predict(X[:, keep])
    g = pd.DataFrame(dict(s=s, u=u, y=y, p=ph)).groupby(["s", "u"]).agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size")).reset_index()
    g["res"] = 100 * (g.y - g.p)
    return g[g.n >= 30][["s", "u", "res"]]


def cov_of(A, B, ZA, ZB):
    a, b = table(A["s"], A["u"], A["y"], ZA), table(B["s"], B["u"], B["y"], ZB)
    j = a.merge(b, on=["s", "u"], suffixes=("_a", "_b"))
    return j, np.cov(j.res_a, j.res_b)[0, 1]


def shuffle(Z, keys, rng):
    out = Z.copy()
    for idx in pd.Series(np.arange(len(Z))).groupby(keys).indices.values():
        out[idx] = Z[rng.permutation(idx)]
    return out


def placebo_job(A, B, ZA, ZB, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "random":
        zA, zB = rng.normal(size=ZA.shape), rng.normal(size=ZB.shape)
    elif kind == "within cell":
        zA = shuffle(ZA, A["s"] * 1000 + pd.factorize(A["u"])[0], rng)
        zB = shuffle(ZB, B["s"] * 1000 + pd.factorize(B["u"])[0], rng)
    else:
        zA = shuffle(ZA, A["s"] * 10 + A["y"].astype(int), rng)
        zB = shuffle(ZB, B["s"] * 10 + B["y"].astype(int), rng)
    return cov_of(A, B, zA, zB)[1]


if __name__ == "__main__":
    import d02_rq123 as q
    rep = open(HERE / "k01f_report.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a, file=rep, flush=True)
    t = pd.read_csv(HERE / "k01e_noise.csv")
    v = pd.read_csv(HERE / "k01d_variances.csv")
    b = t.merge(v[["comparison", "day", "var_a", "var_b"]], on=["comparison", "day"])
    b["ceiling"] = np.sqrt(b.signal_a.clip(lower=0) * b.signal_b.clip(lower=0))
    b["excess"] = b["cov"] - b.ceiling
    b["excess_se"] = b.excess / b.cov_se
    b["max_r"] = b.ceiling / np.sqrt(b.var_a * b.var_b)
    b["capped_sd"] = np.sqrt(np.minimum(b["cov"], b.ceiling))
    b[["comparison", "day", "r", "signal_a", "signal_b", "ceiling", "cov", "cov_se", "excess", "excess_se", "max_r", "capped_sd"]].to_csv(HERE / "k01f_bounds.csv", index=False)
    say("== 1. Covariance against the geometric-mean ceiling, points squared")
    say(b[["comparison", "day", "r", "signal_a", "signal_b", "ceiling", "cov", "cov_se", "excess", "excess_se", "max_r", "capped_sd"]].round(2).to_string(index=False))

    D = q.load(28)
    p = D["p"]
    _, S1, _ = q.tiers(D, np.ones(D["n_stu"])[D["sid"]], False, False)
    k, tr, rid = D["k"], D["train"], D["rid"]
    runs = np.array(D["runs"])
    mods = np.array([r[:3] for r in runs])[rid]
    pres = np.array([r[-1] for r in runs])[rid]
    course = np.char.add(mods, pres)
    E = (D["end"] == "Success").astype(float)
    m5 = np.isin(mods, M5) & ~tr

    def cells(unit, m):
        g = pd.DataFrame(dict(s=S1[m], mod=unit[m], y=E[m])).groupby(["s", "mod"]).y.agg(["sum", "count"]).reset_index()
        return g.rename(columns={"sum": "y", "count": "n"})
    a, c = cells(mods, m5 & (pres == "J") & (k == 4)), cells(mods, m5 & (pres == "B") & (k == 4))
    Xa, Xc = design(a), design(c)
    na, nc = a.n.values.astype(float), c.n.values.astype(float)
    mua, _, _ = fit_add(a.y.values.astype(float), na, Xa)
    muc, _, _ = fit_add(c.y.values.astype(float), nc, Xc)
    P = pair(a, c)
    x, y = 100 * (a.y.values / na - mua)[P["iJ"]], 100 * (c.y.values / nc - muc)[P["iB"]]
    obs, sdA, sdC = np.corrcoef(x, y)[0, 1], x.std(ddof=1), y.std(ddof=1)
    keys = sorted(set(zip(a.s, a["mod"])) | set(zip(c.s, c["mod"])))
    ids = {z: i for i, z in enumerate(keys)}
    iJ, iB = np.array([ids[z] for z in zip(a.s, a["mod"])]), np.array([ids[z] for z in zip(c.s, c["mod"])])
    tier = np.array([z[0] // 3 for z in keys])
    r0 = t[(t.comparison == "2014J to 2014B") & (t.day == 112)].iloc[0]
    say("\n== 2. Generators accepted if both per-set SDs are within 0.3 of the observed. Noise includes the refit; shrink is the within-cell ratio. Priors: shared SD 0 to 8, specific SD 0 to 6")
    for lab, conc, shr in (("uniform, refit only", False, (1.0, 1.0)), ("uniform, refit and within-cell", False, (r0.ratio_a, r0.ratio_b)), ("top two tiers, refit and within-cell", True, (r0.ratio_a, r0.ratio_b))):
        res = np.vstack(Parallel(n_jobs=13)(delayed(abc_job)(mua, na, Xa, muc, nc, Xc, iJ, iB, len(keys), P, tier, conc, shr, [SEED, int(conc), int(shr[0] * 1000), j], ABC // 13) for j in range(13)))
        z = res[(np.abs(res[:, 2] - sdA) < .3) & (np.abs(res[:, 3] - sdC) < .3)]
        se = np.sqrt(np.mean(z[:, 4] >= obs) * (1 - np.mean(z[:, 4] >= obs)) / len(z))
        say(f"  {lab}: {len(z)} accepted; shared SD median {np.median(z[:, 0]):.2f} ({np.quantile(z[:, 0], .05):.2f} to {np.quantile(z[:, 0], .95):.2f}); specific SD median {np.median(z[:, 1]):.2f}; median r {np.median(z[:, 4]):.3f} ({np.quantile(z[:, 4], .05):.3f} to {np.quantile(z[:, 4], .95):.3f}); share with r at or above {obs:.3f}: {np.mean(z[:, 4] >= obs):.3f} (MC SE {se:.3f})")

    say("\n== 3. Fall in shared variance. Interval: cell jackknife, t. LOMO: range leaving out one module. Placebos: mean and 95th percentile fall, %")
    info = pd.read_csv(str(RAW / "studentInfo.csv"), na_values="?")
    p2 = p.merge(info[["code_module", "code_presentation", "id_student", "gender", "highest_education", "imd_band", "age_band", "disability"]], on=["code_module", "code_presentation", "id_student"], how="left")
    cats = pd.get_dummies(p2[["gender", "highest_education", "imd_band", "age_band", "disability"]].fillna("NA"), drop_first=True).astype(float).values
    intake = np.c_[cats, np.minimum(p2.num_of_prev_attempts.values, 3), np.log(p2.studied_credits.values), p2.date_registration.fillna(p2.date_registration.median()).values / 100]
    mean0 = p2.mean0.fillna(0).values / 100
    fine = np.c_[mean0, mean0 ** 2, mean0 ** 3, p2.n_missing.values / np.maximum(p2.n_due.values, 1), np.log1p(p2.clicks_w28.values), np.log1p(p2.clicks_w28.values) ** 2, np.log1p(p2.clicks.values), np.log1p(p2.clicks_pre.values), p2.active_days.values / 28]
    rows = []

    def pack(m, unit):
        return dict(s=S1[m], u=unit[m], y=E[m])
    for name, unit, ma, mb in (("2014J to 2014B", mods, m5 & (pres == "J"), m5 & (pres == "B")), ("2013 to 2014", course, tr, ~tr)):
        for k0 in (3, 4, 5):
            A, B = pack(ma & (k == k0), unit), pack(mb & (k == k0), unit)
            empty = np.zeros((len(A["y"]), 0)), np.zeros((len(B["y"]), 0))
            j0, c0 = cov_of(A, B, *empty)
            for lab, Z in (("intake", intake), ("finer", fine)):
                ZA, ZB = Z[ma & (k == k0)], Z[mb & (k == k0)]
                j1, c1 = cov_of(A, B, ZA, ZB)
                m_ = j0.merge(j1, on=["s", "u"], suffixes=("_0", "_1"))
                n_ = len(m_)

                def fall(i):
                    return 100 * (1 - np.cov(m_.res_a_1.values[i], m_.res_b_1.values[i])[0, 1] / np.cov(m_.res_a_0.values[i], m_.res_b_0.values[i])[0, 1])

                def diff(i):
                    return np.cov(m_.res_a_0.values[i], m_.res_b_0.values[i])[0, 1] - np.cov(m_.res_a_1.values[i], m_.res_b_1.values[i])[0, 1]
                al = np.arange(n_)
                jk = np.array([diff(np.delete(al, i)) for i in al])
                se = np.sqrt((n_ - 1) / n_ * ((jk - jk.mean()) ** 2).sum())
                tq = stats.t.ppf(.975, n_ - 1)
                lo_hi = (diff(al) - tq * se, diff(al) + tq * se)
                um = sorted({u[:3] for u in m_.u})
                lomo = [fall(np.flatnonzero(m_.u.str[:3].values != d_)) for d_ in um]
                row = dict(comparison=name, day=28 * k0, added=lab, columns=Z.shape[1], cov_base=c0, cov_after=c1, fall_pct=100 * (1 - c1 / c0), fall_lo=100 * lo_hi[0] / c0, fall_hi=100 * lo_hi[1] / c0, lomo_lo=min(lomo), lomo_hi=max(lomo))
                for kind in ("random", "within cell", "outcome-linked"):
                    pl = Parallel(n_jobs=13)(delayed(placebo_job)(A, B, ZA, ZB, kind, [SEED, k0, len(name), Z.shape[1], len(kind), i]) for i in range(PLACEBOS))
                    f_ = 100 * (1 - np.array(pl) / c0)
                    row[f"{kind} mean"] = f_.mean()
                    row[f"{kind} 95th"] = np.quantile(f_, .95)
                rows.append(row)
                print(name, k0, lab, flush=True)
    ch = pd.DataFrame(rows)
    ch.to_csv(HERE / "k01f_change.csv", index=False)
    say(ch.round(1).to_string(index=False))
    rep.close()
    print(open(HERE / "k01f_report.txt", encoding="utf-8").read())
