"""Signal and shared variance of the interaction with a cell jackknife (Table III), and the effect of intake
and finer measures on the repeat (RQ2). Writes results/k01d_report.txt, k01d_variances.csv and k01d_intake.csv.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path
from joblib import Parallel, delayed

from paths import RESULTS as HERE
from paths import RAW
pass
from p02_cross_presentation import design, fit_add, pair, M5

pd.set_option("display.width", 200, "display.max_rows", 200)
SEED, NULL_DRAWS, ABC_DRAWS = 2026, 2000, 60000


def fit(g):
    X, y, n = design(g), g.y.values.astype(float), g.n.values.astype(float)
    mu, ok, _ = fit_add(y, n, X)
    assert ok
    return X, y, n, mu


def abc_job(mJ, nJ, XJ, mB, nB, XB, iJ, iB, nk, P, tier, conc, seed, draws):
    rng = np.random.default_rng(seed)
    w = np.where(tier <= 1, .3, 1.0) if conc else np.ones(nk)
    w = w / np.sqrt(np.mean(w ** 2))
    out = np.zeros((draws, 5))
    for d in range(draws):
        ts, tp = rng.uniform(0, 8), rng.uniform(0, 6)
        sh = rng.normal(0, 1, nk) * w * ts / 100
        pJ = np.clip(mJ + sh[iJ] + rng.normal(0, tp / 100, len(iJ)), .001, .999)
        pB = np.clip(mB + sh[iB] + rng.normal(0, tp / 100, len(iB)), .001, .999)
        yJ, yB = rng.binomial(nJ.astype(int), pJ).astype(float), rng.binomial(nB.astype(int), pB).astype(float)
        fJ, _, _ = fit_add(yJ, nJ, XJ, maxit=100)
        fB, _, _ = fit_add(yB, nB, XB, maxit=100)
        x, y = (yJ / nJ - fJ)[P["iJ"]], (yB / nB - fB)[P["iB"]]
        out[d] = ts, tp, 100 * x.std(ddof=1), 100 * y.std(ddof=1), np.corrcoef(x, y)[0, 1]
    return out


if __name__ == "__main__":
    import d02_rq123 as q
    rep = open(HERE / "k01d_report.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a, file=rep, flush=True)
    D = q.load(28)
    p = D["p"]
    _, S1, _ = q.tiers(D, np.ones(D["n_stu"])[D["sid"]], False, False)
    k, tr, rid = D["k"], D["train"], D["rid"]
    runs = np.array(D["runs"])
    mods = np.array([r[:3] for r in runs])[rid]
    pres = np.array([r[-1] for r in runs])[rid]
    course = np.char.add(mods, pres)
    E = (D["end"] == "Success").astype(float)
    rng = np.random.default_rng(SEED)

    def cells(unit, m):
        g = pd.DataFrame(dict(s=S1[m], mod=unit[m], y=E[m])).groupby(["s", "mod"]).y.agg(["sum", "count"]).reset_index()
        return g.rename(columns={"sum": "y", "count": "n"})
    m5 = np.isin(mods, M5) & ~tr
    pairs = []
    for k0 in (2, 3, 4, 5):
        pairs.append(("2014J to 2014B", 28 * k0, cells(mods, m5 & (pres == "J") & (k == k0)), cells(mods, m5 & (pres == "B") & (k == k0))))
        pairs.append(("2013 to 2014", 28 * k0, cells(course, tr & (k == k0)), cells(course, (~tr) & (k == k0))))

    say("== 1. Variances on kept cells, points squared. Null variance includes the refit; binomial is the plain mean p(1-p)/n")
    rows = []
    for name, day, a, b in pairs:
        XA, yA, nA, muA = fit(a)
        XB, yB, nB, muB = fit(b)
        P = pair(a, b)
        x, y = 100 * (yA / nA - muA)[P["iJ"]], 100 * (yB / nB - muB)[P["iB"]]
        nullA, nullB = [], []
        for _ in range(NULL_DRAWS):
            ys = rng.binomial(nA.astype(int), muA).astype(float)
            f, _, _ = fit_add(ys, nA, XA, maxit=100)
            nullA.append((100 * (ys / nA - f)[P["iJ"]]).var(ddof=1))
            ys = rng.binomial(nB.astype(int), muB).astype(float)
            f, _, _ = fit_add(ys, nB, XB, maxit=100)
            nullB.append((100 * (ys / nB - f)[P["iB"]]).var(ddof=1))
        cov = np.cov(x, y)[0, 1]
        jk = np.array([np.cov(np.delete(x, i), np.delete(y, i))[0, 1] for i in range(len(x))])
        se = np.sqrt((len(x) - 1) / len(x) * ((jk - jk.mean()) ** 2).sum())
        sA, sB = x.var(ddof=1) - np.mean(nullA), y.var(ddof=1) - np.mean(nullB)
        rows.append(dict(comparison=name, day=day, cells=len(x), r=np.corrcoef(x, y)[0, 1], var_a=x.var(ddof=1), var_b=y.var(ddof=1), binom_a=1e4 * (muA * (1 - muA) / nA)[P["iJ"]].mean(), binom_b=1e4 * (muB * (1 - muB) / nB)[P["iB"]].mean(),
                         null_a=np.mean(nullA), null_b=np.mean(nullB), signal_a=sA, signal_b=sB, cov=cov, cov_se=se, shared_sd=np.sqrt(max(cov, 0)), bound_sd=np.sqrt(max(min(sA, sB), 0)), expected_r_if_all_shared=max(min(sA, sB), 0) / np.sqrt(x.var(ddof=1) * y.var(ddof=1))))
    v = pd.DataFrame(rows)
    v.to_csv(HERE / "k01d_variances.csv", index=False)
    say(v.round(2).to_string(index=False))

    a, b = pairs[4][2], pairs[4][3]
    assert pairs[4][1] == 112 and pairs[4][0].startswith("2014J")
    XA, yA, nA, muA = fit(a)
    XB, yB, nB, muB = fit(b)
    P = pair(a, b)
    say("\n== 2. Dispersion by tier, primary comparison. Observed residual SD against the null SD, kept cells")
    tierA = a.s.values[P["iJ"]] // 3
    nA_, nB_ = [], []
    for _ in range(NULL_DRAWS):
        ys = rng.binomial(nA.astype(int), muA).astype(float)
        f, _, _ = fit_add(ys, nA, XA, maxit=100)
        nA_.append(100 * (ys / nA - f)[P["iJ"]])
        ys = rng.binomial(nB.astype(int), muB).astype(float)
        f, _, _ = fit_add(ys, nB, XB, maxit=100)
        nB_.append(100 * (ys / nB - f)[P["iB"]])
    nA_, nB_ = np.array(nA_), np.array(nB_)
    x, y = 100 * (yA / nA - muA)[P["iJ"]], 100 * (yB / nB - muB)[P["iB"]]
    for t_ in sorted(set(tierA)):
        i = tierA == t_
        sa, sb = np.sqrt((nA_[:, i] ** 2).mean()), np.sqrt((nB_[:, i] ** 2).mean())
        say(f"  tier {t_}, {i.sum()} cells: J observed {np.sqrt((x[i] ** 2).mean()):.2f}, null {sa:.2f}; B observed {np.sqrt((y[i] ** 2).mean()):.2f}, null {sb:.2f}; mean fitted J {muA[P['iJ']][i].mean():.2f}, median n J {np.median(nA[P['iJ']][i]):.0f}")
    say(f"  share of null draws with variance at or below observed: J {np.mean(nA_.var(axis=1, ddof=1) <= x.var(ddof=1)):.3f}, B {np.mean(nB_.var(axis=1, ddof=1) <= y.var(ddof=1)):.3f}")

    say("\n== 3. Generators accepted only if both per-set SDs are within 0.3 points of the observed values. Uniform priors: shared SD 0 to 8, specific SD 0 to 6")
    keys = sorted(set(zip(a.s, a["mod"])) | set(zip(b.s, b["mod"])))
    ids = {z: i for i, z in enumerate(keys)}
    iJ = np.array([ids[z] for z in zip(a.s, a["mod"])])
    iB = np.array([ids[z] for z in zip(b.s, b["mod"])])
    tier = np.array([z[0] // 3 for z in keys])
    obs = np.corrcoef(x, y)[0, 1]
    sdJ, sdB = x.std(ddof=1), y.std(ddof=1)
    for lab, conc in (("uniform across tiers", False), ("concentrated in the top two tiers", True)):
        res = np.vstack(Parallel(n_jobs=13)(delayed(abc_job)(muA, nA, XA, muB, nB, XB, iJ, iB, len(keys), P, tier, conc, [SEED, int(conc), j], ABC_DRAWS // 13) for j in range(13)))
        ok = (np.abs(res[:, 2] - sdJ) < .3) & (np.abs(res[:, 3] - sdB) < .3)
        z = res[ok]
        say(f"  {lab}: {ok.sum()} of {len(res)} accepted")
        say(f"    given the per-set SDs: shared SD median {np.median(z[:, 0]):.2f} (5th to 95th {np.quantile(z[:, 0], .05):.2f} to {np.quantile(z[:, 0], .95):.2f}); specific SD median {np.median(z[:, 1]):.2f}; median r {np.median(z[:, 4]):.3f}, 5th to 95th {np.quantile(z[:, 4], .05):.3f} to {np.quantile(z[:, 4], .95):.3f}; share with r at or above {obs:.3f}: {np.mean(z[:, 4] >= obs):.3f}")
        w_ = z[np.abs(z[:, 4] - obs) < .05]
        if len(w_) > 20:
            say(f"    also given r within 0.05: {len(w_)} draws; shared SD median {np.median(w_[:, 0]):.2f} (5th to 95th {np.quantile(w_[:, 0], .05):.2f} to {np.quantile(w_[:, 0], .95):.2f}); specific SD median {np.median(w_[:, 1]):.2f}")

    say("\n== 4. Repeat of the interaction after adding intake and finer measures to state + course, row-level logit within each set. Residual = cell mean of y minus cell mean of fitted p")
    info = pd.read_csv(str(RAW / "studentInfo.csv"), na_values="?")
    p2 = p.merge(info[["code_module", "code_presentation", "id_student", "gender", "highest_education", "imd_band", "age_band", "disability"]], on=["code_module", "code_presentation", "id_student"], how="left")
    assert len(p2) == len(p)
    cats = pd.get_dummies(p2[["gender", "highest_education", "imd_band", "age_band", "disability"]].fillna("NA"), drop_first=True).astype(float).values
    intake = np.c_[cats, np.minimum(p2.num_of_prev_attempts.values, 3), np.log(p2.studied_credits.values), p2.date_registration.fillna(p2.date_registration.median()).values / 100]
    mean0 = p2.mean0.fillna(0).values / 100
    fine = np.c_[mean0, mean0 ** 2, mean0 ** 3, p2.n_missing.values / np.maximum(p2.n_due.values, 1), np.log1p(p2.clicks_w28.values), np.log1p(p2.clicks_w28.values) ** 2, np.log1p(p2.clicks.values), np.log1p(p2.clicks_pre.values), p2.active_days.values / 28]

    def res_table(unit, m, Z):
        Zs = (Z[m] - Z[m].mean(0)) / (Z[m].std(0) + 1e-9) if Z.shape[1] else Z[m]
        Xs = pd.get_dummies(pd.DataFrame(dict(s=S1[m].astype(str), u=unit[m])), drop_first=True).astype(float).values
        X = np.c_[np.ones(m.sum()), Xs, Zs]
        keep = X.std(0) > 0
        keep[0] = True
        f = sm.GLM(E[m], X[:, keep], family=sm.families.Binomial()).fit()
        ph = f.predict(X[:, keep])
        g = pd.DataFrame(dict(s=S1[m], u=unit[m], y=E[m], p=ph)).groupby(["s", "u"]).agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size")).reset_index()
        g["res"] = 100 * (g.y - g.p)
        return g[g.n >= 30]
    rows = []
    for name, unit, ma, mb in (("2014J to 2014B", mods, m5 & (pres == "J"), m5 & (pres == "B")), ("2013 to 2014", course, tr, ~tr)):
        for k0 in (3, 4, 5):
            for lab, Z in (("state + course", np.zeros((len(E), 0))), ("+ intake", intake), ("+ finer measures", fine), ("+ both", np.c_[intake, fine])):
                ga, gb = res_table(unit, ma & (k == k0), Z), res_table(unit, mb & (k == k0), Z)
                j = ga.merge(gb, on=["s", "u"], suffixes=("_a", "_b"))
                cov = np.cov(j.res_a, j.res_b)[0, 1]
                rows.append(dict(comparison=name, day=28 * k0, model=lab, cells=len(j), r=np.corrcoef(j.res_a, j.res_b)[0, 1], cov=cov, shared_sd=np.sqrt(max(cov, 0)), sd_a=j.res_a.std(), sd_b=j.res_b.std()))
    i_ = pd.DataFrame(rows)
    i_.to_csv(HERE / "k01d_intake.csv", index=False)
    say(i_.round(3).to_string(index=False))
    rep.close()
    print(open(HERE / "k01d_report.txt", encoding="utf-8").read())
