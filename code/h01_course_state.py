"""Course forecasts of the pooled, length-aware and course-aware simulators and of last year's rate (RQ3, Section V-C).
Writes results/h01_simerr_runs.csv and related files, and h01_report.txt.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import rankdata
import d02_rq123 as q

from paths import RESULTS as OUT
pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
D = q.load(28)
W1 = np.ones(D["n_stu"])[D["sid"]]
S0, S1, _ = q.tiers(D, W1, False, False)
_, S1F, _ = q.tiers(D, W1, True, False)
k, K_, last, tr, rid, mid = D["k"], D["K"], D["last"], D["train"], D["rid"], D["mid"]
runs = np.array(D["runs"])
mods = np.array([r[:3] for r in runs])[rid]
pres = np.array([r[-1] for r in runs])[rid]
course = np.char.add(mods, pres)
E = (D["end"] == "Success").astype(float)
SEED = 2026


def within_spread(st, y, r):
    f = pd.DataFrame(dict(s=st, r=r, y=y))
    g = f.groupby(["s", "r"]).y.agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= 30]
    g = g[g.groupby("s")["r"].transform("count") >= 2]
    tot = g["mean"] * g["count"]
    mu = tot.groupby(g.s).transform("sum") / g["count"].groupby(g.s).transform("sum")
    return np.sqrt(np.average((g["mean"] - mu) ** 2, weights=g["count"]))


def spread_rows(name, st, keep):
    rng, out = np.random.default_rng(SEED), []
    for yr, ym in ((2013, tr), (2014, ~tr)):
        for k0 in (2, 3, 4):
            m = ym & (k == k0) & keep
            s_, y_, r_ = st[m], E[m], rid[m]
            ob = within_spread(s_, y_, r_)
            o = np.argsort(s_, kind="stable")
            s2, y2, r2 = s_[o], y_[o], r_[o]
            ends = np.searchsorted(s2, np.unique(s2), side="right")
            nul = []
            for _ in range(1000):
                yp, st_ = y2.copy(), 0
                for e in ends:
                    yp[st_:e] = rng.permutation(yp[st_:e])
                    st_ = e
                nul.append(within_spread(s2, yp, r2))
            out.append(dict(variant=name, year=yr, day=28 * k0, spread=100 * ob, null_mean=100 * np.mean(nul), null_hi=100 * np.quantile(nul, .975), null_max=100 * np.max(nul)))
    return out


def repeat_rows(name, st, keep):
    rng, out = np.random.default_rng(SEED), []
    for k0 in (2, 3, 4):
        parts = []
        for ym in (tr, ~tr):
            m = ym & (k == k0) & keep
            f = pd.DataFrame(dict(s=st[m], c=course[m], y=E[m]))
            pl = f.groupby("s").y.mean()
            g = f.groupby(["s", "c"]).y.agg(["mean", "count"]).reset_index()
            g = g[g["count"] >= 30]
            g["dev"] = g["mean"] - g.s.map(pl)
            g["dev_in"] = g.dev - g.groupby("c").dev.transform("mean")
            parts.append(g)
        j = parts[0].merge(parts[1], on=["s", "c"], suffixes=("13", "14"))
        j["mod"] = j.c.str[:3]
        um = j["mod"].unique()
        by = {u: j[j["mod"] == u] for u in um}
        for col, lab in (("dev", "raw"), ("dev_in", "course mean removed")):
            bo = []
            for _ in range(2000):
                b = pd.concat([by[u] for u in rng.choice(um, len(um))])
                if b[col + "13"].std() > 0 and b[col + "14"].std() > 0:
                    bo.append(np.corrcoef(b[col + "13"], b[col + "14"])[0, 1])
            out.append(dict(variant=name, day=28 * k0, kind=lab, cells=len(j), courses=j.c.nunique(), r=np.corrcoef(j[col + "13"], j[col + "14"])[0, 1],
                            lo=np.quantile(bo, .025), hi=np.quantile(bo, .975), sd14=100 * j[col + "14"].std()))
    return out


def sim_rows(name, st, drop):
    t = q.targets(D, st, 12)

    def fit(x=None, nX=0):
        ch = q.Chain(12, cal=True, m=5.0, kmax=D["kmax"], nX=nX)
        c = ch.codes(st, k, last, x=x) if nX else ch.codes(st, k, last)
        return ch.fit(c, t, tr * 1.0)
    nM = len(D["mods"])
    xmp = mid * 2 + (pres == "J").astype(int)
    pooled, cc = fit(), fit(xmp, 2 * nM)
    rng, rows = np.random.default_rng(SEED), []
    for i, r in enumerate(runs):
        if not (rid == i).any() or r[:3] in drop:
            continue
        rates, _, start, K = q.run_obs(D, st, 12, W1, i)
        rates = np.array(rates, float)
        S, F, Wd, _ = pooled.roll(start, K)
        x = mid[rid == i][0] * 2 + int(r[-1] == "J")
        S2, F2, W2, _ = cc.roll(start, K, x)
        n = int(((rid == i) & (k == 1)).sum())
        noise = np.abs(rng.multinomial(n, rates / rates.sum(), 4000) / n - rates / rates.sum()).mean()
        rows.append(dict(variant=name, run=r, year=int(r[4:8]), course=r[:3] + r[-1], mod=r[:3], n=n, obs_S=rates[0], sim_S=S, sim_S_course=S2,
                         pooled=100 * np.abs(np.array([S, F, Wd]) - rates).mean(), course_chain=100 * np.abs(np.array([S2, F2, W2]) - rates).mean(), noise=100 * noise))
    d = pd.DataFrame(rows)
    both = sorted(set(d[d.year == 2013].course) & set(d[d.year == 2014].course))
    a = d[d.year == 2013].set_index("course").loc[both]
    b = d[d.year == 2014].set_index("course").loc[both]
    pool_gap = (b.pooled - b.course_chain).values
    train_gap = (b.pooled - a.pooled).values
    mo = np.array([c[:3] for c in both])
    um = np.unique(mo)

    def ci(x):
        o = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        p_ = [np.concatenate([x[mo == u] for u in rng.choice(um, len(um))]).mean() for _ in range(2000)]
        return (*np.quantile(o, [.025, .975]), *np.quantile(p_, [.025, .975]))
    cg, ct = ci(pool_gap), ci(train_gap)
    s = dict(variant=name, courses=len(both), pooled_2013=a.pooled.mean(), pooled_2014=b.pooled.mean(), course_chain_2014=b.course_chain.mean(), noise_2014=b.noise.mean(),
             share_already_in_2013=a.pooled.mean() / b.pooled.mean(),
             pooled_minus_course=pool_gap.mean(), pmc_lo=cg[0], pmc_hi=cg[1], pmc_mod_lo=cg[2], pmc_mod_hi=cg[3], pmc_better=int((pool_gap > 0).sum()),
             y2014_minus_2013=train_gap.mean(), ymt_lo=ct[0], ymt_hi=ct[1], ymt_mod_lo=ct[2], ymt_mod_hi=ct[3],
             r_obs_13_14=np.corrcoef(a.obs_S, b.obs_S)[0, 1])
    for y, g in d.groupby("year"):
        se2 = (g.obs_S * (1 - g.obs_S) / g.n).mean()
        s.update({f"sd_obs_{y}": 100 * g.obs_S.std(), f"sd_true_{y}": 100 * np.sqrt(max(g.obs_S.var() - se2, 0)), f"sd_sim_{y}": 100 * g.sim_S.std(),
                  f"sd_sim_course_{y}": 100 * g.sim_S_course.std(), f"r_sim_{y}": g.obs_S.corr(g.sim_S), f"r_sim_course_{y}": g.obs_S.corr(g.sim_S_course), f"runs_{y}": len(g)})
    return s, d


GRID = (1, 2, 5, 10, 20, 50, 100, 200, 500)


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def enc(a, b, code, parent, m):
    n = code.max() + 1
    su = np.bincount(code[a], weights=E[a], minlength=n)
    co = np.bincount(code[a], minlength=n)
    out = parent.copy()
    x = a | b
    out[x] = (su[code[x]] + m * parent[x]) / (co[code[x]] + m)
    return out


def combine(*a):
    c = a[0].astype(np.int64)
    for x in a[1:]:
        c = c * (int(x.max()) + 1) + x
    return np.unique(c, return_inverse=True)[1]


def parent_cv(chain, aa, bb):
    """Rebuild the parent predictions from the training part of a fold."""
    p_ = np.full(len(E), E[aa].mean())
    for code, m in chain:
        p_ = enc(aa, bb, code, p_, m)
    return p_


def cv_m(a, code, chain, folds):
    best, bm = np.inf, GRID[0]
    for m in GRID:
        tot = 0.0
        for f in range(5):
            aa, bb = a & (folds != f), a & (folds == f)
            tot += ll(E[bb], enc(aa, bb, code, parent_cv(chain, aa, bb), m)[bb]).sum()
        if tot < best:
            best, bm = tot, m
    return bm


def forecast_rows(name, st, keep):
    p, _ = q.history(D, st, 12)
    folds = np.random.default_rng(SEED).integers(0, 5, D["n_stu"])[D["sid"]]
    pj = (pres == "J").astype(int)
    cS, cP, cM, cC = combine(st), combine(st, p), combine(st, mid), combine(st, mid, pj)
    rows = []
    for k0 in (2, 3, 4, 5):
        a = tr & (k == k0) & keep
        mS = cv_m(a, cS, [], folds)
        chainS = [(cS, mS)]
        mP, mM = cv_m(a, cP, chainS, folds), cv_m(a, cM, chainS, folds)
        chainM = chainS + [(cM, mM)]
        mC = cv_m(a, cC, chainM, folds)
        for scope, sc in (("all 2014", np.ones(len(E), bool)), ("without CCC", mods != "CCC")):
            b = (~tr) & (k == k0) & keep & sc
            base = np.full(len(E), E[a].mean())
            pS = enc(a, b, cS, base, mS)
            pP, pM = enc(a, b, cP, pS, mP), enc(a, b, cM, pS, mM)
            pC = enc(a, b, cC, pM, mC)
            y = E[b]
            ls = ll(y, pS[b])
            row = dict(variant=name, scope=scope, day=28 * k0, m=f"{mS}/{mP}/{mM}/{mC}", S1=ls.mean(), auc_S1=auc(y, pS[b]))
            us, inv = np.unique(D["sid"][b], return_inverse=True)
            rng = np.random.default_rng(SEED)
            for lab, x in (("prev", pP), ("module", pM), ("course", pC)):
                d = ls - ll(y, x[b])
                su, co = np.bincount(inv, d), np.bincount(inv)
                bo = [su[i].sum() / co[i].sum() for i in (rng.integers(0, len(us), len(us)) for _ in range(1000))]
                pr = pd.Series(d).groupby(rid[b]).mean().values
                br = pr[rng.integers(0, len(pr), (2000, len(pr)))].mean(1)
                row.update({lab: 100 * d.mean() / ls.mean(), f"{lab}_lo": 100 * np.quantile(bo, .025) / ls.mean(), f"{lab}_hi": 100 * np.quantile(bo, .975) / ls.mean(),
                            f"{lab}_runs_lo": 100 * np.quantile(br, .025) / ls.mean(), f"{lab}_runs_hi": 100 * np.quantile(br, .975) / ls.mean(),
                            f"{lab}_better": int((pr > 0).sum()), "n_runs": len(pr), f"auc_{lab}": auc(y, x[b])})
            rows.append(row)
    return rows


if __name__ == "__main__":
    allr = np.ones(len(E), bool)
    noA = mods != "AAA"
    VAR = [("primary", S1, allr), ("without AAA", S1, noA), ("fixed cutpoints", S1F, allr), ("S0", S0, allr)]
    sp, rp = [], []
    for n, st, ke in VAR:
        sp += spread_rows(n, st, ke)
        rp += repeat_rows(n, st, ke)
        print(n, "spread and repeat done", flush=True)
    sp, rp = pd.DataFrame(sp), pd.DataFrame(rp)
    sp.to_csv(OUT / "h01_spread.csv", index=False)
    rp.to_csv(OUT / "h01_repeat.csv", index=False)
    se, sr = [], []
    for n, st, dr in (("primary", S1, ()), ("without AAA", S1, ("AAA",)), ("fixed cutpoints", S1F, ())):
        a_, b_ = sim_rows(n, st, dr)
        se.append(a_)
        sr.append(b_)
    se, sr = pd.DataFrame(se), pd.concat(sr)
    se.to_csv(OUT / "h01_simerr.csv", index=False)
    sr.to_csv(OUT / "h01_simerr_runs.csv", index=False)
    print("simulator done", flush=True)
    fc = []
    for n, st, ke in (("primary", S1, allr), ("without AAA", S1, noA), ("fixed cutpoints", S1F, allr)):
        fc += forecast_rows(n, st, ke)
        print(n, "forecast done", flush=True)
    fc = pd.DataFrame(fc)
    fc.to_csv(OUT / "h01_forecast.csv", index=False)
    c = ["variant", "scope", "day", "m", "S1", "auc_S1"] + [f"{l}{x}" for l in ("prev", "module", "course") for x in ("", "_lo", "_hi", "_runs_lo", "_runs_hi", "_better")] + ["auc_prev", "auc_module", "auc_course", "n_runs"]
    with open(OUT / "h01_report.txt", "w", encoding="utf-8") as f:
        f.write("== Within-state between-run Success SD (points) against shuffled course labels\n" + sp.round(2).to_string(index=False) + "\n\n")
        f.write("== Repeat of state-by-course deviations, 2013 to 2014, resampling modules\n" + rp.round(3).to_string(index=False) + "\n\n")
        f.write("== Simulator error on courses in both years (points)\n" + se.round(3).T.to_string() + "\n\n")
        f.write("== Runs, primary\n" + sr[sr.variant == "primary"].round(3).to_string(index=False) + "\n\n")
        f.write("== End Success forecast, gain over S1 in percent, positive better\n" + fc[c].round(3).T.to_string() + "\n")
    print(open(OUT / "h01_report.txt", encoding="utf-8").read())
