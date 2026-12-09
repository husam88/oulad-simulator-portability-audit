"""Course-specific gradients against same-size placebos out of sample (Table S3), and Holm adjustment
across the secondary repeat tests (Table III). Writes results/k01c_report.txt and k01c_gradients.csv.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed

from paths import RESULTS as HERE
pass
from p02_cross_presentation import fit_add, M5

pd.set_option("display.width", 200, "display.max_rows", 300)
SEED, PLACEBO, DRAWS = 2026, 1000, 2000


def X_of(g, kind, perm=None):
    """State and unit effects, plus unit-specific gradients. perm maps state to pseudo-state within each unit."""
    s = g.s.values
    u = g.u.values
    if perm is not None:
        s = np.array([perm[a][b] for a, b in zip(u, s)])
    parts = [pd.get_dummies(g.s.astype(str)), pd.get_dummies(g.u)]
    if "tier" in kind:
        parts.append(pd.get_dummies(pd.Series(u) + "_t" + pd.Series(s // 3).astype(str)).set_index(g.index))
    if "eng" in kind:
        parts.append(pd.get_dummies(pd.Series(u) + "_e" + pd.Series(s % 3).astype(str)).set_index(g.index))
    return pd.concat(parts, axis=1).astype(float).values


def mu_of(g, kind, perm=None):
    mu, ok, _ = fit_add(g.y.values.astype(float), g.n.values.astype(float), X_of(g, kind, perm), maxit=200)
    return pd.Series(mu, index=pd.MultiIndex.from_frame(g[["u", "s"]])), ok


def stats_one(a, b, kind, perm, ka, base):
    """Fit on a, test on b. Pattern = gradient fit minus additive fit in a; target = additive residual in b."""
    ma, ok_a = mu_of(a, kind, perm)
    pat = (ma - base["ma"]).loc[ka].values
    left = (base["ra"] - (ma - base["ma"])).loc[ka].values
    y = base["rb"].loc[ka].values
    return dict(r_pattern=np.corrcoef(pat, y)[0, 1] if pat.std() > 0 else np.nan, r_leftover=np.corrcoef(left, y)[0, 1], explained=1 - ((y - pat) ** 2).sum() / (y ** 2).sum(), ok=ok_a)


def prep(a, b):
    ma, _ = mu_of(a, "additive")
    mb, _ = mu_of(b, "additive")
    ra = pd.Series(a.y.values / a.n.values, index=ma.index) - ma
    rb = pd.Series(b.y.values / b.n.values, index=mb.index) - mb
    ka = a[a.n >= 30].set_index(["u", "s"]).index.intersection(b[b.n >= 30].set_index(["u", "s"]).index)
    return dict(ma=ma, ra=ra, rb=rb), ka


def placebo_job(a, b, seed):
    rng = np.random.default_rng(seed)
    units = sorted(set(a.u) | set(b.u))
    perm = {u: rng.permutation(12) for u in units}
    out = {}
    for lab, x, y in (("ab", a, b), ("ba", b, a)):
        base, ka = prep(x, y)
        for kind in ("tier", "eng", "tier eng"):
            s_ = stats_one(x, y, kind, perm, ka, base)
            out[(lab, kind)] = (s_["r_pattern"], s_["r_leftover"], s_["explained"])
    return out


if __name__ == "__main__":
    import d02_rq123 as q
    rep = open(HERE / "k01c_report.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a, file=rep, flush=True)
    D = q.load(28)
    _, S1, _ = q.tiers(D, np.ones(D["n_stu"])[D["sid"]], False, False)
    k, tr, rid = D["k"], D["train"], D["rid"]
    runs = np.array(D["runs"])
    mods = np.array([r[:3] for r in runs])[rid]
    pres = np.array([r[-1] for r in runs])[rid]
    course = np.char.add(mods, pres)
    E = (D["end"] == "Success").astype(float)

    def cells(unit, m):
        g = pd.DataFrame(dict(s=S1[m], u=unit[m], y=E[m])).groupby(["s", "u"]).y.agg(["sum", "count"]).reset_index()
        return g.rename(columns={"sum": "y", "count": "n"})

    m5 = np.isin(mods, M5) & ~tr
    sets = []
    for k0 in (3, 4, 5):
        sets.append(("2014J / 2014B", 28 * k0, cells(mods, m5 & (pres == "J") & (k == k0)), cells(mods, m5 & (pres == "B") & (k == k0))))
        sets.append(("2013 / 2014", 28 * k0, cells(course, tr & (k == k0)), cells(course, (~tr) & (k == k0))))
    rows = []
    say("== 1 and 2. Fit on one set, test on the other. r_pattern: fitted gradient pattern against the other set's additive residual.")
    say("r_leftover: what the gradients leave in the fitting set, against the other set's additive residual. explained: share of the other set's squared residual removed, slope 1.")
    say(f"Placebo: same parameter count on randomly relabelled states, {PLACEBO} draws. p: share of placebo r_pattern at or above the real one.\n")
    for name, day, a, b in sets:
        nu = Parallel(n_jobs=13)(delayed(placebo_job)(a, b, [SEED, day, len(name), i]) for i in range(PLACEBO))
        for lab, x, y, dirn in (("ab", a, b, name.split(" / ")[0] + " to " + name.split(" / ")[1]), ("ba", b, a, name.split(" / ")[1] + " to " + name.split(" / ")[0])):
            base, ka = prep(x, y)
            whole = np.corrcoef(base["ra"].loc[ka], base["rb"].loc[ka])[0, 1]
            for kind in ("tier", "eng", "tier eng"):
                s_ = stats_one(x, y, kind, None, ka, base)
                pl = np.array([n_[(lab, kind)] for n_ in nu])
                rows.append(dict(direction=dirn, day=day, gradients=kind, cells=len(ka), r_whole=whole, r_pattern=s_["r_pattern"], placebo_mean=np.nanmean(pl[:, 0]), placebo_95=np.nanquantile(pl[:, 0], .95), p=(1 + (pl[:, 0] >= s_["r_pattern"]).sum()) / (1 + len(pl)),
                                 r_leftover=s_["r_leftover"], placebo_leftover_mean=np.nanmean(pl[:, 1]), explained=s_["explained"], placebo_explained=np.nanmean(pl[:, 2]), converged=s_["ok"]))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "k01c_gradients.csv", index=False)
    say(t.round(3).to_string(index=False))

    # 3
    say("\n== 3. r above the power model. Day 112, 2014J and 2014B, five modules. Descriptive")
    a, b = cells(mods, m5 & (pres == "J") & (k == 4)), cells(mods, m5 & (pres == "B") & (k == 4))
    base, ka = prep(a, b)
    x, y = base["ra"].loc[ka].values, base["rb"].loc[ka].values
    ob = np.corrcoef(x, y)[0, 1]
    cov = np.cov(x, y)[0, 1]
    say(f"observed: r {ob:.3f}, SD J {100 * x.std(ddof=1):.2f}, SD B {100 * y.std(ddof=1):.2f}, covariance {1e4 * cov:.1f}, shared SD {100 * np.sqrt(cov):.2f}")
    aj, bj = a.set_index(["u", "s"]).reindex(ka), b.set_index(["u", "s"]).reindex(ka)
    muJ, muB = mu_of(a, "additive")[0], mu_of(b, "additive")[0]
    nvJ = (muJ.loc[ka] * (1 - muJ.loc[ka]) / aj.n).values
    nvB = (muB.loc[ka] * (1 - muB.loc[ka]) / bj.n).values
    say(f"binomial noise on kept cells from the real fits: SD J {100 * np.sqrt(nvJ.mean()):.2f}, SD B {100 * np.sqrt(nvB.mean()):.2f}; implied specific plus shared variance J {1e4 * (x.var(ddof=1) - nvJ.mean()):.1f}, B {1e4 * (y.var(ddof=1) - nvB.mean()):.1f}")
    tier_of = np.array([s // 3 for _, s in ka])
    say("by tier, SD J, SD B, mean binomial noise SD J, B, cells:")
    for tr_ in sorted(set(tier_of)):
        i = tier_of == tr_
        say(f"  tier {tr_}: {100 * x[i].std():.2f}, {100 * y[i].std():.2f}, {100 * np.sqrt(nvJ[i].mean()):.2f}, {100 * np.sqrt(nvB[i].mean()):.2f}, {i.sum()}")
    XJ, XB = X_of(a, "additive"), X_of(b, "additive")
    nJ, nB = a.n.values.astype(float), b.n.values.astype(float)
    ids = {key: i for i, key in enumerate(sorted(set(zip(a.u, a.s)) | set(zip(b.u, b.s))))}
    iJ = np.array([ids[z] for z in zip(a.u, a.s)])
    iB = np.array([ids[z] for z in zip(b.u, b.s)])
    tier_id = np.array([key[1] // 3 for key in ids])
    pos_a = a.reset_index(drop=True).reset_index().set_index(["u", "s"])["index"].loc[ka].values
    pos_b = b.reset_index(drop=True).reset_index().set_index(["u", "s"])["index"].loc[ka].values
    mJ0, mB0 = mu_of(a, "additive")[0].values, mu_of(b, "additive")[0].values

    def gen(shared, specific, seed):
        """shared: array of SD by cell key, in points. Real cell sizes and real additive rates."""
        rng = np.random.default_rng(seed)
        res = np.zeros(DRAWS)
        for d in range(DRAWS):
            sh = rng.normal(0, 1, len(ids)) * shared / 100
            pJ = np.clip(mJ0 + sh[iJ] + rng.normal(0, specific / 100, len(iJ)), .001, .999)
            pB = np.clip(mB0 + sh[iB] + rng.normal(0, specific / 100, len(iB)), .001, .999)
            yJ, yB = rng.binomial(nJ.astype(int), pJ).astype(float), rng.binomial(nB.astype(int), pB).astype(float)
            fJ, _, _ = fit_add(yJ, nJ, XJ, maxit=100)
            fB, _, _ = fit_add(yB, nB, XB, maxit=100)
            res[d] = np.corrcoef((yJ / nJ - fJ)[pos_a], (yB / nB - fB)[pos_b])[0, 1]
        return res
    flat = np.ones(len(ids))
    conc = np.where(tier_id <= 1, .3, 1.0)
    conc = conc / np.sqrt(np.mean(conc ** 2))
    gs = [("uniform SD 4.39, specific 2", 4.39 * flat, 2), ("uniform SD 4.39, specific 0", 4.39 * flat, 0), ("uniform SD 5, specific 0", 5 * flat, 0), ("uniform SD 6, specific 0", 6 * flat, 0),
          ("concentrated in the top two tiers, SD 4.39, specific 2", 4.39 * conc, 2), ("concentrated in the top two tiers, SD 4.39, specific 0", 4.39 * conc, 0), ("concentrated, SD 6, specific 0", 6 * conc, 0)]
    out = Parallel(n_jobs=7)(delayed(gen)(s_, sp, [SEED, i]) for i, (_, s_, sp) in enumerate(gs))
    for (lab, _, _), r_ in zip(gs, out):
        say(f"  {lab}: median r {np.median(r_):.3f}, 5th to 95th {np.quantile(r_, .05):.3f} to {np.quantile(r_, .95):.3f}, share at or above {ob:.3f}: {np.mean(r_ >= ob):.3f}")

    # 4
    say("\n== 4. Holm adjustment across the secondary repeat tests (primary specified test excluded)")
    rp = pd.read_csv(HERE / "k01_repeat.csv")
    rp = rp[(rp.variant == "primary") & rp.kind.isin(["2013 to 2014", "2014J to 2014B"]) & ~((rp.kind == "2014J to 2014B") & (rp.day == 112))].sort_values("p").reset_index(drop=True)
    m_ = len(rp)
    rp["holm"] = np.minimum(1, np.maximum.accumulate(rp.p * (m_ - rp.index)))
    say(rp[["kind", "day", "r", "p", "holm"]].round(4).to_string(index=False))
    rep.close()
    print(open(HERE / "k01c_report.txt", encoding="utf-8").read())
