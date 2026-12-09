"""RQ1 to RQ3: repeat of residuals with a parametric bootstrap, size of shift and interaction (Table II),
assessment design (Tables S9, S10), weighted tiers, alignment from the course end, and the forecast table (Table V).
Writes results/k01_report.txt and results/k01_*.csv.
"""
from paths import RESULTS
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

from paths import RESULTS as HERE
from paths import RAW
pass
import d02_rq123 as q
from p02_cross_presentation import design, fit_add, pair, stat, null_draws, M5

pd.set_option("display.width", 220, "display.max_rows", 500, "display.max_columns", 40)
SEED, BN = 2026, 2000
D = q.load(28)
p = D["p"]
W1 = np.ones(D["n_stu"])[D["sid"]]
S0, S1, _ = q.tiers(D, W1, False, False)
_, S1F, _ = q.tiers(D, W1, True, False)
k, K, tr, rid, last = D["k"], D["K"], D["train"], D["rid"], D["last"]
runs = np.array(D["runs"])
run = runs[rid]
mods = np.array([r[:3] for r in runs])[rid]
pres = np.array([r[-1] for r in runs])[rid]
course = np.char.add(mods, pres)
E = (D["end"] == "Success").astype(float)
rng = np.random.default_rng(SEED)
rep = open(HERE / "k01_report.txt", "w", encoding="utf-8")


def say(*a):
    print(*a, file=rep, flush=True)


def cells(st, unit, m):
    g = pd.DataFrame(dict(s=st[m], mod=unit[m], y=E[m])).groupby(["s", "mod"]).y.agg(["sum", "count"]).reset_index()
    return g.rename(columns={"sum": "y", "count": "n"})


def fitted(g):
    X, y, n = design(g), g.y.values.astype(float), g.n.values.astype(float)
    mu, ok, _ = fit_add(y, n, X)
    assert ok
    return X, y, n, mu


def compare(a, b, lab1, lab2, label, draws=BN):
    """r and shared SD of interaction residuals between two sets of cells, against their additive null."""
    XA, yA, nA, muA = fitted(a)
    XB, yB, nB, muB = fitted(b)
    P = pair(a, b)
    rA, rB = yA / nA - muA, yB / nB - muB
    ob, pos, per = stat(rA, rB, P)
    x, y = rA[P["iJ"]], rB[P["iB"]]
    cov = np.cov(x, y)[0, 1]
    nu, npos, bad = null_draws(muA, nA, XA, muB, nB, XB, P, draws, rng)
    pv = (1 + (nu >= ob).sum()) / (1 + (~np.isnan(nu)).sum())
    keep_mod = np.array(list(P["per"].keys()))
    u = sorted({m[:3] for m in keep_mod})
    lo = []
    for d_ in u:
        i = np.concatenate([P["per"][m] for m in keep_mod if m[:3] != d_])
        lo.append((np.corrcoef(x[i], y[i])[0, 1], np.cov(x[i], y[i])[0, 1]))
    lo = np.array(lo)
    return dict(comparison=label, cells=len(x), r=ob, p=pv, null95=np.nanquantile(nu, .95), units_pos=pos, units=len(per), shared_sd=100 * np.sqrt(max(cov, 0)),
                r_drop_lo=lo[:, 0].min(), r_drop_hi=lo[:, 0].max(), sd_drop_lo=100 * np.sqrt(max(lo[:, 1].min(), 0)), sd_drop_hi=100 * np.sqrt(max(lo[:, 1].max(), 0)), non_converged=bad)


# 1. Repeat, year to year and presentation to presentation
say("== 1. Interaction residuals: repeat with a parametric bootstrap (additive model fitted in each set)")
rows = []
noA = mods != "AAA"
for k0 in (2, 3, 4, 5):
    day = 28 * k0
    for lab, st, ke in (("primary", S1, np.ones(len(k), bool)), ("without AAA", S1, noA), ("fixed cutpoints", S1F, np.ones(len(k), bool))):
        a, b = cells(st, course, tr & (k == k0) & ke), cells(st, course, (~tr) & (k == k0) & ke)
        rows.append(dict(kind="2013 to 2014", variant=lab, day=day, **compare(a, b, "2013", "2014", lab)))
    m5 = np.isin(mods, M5) & ~tr
    a, b = cells(S1, mods, m5 & (pres == "J") & (k == k0)), cells(S1, mods, m5 & (pres == "B") & (k == k0))
    rows.append(dict(kind="2014J to 2014B", variant="primary", day=day, **compare(a, b, "J", "B", "primary")))
# aligned from the end of the course: J step 5 and B step 4 are both four steps before the end
m5 = np.isin(mods, M5) & ~tr
a, b = cells(S1, mods, m5 & (pres == "J") & (k == 5)), cells(S1, mods, m5 & (pres == "B") & (k == 4))
rows.append(dict(kind="2014J to 2014B, aligned from end", variant="J day 140, B day 112", day=112, **compare(a, b, "J", "B", "aligned")))
rp = pd.DataFrame(rows)
rp.to_csv(HERE / "k01_repeat.csv", index=False)
say(rp.drop(columns=["comparison", "non_converged"]).round(3).to_string(index=False))
say("non-converged fits across all draws:", int(rp.non_converged.sum()))


# 2. Size
def size(st, unit, m, draws=500):
    g = cells(st, unit, m)
    X, y, n, mu = fitted(g)
    st_rate = g.groupby("s").y.transform("sum") / g.groupby("s").n.transform("sum")
    ok = (n >= 30)
    rate = y / n
    dev, add, res = (rate - st_rate.values)[ok], (mu - st_rate.values)[ok], (rate - mu)[ok]
    nv = []
    for _ in range(draws):
        ys = rng.binomial(n.astype(int), mu).astype(float)
        f, _, _ = fit_add(ys, n, X)
        nv.append(((ys / n - f)[ok]).var(ddof=1))
    nv = np.mean(nv)
    return dict(cells=int(ok.sum()), sd_total=100 * dev.std(ddof=1), sd_shift=100 * add.std(ddof=1), sd_res=100 * res.std(ddof=1), sd_noise=100 * np.sqrt(nv),
                sd_interaction=100 * np.sqrt(max(res.var(ddof=1) - nv, 0)), share_shift=add.var(ddof=1) / dev.var(ddof=1),
                share_interaction=max(res.var(ddof=1) - nv, 0) / dev.var(ddof=1), share_noise=nv / dev.var(ddof=1))


say("\n== 2. Size in points of Success, unweighted across cells of at least 30 rows. Noise floor from the additive model")
rows = []
for k0 in (2, 3, 4, 5):
    for yr, ym in ((2013, tr), (2014, ~tr)):
        rows.append(dict(year=yr, day=28 * k0, **size(S1, course, ym & (k == k0))))
sz = pd.DataFrame(rows)
sz.to_csv(HERE / "k01_size.csv", index=False)
say(sz.round(3).to_string(index=False))

# mixed model check, logit scale
say("\n== 2b. Bayesian mixed model check, logit scale (variational; posterior mean SD of each component)")
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
for k0 in (3, 4):
    for yr, ym in ((2013, tr), (2014, ~tr)):
        m = ym & (k == k0)
        df = pd.DataFrame(dict(y=E[m], s=S1[m].astype(str), c=course[m]))
        df["sc"] = df.s + "_" + df.c
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                r_ = BinomialBayesMixedGLM.from_formula("y ~ C(s)", {"course": "0 + C(c)", "state_course": "0 + C(sc)"}, df).fit_vb()
            say(f"year {yr} day {28 * k0}: course SD {np.exp(r_.vcp_mean[0]):.3f}, state by course SD {np.exp(r_.vcp_mean[1]):.3f}, warnings {len(w)}")
        except Exception as e:
            say(f"year {yr} day {28 * k0}: failed, {e!r}")

# 3. Design
ass = pd.read_csv(str(RAW / "assessments.csv"), na_values="?")
ass["run"] = ass.code_module + "_" + ass.code_presentation
ne = ass[ass.assessment_type != "Exam"]
rows = []
for r in runs:
    a_ = ass[ass.run == r]
    row = dict(run=r, TMA=(a_.assessment_type == "TMA").sum(), CMA=(a_.assessment_type == "CMA").sum(), Exam=(a_.assessment_type == "Exam").sum(),
               w_TMA=a_.weight[a_.assessment_type == "TMA"].sum(), w_CMA=a_.weight[a_.assessment_type == "CMA"].sum(), w_Exam=a_.weight[a_.assessment_type == "Exam"].sum(), K=int(K[run == r][0]))
    for k0 in (2, 3, 4):
        t_ = 28 * k0
        d_ = ne[(ne.run == r) & (ne.date <= t_)]
        row[f"n_due_{t_}"] = len(d_)
        row[f"w_due_{t_}"] = d_.weight.sum()
        mk = (run == r) & (k == k0)
        row[f"mid_{t_}"] = E[mk & (S0 == 2)].mean()
        row[f"top_{t_}"] = E[mk & (S0 == 3)].mean()
        row[f"low_{t_}"] = E[mk & (S0 == 1)].mean()
    row["alive_112"] = ((run == r) & (k == 4)).sum() / ((run == r) & (k == 1)).sum()
    row["success"] = E[(run == r) & (k == 1)].mean()
    rows.append(row)
dg = pd.DataFrame(rows).set_index("run")
dg["design"] = dg[["TMA", "CMA", "Exam", "w_TMA", "w_CMA", "w_Exam"]].astype(int).astype(str).agg("-".join, axis=1)
dg.to_csv(HERE / "k01_design.csv")
say("\n== 3. Design by run")
say(dg.drop(columns="design").round(2).to_string())
say("\nSpearman across the 13 runs of 2014 (descriptive)")
d14 = dg[dg.index.str.contains("2014")]
for a_, b_ in (("n_due_112", "mid_112"), ("w_due_112", "mid_112"), ("n_due_112", "top_112"), ("n_due_112", "low_112"), ("w_due_112", "success")):
    s_ = stats.spearmanr(d14[a_], d14[b_])
    say(f"  {a_} with {b_}: {s_.statistic:.2f}")

# run-level residual pairs
say("\n== 3b. Run pairs: repeat of interaction residuals by whether module and design match (descriptive, pairs are not independent)")
res_by = {}
for k0 in (3, 4, 5):
    for ym in (tr, ~tr):
        g = cells(S1, run, ym & (k == k0))
        _, y, n, mu = fitted(g)
        g["res"] = y / n - mu
        for r_, gg in g.groupby("mod"):
            res_by[(r_, k0)] = gg[gg.n >= 30].set_index("s").res
rows = []
ru = list(runs)
for k0 in (3, 4, 5):
    for i, a_ in enumerate(ru):
        for b_ in ru[i + 1:]:
            x, y = res_by[(a_, k0)], res_by[(b_, k0)]
            ix = x.index.intersection(y.index)
            if len(ix) < 5:
                continue
            same_mod = a_[:3] == b_[:3]
            same_des = dg.design[a_] == dg.design[b_]
            cl = "same module, same design" if same_mod and same_des else ("same module, changed design" if same_mod else "different module")
            rows.append(dict(day=28 * k0, a=a_, b=b_, cells=len(ix), r=np.corrcoef(x.loc[ix], y.loc[ix])[0, 1], rms=100 * np.sqrt(((x.loc[ix] - y.loc[ix]) ** 2).mean()), cls=cl, same_year=a_[4:8] == b_[4:8]))
pr = pd.DataFrame(rows)
pr.to_csv(HERE / "k01_run_pairs.csv", index=False)
say(pr.groupby(["day", "cls"]).agg(pairs=("r", "size"), median_r=("r", "median"), min_r=("r", "min"), max_r=("r", "max"), median_rms=("rms", "median")).round(3).to_string())
say(pr[pr.cls == "same module, changed design"].round(3).to_string(index=False))

# 4. Weighted tiers
say("\n== 4. Tier from the weighted score; zero-weight work falls back to the unweighted mean (GGG throughout)")
cw = np.zeros(len(k))
for (r_, t_), idx in pd.Series(np.arange(len(k))).groupby([run, p.t.values]).groups.items():
    cw[idx] = ne[(ne.run == r_) & (ne.date <= t_)].weight.sum()
wmean = np.where(cw > 0, 100 * p.wscore.fillna(0).values / np.maximum(cw, 1e-9), p.mean0.fillna(0).values)
S0W = np.select([p.n_due.values == 0, wmean >= 70, wmean >= 40], [0, 3, 2], 1)
S1W = S0W * 3 + S1 % 3
for k0 in (2, 3, 4):
    m = k == k0
    say(f"day {28 * k0}: tier unchanged on {np.mean(S0[m] == S0W[m]):.3f} of rows; weighted mean above 100 on {np.mean(wmean[m] > 100.01):.4f}")
rows = []
for k0 in (3, 4, 5):
    for lab, st in (("unweighted", S1), ("weighted", S1W)):
        for yr, ym in ((2013, tr), (2014, ~tr)):
            rows.append(dict(state=lab, year=yr, day=28 * k0, **size(st, course, ym & (k == k0))))
wt = pd.DataFrame(rows)
wt.to_csv(HERE / "k01_weighted_size.csv", index=False)
say(wt.round(3).to_string(index=False))
rows = []
for k0 in (3, 4, 5):
    a, b = cells(S1W, course, tr & (k == k0)), cells(S1W, course, (~tr) & (k == k0))
    rows.append(dict(kind="2013 to 2014", day=28 * k0, **compare(a, b, "2013", "2014", "weighted")))
    m5 = np.isin(mods, M5) & ~tr
    a, b = cells(S1W, mods, m5 & (pres == "J") & (k == k0)), cells(S1W, mods, m5 & (pres == "B") & (k == k0))
    rows.append(dict(kind="2014J to 2014B", day=28 * k0, **compare(a, b, "J", "B", "weighted")))
say(pd.DataFrame(rows).drop(columns=["comparison", "non_converged"]).round(3).to_string(index=False))

# 5. Forecast table
say("\n== 5. Forecast of course levels, nine courses, 2014 (points)")
sr = pd.read_csv(str(RESULTS / "h01_simerr_runs.csv"))
sr = sr[sr.variant == "primary"]
rates = {}
for r_ in runs:
    e_ = D["end"][(run == r_) & (k == 1)]
    rates[r_] = np.array([(e_ == x).mean() for x in ("Success", "Fail", "Withdrawn")])
a_ = sr[sr.year == 2013].set_index("course")
b_ = sr[sr.year == 2014].set_index("course")
both = sorted(set(a_.index) & set(b_.index))
ft = pd.DataFrame(dict(
    s_pooled=100 * (b_.obs_S - b_.sim_S).abs().loc[both], s_chain=100 * (b_.obs_S - b_.sim_S_course).abs().loc[both],
    s_last=[100 * abs(rates[b_.run[c]][0] - rates[a_.run[c]][0]) for c in both],
    mae_pooled=b_.pooled.loc[both], mae_chain=b_.course_chain.loc[both],
    mae_last=[100 * np.abs(rates[b_.run[c]] - rates[a_.run[c]]).mean() for c in both]))
ft["module"] = [c[:3] for c in both]
ft.to_csv(HERE / "k01_forecast.csv")
say(ft.round(2).to_string())
say(ft.drop(columns="module").mean().round(2).to_string())
say("Without BBBJ:", ft.drop(index="BBBJ").drop(columns="module").mean().round(2).to_dict())
say("Without AAAJ:", ft.drop(index="AAAJ").drop(columns="module").mean().round(2).to_dict())


def tci(x):
    v = x.groupby(ft.module).mean()
    h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return round(v.mean(), 2), round(v.mean() - h, 2), round(v.mean() + h, 2)


for lab, x in (("pooled minus chain, three-outcome", ft.mae_pooled - ft.mae_chain), ("last year minus chain, three-outcome", ft.mae_last - ft.mae_chain), ("pooled minus last year, three-outcome", ft.mae_pooled - ft.mae_last),
               ("pooled minus chain, Success", ft.s_pooled - ft.s_chain), ("last year minus chain, Success", ft.s_last - ft.s_chain), ("pooled minus last year, Success", ft.s_pooled - ft.s_last)):
    say(f"  {lab}, module means, t(5): mean, low, high {tci(x)}")
ob = pd.Series({c: rates[b_.run[c]][0] for c in both})
la = pd.Series({c: rates[a_.run[c]][0] for c in both})
say("r with observed Success: pooled %.3f, chain %.3f, last year %.3f" % (ob.corr(b_.sim_S.loc[both]), ob.corr(b_.sim_S_course.loc[both]), ob.corr(la)))

# 6. Identity
say("\n== 6. Identity: pooled and per-run training error, 2013, S1 family (three-outcome, points)")
P1, P2 = q.history(D, S1, 12)
T = q.targets(D, S1, 12)
trn = [i for i, r_ in enumerate(runs) if (tr & (rid == i)).any()]
for m_ in (1e-6, 5.0):
    for nm, o_, us in (("step only", 0, False), ("order 0", 0, True), ("order 1", 1, True), ("order 2", 2, True)):
        errs, pools = [], []
        for Kx in np.unique(K[tr]):
            ch = q.Chain(12, order=o_, cal=True, m=m_, use_s=us, kmax=D["kmax"])
            ch.fit(ch.codes(S1, k, last, P1, P2), T, (tr & (K == Kx)).astype(float))
            st_ = np.bincount(S1[tr & (K == Kx) & (k == 1)], minlength=12).astype(float)
            n_ = st_.sum()
            S_, F_, W_, _ = ch.roll(st_ / n_, int(Kx))
            ends = D["end"][tr & (K == Kx) & (k == 1)]
            pools.append(np.abs(np.array([S_, F_, W_]) - np.array([(ends == x).mean() for x in ("Success", "Fail", "Withdrawn")])).mean())
        ch = q.Chain(12, order=o_, cal=True, m=m_, use_s=us, kmax=D["kmax"])
        ch.fit(ch.codes(S1, k, last, P1, P2), T, tr.astype(float))
        for i in trn:
            ra, _, st_, Kr = q.run_obs(D, S1, 12, W1, i)
            S_, F_, W_, _ = ch.roll(st_, Kr)
            errs.append(np.abs(np.array([S_, F_, W_]) - np.array(ra)).mean())
        say(f"m {m_:g}, {nm}: pooled within course length {100 * max(pools):.4f}; mean run error {100 * np.mean(errs):.2f}")
rep.close()
print(open(HERE / "k01_report.txt", encoding="utf-8").read())
