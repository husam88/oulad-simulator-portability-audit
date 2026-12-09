"""Policy cost of ignoring course in known-truth worlds (RQ4, Section V-D).
Effects are assumed and show how the method behaves, not what advising achieves.
Usage: python h02_course_policy.py tables | q | report
Writes results/h02_*.csv and h02_report.txt.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
import d06_rl as r
import d10_transfer_exact as t10

from paths import RESULTS as OUT
pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
REPS = ("S0", "S1", "S2")
Cst = r.COSTS["mid"]
SEED = 2026


def info():
    C = r.base()
    D = C["D"]
    runs = np.array(D["runs"])
    mods = np.array([x[:3] for x in runs])[D["rid"]]
    pres = np.array([x[-1] for x in runs])[D["rid"]]
    course = np.char.add(mods, pres)
    both = sorted(set(course[D["train"]]) & set(course[~D["train"]]))
    return C, D, mods, course, both


def set_start(W, mask):
    """Use the start distribution and course lengths of the rows in mask only."""
    C = r.base()
    D = C["D"]
    f = (D["k"] == 1) & mask
    st = {K: np.bincount(C["s1"][f & (D["K"] == K)], weights=C["w"][f & (D["K"] == K)], minlength=W.n) for K in np.unique(D["K"])}
    tot = sum(v.sum() for v in st.values())
    W.Ks = np.array([K for K in np.unique(D["K"]) if st[K].sum() > 0])
    W.pK = {K: st[K].sum() / tot for K in W.Ks}
    W.start = {K: st[K] / st[K].sum() for K in W.Ks}
    return W


def source_worlds(c, en):
    C, D, mods, course, _ = info()
    e, tr = r.EFFECTS[en], D["train"]
    Wc = r.World("S1prev", (tr & (course == c)).astype(float), e, Cst)
    wt = np.where(course == c, 1.0, 0.1) * tr
    Wm = set_start(r.World("S1prev", wt, e, Cst), tr & (course == c))
    Wl = r.World("S1prev", (tr & (mods != c[:3])).astype(float), e, Cst)
    return Wc, Wm, Wl


def counts(rep, mask):
    C = r.base()
    D = C["D"]
    o = {"S0": C["s1"] // 3, "S1": C["s1"], "S2": C["s2"]}[rep]
    nO = {"S0": 4, "S1": 12, "S2": 36}[rep]
    kc = np.where(D["last"], 0, D["k"])
    return np.bincount(o[mask] * 10 + kc[mask], minlength=nO * 10).reshape(nO, 10)


def with_fallback(A, Ap, rep, mask):
    return np.where(counts(rep, mask) >= 5, A, Ap)


def scale(W, g):
    pr = W.Ta[:, :, :, 0, :][:, :, :, None, :]
    W.Ta = pr + g * (W.Ta - pr)
    return W


def evaluate(Wt, vO, polO, vN, rep, A):
    act = r.table_act(Wt, rep, A)
    v, sh, _ = Wt.evaluate(act)
    ag, _ = Wt.occupancy_agree(polO, act)
    return dict(value=v, regret=vO - v, captured=(v - vN) / (vO - vN) if vO - vN > 1e-9 else np.nan, share_action=sh, agree=ag)


def claim(Ws, rep, A):
    """Value and gain over no action that a source world claims for a table."""
    v = Ws.evaluate(r.table_act(Ws, rep, A))[0]
    n = Ws.evaluate(lambda K, k_: np.zeros((Ws.n, Ws.np), int))[0]
    return v, v - n


def course_job(c, en, Apool, Wp_claim):
    C, D, mods, course, _ = info()
    e = r.EFFECTS[en]
    te = (~D["train"]) & (course == c)
    tr_c = D["train"] & (course == c)
    Wt = r.World("S1prev", te.astype(float), e, Cst)
    vO, polO = Wt.solve()
    vN = Wt.evaluate(lambda K, k_: np.zeros((Wt.n, Wt.np), int))[0]
    Wc, Wm, Wl = source_worlds(c, en)
    rows = []
    for rep in REPS:
        Ap = Apool[rep]
        srcs = {"pooled": (Ap, Wp_claim[rep]), "leave_module_out": (t10.best_table(Wl, rep), Wl),
                "course_2013": (with_fallback(t10.best_table(Wc, rep), Ap, rep, tr_c), Wc),
                "course_weighted": (t10.best_table(Wm, rep), Wm), "target_ceiling": (t10.best_table(Wt, rep), Wt)}
        for nm, (A, Ws) in srcs.items():
            cv, cg = claim(Ws, rep, A)
            rows.append(dict(course=c, effect=en, rep=rep, policy=nm, oracle=vO, none=vN, oracle_gain=vO - vN, claimed_value=cv, claimed_gain=cg, **evaluate(Wt, vO, polO, vN, rep, A)))
    return rows


def null_job(b, en, Apool):
    C, D, mods, course, _ = info()
    rng = np.random.default_rng([SEED, b])
    te = ~D["train"]
    pick = rng.choice(np.unique(D["enr"][te]), 1000, replace=False)
    m = te & np.isin(D["enr"], pick)
    Wt = r.World("S1prev", m.astype(float), r.EFFECTS[en], Cst)
    vO, polO = Wt.solve()
    vN = Wt.evaluate(lambda K, k_: np.zeros((Wt.n, Wt.np), int))[0]
    return [dict(b=b, effect=en, rep=rep, oracle=vO, none=vN, **evaluate(Wt, vO, polO, vN, rep, Apool[rep])) for rep in REPS]


def m50_job(c, en, Apool):
    C, D, mods, course, _ = info()
    orig = r.q.Chain

    class CM(orig):
        def __init__(self, *a, **kw):
            kw["m"] = 50.0
            super().__init__(*a, **kw)
    te = (~D["train"]) & (course == c)
    tr_c = D["train"] & (course == c)
    Wc, Wm, _ = source_worlds(c, en)
    r.q.Chain = CM
    Wt = r.World("S1prev", te.astype(float), r.EFFECTS[en], Cst)
    r.q.Chain = orig
    vO, polO = Wt.solve()
    vN = Wt.evaluate(lambda K, k_: np.zeros((Wt.n, Wt.np), int))[0]
    rows = []
    for rep in REPS:
        for nm, A in (("pooled", Apool[rep]), ("course_2013", with_fallback(t10.best_table(Wc, rep), Apool[rep], rep, tr_c)), ("course_weighted", t10.best_table(Wm, rep))):
            rows.append(dict(course=c, effect=en, rep=rep, policy=nm, oracle_gain=vO - vN, **evaluate(Wt, vO, polO, vN, rep, A)))
    return rows


def mult_job(c, g, Apool):
    C, D, mods, course, _ = info()
    te = (~D["train"]) & (course == c)
    Wt = scale(r.World("S1prev", te.astype(float), r.EFFECTS["e5_10"], Cst), g)
    vO, polO = Wt.solve()
    vN = Wt.evaluate(lambda K, k_: np.zeros((Wt.n, Wt.np), int))[0]
    _, Wm, _ = source_worlds(c, "e5_10")
    Wm = scale(Wm, g)
    rows = []
    for rep in REPS:
        for nm, A in (("pooled, average effect", Apool[rep]), ("course_weighted, told multiplier", t10.best_table(Wm, rep))):
            rows.append(dict(course=c, g=g, rep=rep, policy=nm, oracle_gain=vO - vN, **evaluate(Wt, vO, polO, vN, rep, A)))
    return rows


def boot_job(b):
    C, D, mods, course, both = info()
    rng = np.random.default_rng([SEED, 7, b])
    saved = C["w"]
    C["w"] = rng.multinomial(D["n_stu"], np.ones(D["n_stu"]) / D["n_stu"]).astype(float)[D["sid"]]
    e, tr = r.EFFECTS["e5_10"], D["train"]
    Wp = r.World("S1prev", tr.astype(float), e, Cst)
    Ap = t10.best_table(Wp, "S1")
    rows = []
    for c in both:
        Wt = r.World("S1prev", ((~tr) & (course == c)).astype(float), e, Cst)
        vO, _ = Wt.solve()
        Wm = set_start(r.World("S1prev", np.where(course == c, 1.0, 0.1) * tr, e, Cst), tr & (course == c))
        Am = t10.best_table(Wm, "S1")
        rows.append(dict(b=b, course=c, pooled=vO - Wt.evaluate(r.table_act(Wt, "S1", Ap))[0], weighted=vO - Wt.evaluate(r.table_act(Wt, "S1", Am))[0]))
    C["w"] = saved
    return rows


def q_job(c, en, rep, seed, Wkind):
    """c is None for the pooled world, valued on every course; otherwise the weighted course world."""
    C, D, mods, course, both = info()
    e, tr = r.EFFECTS[en], D["train"]
    if c is None:
        Ws = r.World("S1prev", tr.astype(float), e, Cst)
        tgt = both
    else:
        Ws = set_start(r.World("S1prev", np.where(course == c, 1.0, 0.1) * tr, e, Cst), tr & (course == c))
        tgt = [c]
    A = r.qlearn(Ws, rep, seed, r.EPIS * 10)
    rows = []
    for t_ in tgt:
        Wt = r.World("S1prev", ((~tr) & (course == t_)).astype(float), e, Cst)
        vO, _ = Wt.solve()
        v, sh, _ = Wt.evaluate(r.table_act(Wt, rep, A))
        rows.append(dict(course=t_, effect=en, rep=rep, seed=seed, policy=Wkind, regret=vO - v, share_action=sh))
    return rows


def pooled_tables(en):
    D = r.base()["D"]
    Wp = r.World("S1prev", D["train"].astype(float), r.EFFECTS[en], Cst)
    return {rep: t10.best_table(Wp, rep) for rep in REPS}, Wp


def paired(t, a, b):
    """Paired regret difference a minus b over courses, in points of Success (0.02 of value), by representation."""
    rng, out = np.random.default_rng(SEED), []
    for (en, rep), g in t.groupby(["effect", "rep"]):
        p = g.pivot(index="course", columns="policy", values="regret")
        d = (p[a] - p[b]).values / 0.02
        mo = np.array([c[:3] for c in p.index])
        um = np.unique(mo)
        o = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        m_ = [np.concatenate([d[mo == u] for u in rng.choice(um, len(um))]).mean() for _ in range(2000)]
        out.append(dict(effect=en, rep=rep, a=a, b=b, diff_pts=d.mean(), lo=np.quantile(o, .025), hi=np.quantile(o, .975), mod_lo=np.quantile(m_, .025), mod_hi=np.quantile(m_, .975), better=int((d > 0).sum()), worse=int((d < 0).sum())))
    return pd.DataFrame(out)


def tables():
    _, D, _, _, both = info()
    print("courses", both, flush=True)
    pool = {en: pooled_tables(en) for en in r.EFFECTS}
    claims = {en: {rep: pool[en][1] for rep in REPS} for en in r.EFFECTS}
    res = Parallel(n_jobs=14)(delayed(course_job)(c, en, pool[en][0], claims[en]) for c in both for en in r.EFFECTS)
    t = pd.DataFrame([x for y in res for x in y])
    t.to_csv(OUT / "h02_tables.csv", index=False)
    print("tables done", flush=True)
    n = pd.DataFrame([x for y in Parallel(n_jobs=14)(delayed(null_job)(b, en, pool[en][0]) for b in range(30) for en in ("e2_5", "e5_10")) for x in y])
    n.to_csv(OUT / "h02_null.csv", index=False)
    print("null done", flush=True)
    m = pd.DataFrame([x for y in Parallel(n_jobs=14)(delayed(m50_job)(c, en, pool[en][0]) for c in both for en in ("e2_5", "e5_10")) for x in y])
    m.to_csv(OUT / "h02_m50.csv", index=False)
    g = pd.DataFrame([x for y in Parallel(n_jobs=14)(delayed(mult_job)(c, gv, pool["e5_10"][0]) for c in both for gv in (0.0, 1.0, 2.0)) for x in y])
    g.to_csv(OUT / "h02_mult.csv", index=False)
    print("m50 and multipliers done", flush=True)
    b = pd.DataFrame([x for y in Parallel(n_jobs=14)(delayed(boot_job)(i) for i in range(30)) for x in y])
    b.to_csv(OUT / "h02_boot.csv", index=False)
    report()


def report():
    t, n, m, g, b = (pd.read_csv(OUT / f"h02_{x}.csv") for x in ("tables", "null", "m50", "mult", "boot"))
    tt = t[t.effect != "placebo"]
    with open(OUT / "h02_report.txt", "w", encoding="utf-8") as f:
        f.write("== Mean over nine courses. Regret in value (0.02 = one point of Success), middle cost\n")
        f.write(tt.groupby(["effect", "rep", "policy"])[["regret", "captured", "share_action", "agree"]].mean().round(4).to_string() + "\n\n")
        f.write("== Placebo check: regret should be zero\n" + t[t.effect == "placebo"].groupby(["rep", "policy"]).regret.max().round(5).to_string() + "\n\n")
        f.write("== Pooled regret by course, S0 S1 S2\n" + tt[tt.policy == "pooled"].pivot_table(index=["effect", "course"], columns="rep", values="regret").round(4).to_string() + "\n\n")
        f.write("== Paired differences in points of Success, positive favors the second policy\n")
        for a_, b_ in (("pooled", "course_2013"), ("pooled", "course_weighted"), ("leave_module_out", "pooled"), ("course_2013", "course_weighted")):
            f.write(paired(tt, a_, b_).round(3).to_string(index=False) + "\n")
        f.write("\n== Pooled policy on real courses against random pseudo-courses of 1,000 enrolments\n")
        rp = tt[tt.policy == "pooled"].groupby(["effect", "rep"]).regret.agg(["mean", "max"])
        nu = n.groupby(["effect", "rep"]).regret.agg(null_mean="mean", null_hi=lambda x: x.quantile(.975))
        f.write(rp.join(nu).round(4).to_string() + "\n\n")
        cl = tt[tt.policy.isin(["pooled", "course_2013", "course_weighted"])].copy()
        cl["true_gain"] = cl.value - cl.none
        cl["value_err"] = (cl.claimed_value - cl.value).abs()
        cl["gain_err"] = (cl.claimed_gain - cl.true_gain).abs()
        f.write("== What a simulator claims against the course world: mean absolute error, value units\n" + cl.groupby(["effect", "rep", "policy"])[["value_err", "gain_err", "claimed_gain", "true_gain"]].mean().round(4).to_string() + "\n\n")
        f.write("== Gain available by course (oracle over no action) and no-action value\n" + tt[(tt.policy == "pooled") & (tt.rep == "S1")].pivot_table(index="course", columns="effect", values=["oracle_gain", "none"]).round(4).to_string() + "\n\n")
        f.write("== Target world at m = 50\n" + m.groupby(["effect", "rep", "policy"])[["regret", "captured"]].mean().round(4).to_string() + "\n\n")
        f.write("== Course effect multipliers, largest effect\n" + g.groupby(["g", "rep", "policy"])[["regret", "share_action"]].mean().round(4).to_string() + "\n\n")
        b["d"] = (b.pooled - b.weighted) / 0.02
        bm = b.groupby("b")[["pooled", "weighted", "d"]].mean()
        f.write(f"== Student resamples, S1, largest effect (30): pooled regret {bm.pooled.mean():.4f}, weighted {bm.weighted.mean():.4f}, difference in points {bm.d.mean():.3f} [{bm.d.quantile(.025):.3f}, {bm.d.quantile(.975):.3f}]\n")
    print(open(OUT / "h02_report.txt", encoding="utf-8").read())


def qrun():
    _, D, _, _, both = info()
    jobs = [(None, en, rep, SEED + s, "pooled") for en in ("placebo", "e5_10") for rep in REPS for s in range(5)]
    jobs += [(c, en, rep, SEED + s, "course_weighted") for c in both for en in ("placebo", "e5_10") for rep in REPS for s in range(5)]
    print("jobs", len(jobs), flush=True)
    q_ = pd.DataFrame([x for y in Parallel(n_jobs=14, verbose=5)(delayed(q_job)(*j) for j in jobs) for x in y])
    q_.to_csv(OUT / "h02_q.csv", index=False)
    s = q_.groupby(["effect", "rep", "policy"])[["regret", "share_action"]].mean().round(4)
    p = q_.groupby(["effect", "rep", "course", "policy"]).regret.mean().unstack("policy")
    p["d_pts"] = (p.pooled - p.course_weighted) / 0.02
    w = p.groupby(["effect", "rep"]).d_pts.agg(["mean", lambda x: (x > 0).sum()]).round(3)
    with open(OUT / "h02_report.txt", "a", encoding="utf-8") as f:
        f.write("\n== Q-learning at 2,000,000 episodes, 5 seeds, valued on course 2014 worlds\n" + s.to_string() + "\n\n== pooled minus course-weighted regret, points, courses where the course world won (of 9)\n" + w.to_string() + "\n")
    print(s.to_string()); print(w.to_string())


if __name__ == "__main__":
    {"tables": tables, "q": qrun, "report": report}[sys.argv[1]]()
