"""RQ4: factorial of data (pooled or course-weighted) by effect knowledge, with one lognormal multiplier per course
(SD tau), break-even tau at a 0.5-point margin (Table S7), other effect forms and hidden types (Table S6).
Writes results/k02_report.txt and results/k02_*.csv.
"""
from paths import RESULTS
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from joblib import Parallel, delayed

from paths import RESULTS as HERE
pass
import h02_course_policy as h

r, t10 = h.r, h.t10
Cst = h.Cst
GRID = (0, .25, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 6)
TAUS = (0, .1, .25, .5, .75, 1, 1.5)
MARGIN = 0.5
SEED = 2026
ARMS = ("pooled_mean", "pooled_told", "course_mean", "course_told")
pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)


def pool_world(en, g=1.0):
    D = r.base()["D"]
    return h.scale(r.World("S1prev", D["train"].astype(float), r.EFFECTS[en], Cst), g)


def course_world(c, en, g=1.0):
    C, D, mods, course, _ = h.info()
    W = h.set_start(r.World("S1prev", np.where(course == c, 1.0, 0.1) * D["train"], r.EFFECTS[en], Cst), D["train"] & (course == c))
    return h.scale(W, g)


def pool_table(en, g):
    return g, t10.best_table(pool_world(en, g), "S1")


def grid_job(c, en, g, Ap_mean, Ap_told):
    C, D, mods, course, _ = h.info()
    te = (~D["train"]) & (course == c)
    Wt = h.scale(r.World("S1prev", te.astype(float), r.EFFECTS[en], Cst), g)
    vO, _ = Wt.solve()
    vN = Wt.evaluate(lambda K, k_: np.zeros((Wt.n, Wt.np), int))[0]
    tabs = dict(pooled_mean=Ap_mean, pooled_told=Ap_told, course_mean=t10.best_table(course_world(c, en), "S1"), course_told=t10.best_table(course_world(c, en, g), "S1"))
    out = dict(course=c, effect=en, g=g, oracle=vO, none=vN)
    for a, A in tabs.items():
        out[a] = vO - Wt.evaluate(r.table_act(Wt, "S1", A))[0]
    return out


def reform(W, form, e):
    """Replace the action layers of a world with another effect form, keeping the no-action kernel."""
    a2 = 2
    e2 = e[1]
    for kc in range(W.Ta.shape[0]):
        pr = W.Ta[kc, ..., 0, :]
        sh = (W.Ta[kc, ..., a2, :] - (1 - e2) * pr) / e2
        if form == "final":
            if kc != 0:
                W.Ta[kc, ..., 1, :] = pr
                W.Ta[kc, ..., 2, :] = pr
    if form == "risk":
        n, npv = W.n, W.np
        Kx = int(W.Ks.max())
        P0 = W.Ta[:, :, :, 0, :].copy()
        SH = (W.Ta[:, :, :, 2, :] - (1 - e2) * P0) / e2
        v = P0[0] @ W.R
        risks = {0: (1 - v) / 2}
        for k_ in range(Kx - 1, 0, -1):
            cont = np.zeros((n, npv))
            for s_ in range(n):
                cont[s_] = P0[k_, s_][..., :n] @ v[:, s_] + P0[k_, s_][..., n:] @ W.R[n:]
            v = cont
            risks[k_] = np.clip((1 - v) / 2, 0, 1)
        for kc in range(W.Ta.shape[0]):
            rk = risks.get(kc, np.full((n, npv), .5))
            for a, ea in enumerate(e):
                ex = np.minimum(1.0, ea * 2 * rk)[..., None]
                W.Ta[kc, ..., a + 1, :] = (1 - ex) * P0[kc] + ex * SH[kc]
    return W


def form_job(c, en, form, Ap):
    C, D, mods, course, _ = h.info()
    e = r.EFFECTS[en]
    te = (~D["train"]) & (course == c)
    tr_c = D["train"] & (course == c)
    Wt = reform(r.World("S1prev", te.astype(float), e, Cst), form, e)
    vO, _ = Wt.solve()
    vN = Wt.evaluate(lambda K, k_: np.zeros((Wt.n, Wt.np), int))[0]
    Wm = reform(course_world(c, en), form, e)
    Wc = reform(r.World("S1prev", tr_c.astype(float), e, Cst), form, e)
    tabs = dict(pooled=Ap, course_weighted=t10.best_table(Wm, "S1"), course_2013=h.with_fallback(t10.best_table(Wc, "S1"), Ap, "S1", tr_c), ceiling=t10.best_table(Wt, "S1"))
    out = dict(course=c, effect=en, form=form, gain=vO - vN)
    for a, A in tabs.items():
        v, sh, _ = Wt.evaluate(r.table_act(Wt, "S1", A))
        out[a] = vO - v
        out["share_" + a] = sh
    return out


def pool_form(en, form):
    e = r.EFFECTS[en]
    return (en, form), t10.best_table(reform(pool_world(en), form, e), "S1")


def type_job(c, en, Ap):
    C, D, mods, course, _ = h.info()
    p = D["p"]
    e = r.EFFECTS[en]
    te = (~D["train"]) & (course == c)
    first = te & (D["k"] == 1)
    med = np.median(p.clicks_pre.values[first])
    hi = (p.clicks_pre.values >= med) & (p.num_of_prev_attempts.values == 0)
    enr_hi = np.unique(D["enr"][first & hi])
    is_hi = np.isin(D["enr"], enr_hi)
    pi = first[first & is_hi].sum() / first.sum()
    Am = t10.best_table(course_world(c, en), "S1")
    W1, W0 = r.World("S1prev", (te & is_hi).astype(float), e, Cst), r.World("S1prev", (te & ~is_hi).astype(float), e, Cst)
    Wblind = r.World("S1prev", te.astype(float), e, Cst)
    Ab = t10.best_table(Wblind, "S1")
    vO = pi * W1.solve()[0] + (1 - pi) * W0.solve()[0]
    vN = pi * W1.evaluate(lambda K, k_: np.zeros((W1.n, W1.np), int))[0] + (1 - pi) * W0.evaluate(lambda K, k_: np.zeros((W0.n, W0.np), int))[0]

    def val(A):
        return pi * W1.evaluate(r.table_act(W1, "S1", A))[0] + (1 - pi) * W0.evaluate(r.table_act(W0, "S1", A))[0]
    return dict(course=c, effect=en, pi=pi, gain=vO - vN, pooled=vO - val(Ap), course_weighted=vO - val(Am), type_blind_ceiling=vO - val(Ab), gap_types=W1.evaluate(lambda K, k_: np.zeros((W1.n, W1.np), int))[0] - W0.evaluate(lambda K, k_: np.zeros((W0.n, W0.np), int))[0])


def tci(x, idx):
    v = pd.Series(np.asarray(x), index=[c[:3] for c in idx]).groupby(level=0).mean()
    t_ = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - t_, v.mean() + t_


if __name__ == "__main__":
    rep = open(HERE / "k02_report.txt", "w", encoding="utf-8")

    def say(*a):
        print(*a, file=rep, flush=True)
    _, D, _, _, both = h.info()
    rows = []
    for en in ("e5_10", "e2_5"):
        tabs = dict(Parallel(n_jobs=13)(delayed(pool_table)(en, g) for g in GRID))
        rows += Parallel(n_jobs=13)(delayed(grid_job)(c, en, g, tabs[1], tabs[g]) for c in both for g in GRID)
        print(en, "grid done", flush=True)
    g_ = pd.DataFrame(rows)
    g_.to_csv(HERE / "k02_grid.csv", index=False)
    say("== 1. Factorial, by construction. Regret in points of Success; one lognormal multiplier per course, mean 1, SD tau, capped at 6")
    rng = np.random.default_rng(SEED)
    out, per = [], []
    for en in ("e5_10", "e2_5"):
        for tau in TAUS:
            s2 = np.log(1 + tau ** 2)
            z = rng.normal(size=(20000, len(both)))
            gv = np.minimum(np.exp(np.sqrt(s2) * z - s2 / 2), 6.0) if tau > 0 else np.ones((20000, len(both)))
            pc = {a: np.zeros(len(both)) for a in ARMS}
            gain = np.zeros(len(both))
            for i, c in enumerate(both):
                t_ = g_[(g_.effect == en) & (g_.course == c)].sort_values("g")
                for a in ARMS:
                    pc[a][i] = np.interp(gv[:, i], t_.g, t_[a]).mean() / .02
                gain[i] = np.interp(gv[:, i], t_.g, t_.oracle - t_.none).mean() / .02
            row = dict(effect=en, tau=tau, gain_pts=gain.mean(), share_at_cap=(gv >= 6).mean())
            row.update({a: pc[a].mean() for a in ARMS})
            row.update(total=row["pooled_mean"] - row["course_told"], knowledge=row["pooled_mean"] - row["pooled_told"], data=row["pooled_told"] - row["course_told"], data_at_mean=row["pooled_mean"] - row["course_mean"], share_lost=row["pooled_mean"] / gain.mean())
            tt, lo, hi = tci(pc["pooled_told"] - pc["course_told"], both)
            row.update(data_t_lo=lo, data_t_hi=hi)
            out.append(row)
            for i, c in enumerate(both):
                per.append(dict(effect=en, tau=tau, course=c, **{a: pc[a][i] for a in ARMS}, gain=gain[i]))
    f = pd.DataFrame(out)
    f.to_csv(HERE / "k02_factorial.csv", index=False)
    pd.DataFrame(per).to_csv(HERE / "k02_factorial_course.csv", index=False)
    say(f.round(3).to_string(index=False))
    say(f"\nBreak-even tau for a margin of {MARGIN} points")
    for en, t_ in f.groupby("effect"):
        for col in ("total", "knowledge", "data"):
            v, ta = t_[col].values, t_.tau.values
            i = np.flatnonzero(v >= MARGIN)
            be = "not reached by tau = 1.5" if len(i) == 0 else ("at tau = 0" if i[0] == 0 else f"{np.interp(MARGIN, v[i[0] - 1:i[0] + 1], ta[i[0] - 1:i[0] + 1]):.2f}")
            say(f"  {en}, {col}: {be}")
    say("\nRegret on the g grid, mean over courses, points, largest effect")
    say((g_[g_.effect == "e5_10"].groupby("g")[list(ARMS)].mean() / .02).round(3).to_string())

    jobs = [(en, fm) for en in ("e5_10", "e2_5") for fm in ("final", "risk")]
    pf = dict(Parallel(n_jobs=4)(delayed(pool_form)(en, fm) for en, fm in jobs))
    fo = pd.DataFrame(Parallel(n_jobs=13)(delayed(form_job)(c, en, fm, pf[(en, fm)]) for c in both for en, fm in jobs))
    fo.to_csv(HERE / "k02_forms.csv", index=False)
    print("forms done", flush=True)
    say("\n== 2. Other effect forms, equal across courses. Regret in points of Success")
    t0 = pd.read_csv(str(RESULTS / "h02_tables.csv"))
    t0 = t0[t0.rep == "S1"].pivot_table(index=["course", "effect", "oracle_gain"], columns="policy", values="regret").reset_index()
    for en in ("e5_10", "e2_5"):
        z = t0[t0.effect == en]
        say(f"  share form, {en}: gain {z.oracle_gain.mean() / .02:.2f}; pooled {z.pooled.mean() / .02:.3f}, course_weighted {z.course_weighted.mean() / .02:.3f}, course_2013 {z.course_2013.mean() / .02:.3f}, ceiling {z.target_ceiling.mean() / .02:.3f}; pooled share lost {z.pooled.mean() / z.oracle_gain.mean():.3f}")
    for (en, fm), z in fo.groupby(["effect", "form"]):
        a, lo, hi = tci((z.pooled - z.course_weighted) / .02, z.course)
        say(f"  {fm} form, {en}: gain {z.gain.mean() / .02:.2f}; pooled {z.pooled.mean() / .02:.3f}, course_weighted {z.course_weighted.mean() / .02:.3f}, course_2013 {z.course_2013.mean() / .02:.3f}, ceiling {z.ceiling.mean() / .02:.3f}; pooled share lost {z.pooled.mean() / z.gain.mean():.3f}; pooled share acting {z.share_pooled.mean():.3f}; pooled minus weighted, module t(5) {a:.3f} [{lo:.3f}, {hi:.3f}]")
    say(fo.pivot_table(index="course", columns=["effect", "form"], values="pooled").div(.02).round(3).to_string())

    tp = []
    for en in ("e5_10", "e2_5"):
        Ap = t10.best_table(pool_world(en), "S1")
        tp += Parallel(n_jobs=9)(delayed(type_job)(c, en, Ap) for c in both)
    ty = pd.DataFrame(tp)
    ty.to_csv(HERE / "k02_types.csv", index=False)
    say("\n== 3. Truth outside the model class: two hidden types (pre-course clicks at or above the run median and no previous attempt). Regret against a type-aware oracle, points")
    say((ty.set_index(["effect", "course"])[["gain", "pooled", "course_weighted", "type_blind_ceiling", "gap_types"]] / .02).join(ty.set_index(["effect", "course"]).pi).round(3).to_string())
    for en, z in ty.groupby("effect"):
        a, lo, hi = tci((z.pooled - z.course_weighted) / .02, z.course)
        say(f"  {en}: gain {z.gain.mean() / .02:.2f}; pooled {z.pooled.mean() / .02:.3f}, course_weighted {z.course_weighted.mean() / .02:.3f}, type-blind ceiling {z.type_blind_ceiling.mean() / .02:.3f}; pooled minus weighted, module t(5) {a:.3f} [{lo:.3f}, {hi:.3f}]")

    say("\n== 4. h02 by module (S1, equal effects)")
    for en in ("e5_10", "e2_5"):
        z = t0[t0.effect == en].set_index("course")
        for b_ in ("course_2013", "course_weighted"):
            d_ = (z.pooled - z[b_]) / .02
            a, lo, hi = tci(d_, z.index)
            say(f"  {en}, pooled minus {b_}: course mean {d_.mean():.3f}, without AAA {d_.drop('AAAJ').mean():.3f}, module mean t(5) {a:.3f} [{lo:.3f}, {hi:.3f}]; by course {d_.round(3).to_dict()}")
        lv = pd.read_csv(str(RESULTS / "h02_tables.csv"))
        lv = lv[(lv.effect == en) & (lv.rep == "S1") & (lv.policy == "pooled")].set_index("course")
        base = r.World("S1prev", D["train"].astype(float), r.EFFECTS[en], Cst)
        n_ = base.evaluate(lambda K, k_: np.zeros((base.n, base.np), int))[0]
        s_ = stats.spearmanr(lv.none - n_, lv.regret)
        say(f"  {en}: Spearman of regret with course level above pooled {s_.statistic:.2f}; with absolute gap {stats.spearmanr((lv.none - n_).abs(), lv.regret).statistic:.2f}; regret as share of gain by course {(lv.regret / lv.oracle_gain).round(3).to_dict()}")
    q_ = pd.read_csv(str(RESULTS / "h02_q.csv"))
    q_ = q_[q_.rep == "S1"]
    for en, g0 in q_.groupby("effect"):
        pv = g0.groupby(["course", "policy"]).regret.mean().unstack("policy")
        d_ = (pv.pooled - pv.course_weighted) / .02
        rg = np.random.default_rng(SEED)
        o = [d_.values[rg.integers(0, 9, 9)].mean() for _ in range(4000)]
        a, lo, hi = tci(d_, d_.index)
        say(f"  Q-learning, {en}: pooled minus weighted {d_.mean():.3f}, course bootstrap [{np.quantile(o, .025):.3f}, {np.quantile(o, .975):.3f}], module t(5) {a:.3f} [{lo:.3f}, {hi:.3f}]")
    rep.close()
    print(open(HERE / "k02_report.txt", encoding="utf-8").read())
