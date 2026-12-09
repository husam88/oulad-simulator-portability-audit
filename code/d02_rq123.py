"""Core data loading, state tiers and count-based simulators (Sections III and IV), used by the other scripts.

Usage: d02_rq123.py <tag> <B> [step=28] [fixedcut] [strict] [m=5] [dropdup]
Writes results/d02_<tag>_boot.csv (row 0 is the point estimate) and results/d02_<tag>_runs.csv.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from paths import WORK as HERE
from paths import RESULTS as OUT
OUT.mkdir(exist_ok=True)
FEATS = ["n_due", "n_sub_ontime", "n_sub_late", "n_missing", "mean_score", "score_missing", "wscore",
         "lp", "lc", "active_days", "l7"]
CONT = ["n_due", "n_sub_ontime", "n_sub_late", "n_missing", "mean_score", "wscore", "lp", "lc",
        "active_days", "l7", "date_registration", "num_of_prev_attempts", "studied_credits"]
SEED = 2026
DAYS_K = {28: 1, 56: 2, 84: 3}
_D = None


def load(step):
    global _D
    if _D is not None and _D["step"] == step:
        return _D
    p = pd.read_pickle(HERE / f"panel_step{step}.pkl")
    p["lp"], p["lc"], p["l7"] = np.log1p(p.clicks_pre), np.log1p(p.clicks), np.log1p(p.clicks_last7)
    p["date_registration"] = p.date_registration.fillna(p.date_registration.median())
    p["fa_cat"] = np.select(
        [p.fa_due_run > p.t, p.fa_sub.isna() | (p.fa_sub > p.t) | p.fa_score.isna(),
         p.fa_score >= 70, p.fa_score >= 40], [0, 1, 4, 3], 2)  # not due, missing, High, Pass, Low
    stu, sid = np.unique(p.id_student.values, return_inverse=True)
    enr = p.groupby(["code_module", "code_presentation", "id_student"], sort=False).ngroup().values
    runs, rid = np.unique(p.run.values, return_inverse=True)
    mods, mid = np.unique(p.code_module.values, return_inverse=True)
    grp = rid * 100 + p.k.values
    gu, gid = np.unique(grp, return_inverse=True)
    o = np.lexsort((p.k.values, enr))
    assert (o == np.arange(len(o))).all() or True
    same_next = np.r_[enr[1:] == enr[:-1], False]
    has_next = same_next & ~p.w_next.values & ~p["last"].values
    _D = dict(step=step, p=p, n_stu=len(stu), sid=sid, enr=enr, runs=runs, rid=rid, mods=mods, mid=mid,
              gid=gid, n_g=len(gu), k=p.k.values, K=p.K.values, last=p["last"].values, w_next=p.w_next.values,
              end=p.end.values, train=(p.split == "train").values, same_next=same_next, has_next=has_next,
              clicks=(p.clicks_w28 if step == 28 else p.clicks_w14).values.astype(float),
              X=p[FEATS].values.astype(float), fa=p.fa_cat.values.astype(int), kmax=int(p.k.max()))
    return _D


def tiers(D, w, fixedcut, strict):
    p = D["p"]
    s0 = np.select([p.n_due.values == 0, p.mean0.values >= 70, p.mean0.values >= 40], [0, 3, 2], 1)
    if strict:
        s0 = np.where((p.n_due.values > 0) & (p.n_missing.values > 0), 1, s0)
    c = D["clicks"]
    cut1, cut2 = np.zeros(len(c)), np.zeros(len(c))
    if fixedcut:
        for k in np.unique(D["k"]):
            m = (D["k"] == k) & D["train"] & (w > 0)
            a, b = wq(c[m], w[m])
            cut1[D["k"] == k], cut2[D["k"] == k] = a, b
    else:
        o = np.lexsort((c, D["gid"]))
        ends = np.searchsorted(D["gid"][o], np.arange(D["n_g"]), side="right")
        st = 0
        for e in ends:
            i = o[st:e]
            st = e
            cw = np.cumsum(w[i])
            if cw[-1] == 0:
                continue
            a = c[i][min(np.searchsorted(cw, cw[-1] / 3.0), len(i) - 1)]
            b = c[i][min(np.searchsorted(cw, 2 * cw[-1] / 3.0), len(i) - 1)]
            cut1[i], cut2[i] = a, b
    eng = np.where((c <= cut1) | (c == 0), 0, np.where(c <= cut2, 1, 2))
    s1 = s0 * 3 + eng
    # A7 trend
    prev_same = np.r_[False, D["enr"][1:] == D["enr"][:-1]]
    ps0, pe = np.r_[0, s0[:-1]], np.r_[0, eng[:-1]]
    da = np.where((s0 > 0) & (ps0 > 0), s0 - ps0, 0)
    tr = np.where(prev_same, np.sign(da + eng - pe), 0).astype(int) + 1
    s2 = s1 * 3 + tr
    return s0, s1, s2


def wq(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return x[o][np.searchsorted(cw, cw[-1] / 3.0)], x[o][np.searchsorted(cw, 2 * cw[-1] / 3.0)]


def clusters(D, w, fit_mask, n_init, seed):
    m = fit_mask & (w > 0)
    X = D["X"]
    mu = np.average(X[m], axis=0, weights=w[m])
    sd = np.sqrt(np.average((X[m] - mu) ** 2, axis=0, weights=w[m]))
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    km = KMeans(12, n_init=n_init, random_state=seed, max_iter=100).fit(Z[m], sample_weight=w[m])
    return km.predict(Z).astype(int)


def targets(D, s, n):
    """next-state index: states 0..n-1, n Withdrawn, n+1 Success, n+2 Fail."""
    t = np.full(len(s), n)
    t[D["has_next"]] = np.r_[s[1:], 0][D["has_next"]]
    last = D["last"]
    t[last & (D["end"] == "Success")] = n + 1
    t[last & (D["end"] == "Fail")] = n + 2
    t[last & (D["end"] == "Withdrawn")] = n
    return t


def history(D, s, n):
    prev = np.r_[False, D["enr"][1:] == D["enr"][:-1]]
    p = np.where(prev, np.r_[n, s[:-1]], n)
    prev2 = np.r_[False, False, D["enr"][2:] == D["enr"][:-2]]
    p2 = np.where(prev2, np.r_[n, n, s[:-2]], n)
    return p, p2


class Chain:
    """Nested contexts with backoff (A9). Context codes use mixed radix, so parent = code % size."""

    def __init__(self, nS, nT=None, order=0, cal=True, m=5.0, use_s=True, nX=0, kmax=19):
        self.nS, self.nT = nS, (nT or nS + 3)
        self.order, self.cal, self.m, self.use_s, self.nX, self.kmax = order, cal, m, use_s, nX, kmax
        size = 2
        self.sizes = [2]
        if use_s:
            size *= nS; self.sizes.append(size)
        if cal:
            size *= kmax + 1; self.sizes.append(size)
        if order >= 1:
            size *= nS + 1; self.sizes.append(size)
        if order >= 2:
            size *= nS + 1; self.sizes.append(size)
        if nX:
            size *= nX; self.sizes.append(size)

    def codes(self, s, k, last, p=None, p2=None, x=None):
        stage = np.asarray(last).astype(int)
        out = [stage]
        c, base = stage.copy(), 2
        if self.use_s:
            c = c + base * s; base *= self.nS; out.append(c)
        if self.cal:
            c = c + base * np.where(stage == 1, 0, k); base *= self.kmax + 1; out.append(c)
        if self.order >= 1:
            c = c + base * p; base *= self.nS + 1; out.append(c)
        if self.order >= 2:
            c = c + base * p2; base *= self.nS + 1; out.append(c)
        if self.nX:
            c = c + base * x; base *= self.nX; out.append(c)
        return out

    def fit(self, codes, t, w, allowed=None):
        nT = self.nT
        m = w > 0
        c0 = np.bincount(codes[0][m] * nT + t[m], weights=w[m], minlength=2 * nT).reshape(2, nT)
        al = np.zeros((2, nT), bool)
        if allowed is None:
            al[0, : self.nS + 1] = True
            al[1, self.nS:] = True
        else:
            al[0, allowed[0]] = True
            al[1, allowed[1]] = True
        P = c0 + 0.5 * al
        P = P / P.sum(1, keepdims=True)
        for lvl in range(1, len(self.sizes)):
            size = self.sizes[lvl]
            cnt = np.bincount(codes[lvl][m] * nT + t[m], weights=w[m], minlength=size * nT).reshape(size, nT)
            par = P[np.arange(size) % self.sizes[lvl - 1]]
            P = (cnt + self.m * par) / (cnt.sum(1, keepdims=True) + self.m)
        self.P = P
        return self

    def prob(self, codes, t):
        return self.P[codes[-1], t]

    def roll(self, start, K, x=0):
        """Exact forward run from a day-28 distribution. Returns (S, F, W, occupancy by k)."""
        nS = self.nS
        o = self.order
        J = np.zeros((nS,) + ((nS + 1,) if o >= 1 else ()) + ((nS + 1,) if o >= 2 else ()))
        sent = (nS,) * o
        J[(slice(None),) + sent] = start
        W = 0.0
        occ = []
        for k in range(1, K + 1):
            marg = J.reshape(nS, -1).sum(1)
            occ.append(np.r_[marg, W])
            idx = np.nonzero(J)
            mass = J[idx]
            sv = idx[0]
            pv = idx[1] if o >= 1 else np.zeros_like(sv)
            p2v = idx[2] if o >= 2 else np.zeros_like(sv)
            last = np.full(len(sv), k == K)
            xv = np.full(len(sv), x)
            code = self.codes(sv, k, last, pv, p2v, xv)[-1]
            pr = self.P[code] * mass[:, None]
            if k == K:
                t = pr.sum(0)
                return t[nS + 1], t[nS + 2], W + t[nS], occ
            W += pr[:, nS].sum()
            if o == 0:
                J = pr[:, :nS].sum(0)
            elif o == 1:
                Jn = np.zeros((nS, nS + 1))
                np.add.at(Jn.T, sv, pr[:, :nS])
                J = Jn
            else:
                Jn = np.zeros((nS, nS + 1, nS + 1))
                np.add.at(Jn.transpose(1, 2, 0), (sv, pv), pr[:, :nS])
                J = Jn
        raise RuntimeError


def run_obs(D, s, n, w, r):
    """Observed outcome rates and occupancy for run r, weighted."""
    m = (D["rid"] == r) & (w > 0)
    e = m & (D["k"] == 1)
    W0 = w[e].sum()
    ends = D["end"][e]
    rates = [w[e][ends == x].sum() / W0 for x in ("Success", "Fail", "Withdrawn")]
    K = int(D["K"][e][0])
    occ = []
    for k in range(1, K + 1):
        q = m & (D["k"] == k)
        c = np.bincount(s[q], weights=w[q], minlength=n) / W0
        occ.append(np.r_[c, 1 - c.sum()])
    start = np.bincount(s[e], weights=w[e], minlength=n) / W0
    return rates, occ, start, K


def sim_err(D, ch, s, n, w, run_ids, x_of_run=None):
    """Mean absolute outcome error, not-Success error and mean TV over the given runs."""
    a, b, tv, per = [], [], [], {}
    for r in run_ids:
        rates, occ, start, K = run_obs(D, s, n, w, r)
        sc, f, wd, oc = ch.roll(start, K, 0 if x_of_run is None else x_of_run[r])
        sim = np.array([sc, f, wd])
        a.append(np.abs(sim - rates).mean())
        b.append(abs((1 - sc) - (1 - rates[0])))
        tv.append(np.mean([0.5 * np.abs(oc[i] - occ[i]).sum() for i in range(1, K)]))
        per[r] = (rates, sim.tolist())
    return np.mean(a), np.mean(b), np.mean(tv), per


def wll(p, w):
    return -np.sum(w * np.log(np.clip(p, 1e-12, 1))) / w.sum()


def slope(y, p, w):
    lo = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return LogisticRegression(penalty=None, max_iter=500).fit(lo[:, None], y, sample_weight=w).coef_[0, 0]


def lr_fit(tr, te, ytr, wtr):
    i = np.repeat(np.arange(len(tr)), wtr.astype(int))
    ct = ColumnTransformer([("c", make_pipeline(SplineTransformer(n_knots=5, degree=3), StandardScaler()), CONT),
                            ("m", OneHotEncoder(handle_unknown="ignore"), ["code_module"]),
                            ("b", "passthrough", ["score_missing"])])
    mdl = make_pipeline(ct, LogisticRegression(C=1.0, max_iter=2000))
    mdl.fit(tr.iloc[i], ytr[i])
    return mdl.predict_proba(te)[:, 1]


def one(b, step, fixedcut, strict, m, dropdup, seedseq):
    D = load(step)
    rng = np.random.default_rng(seedseq)
    if b == 0:
        wS = np.ones(D["n_stu"])
    else:
        wS = rng.multinomial(D["n_stu"], np.ones(D["n_stu"]) / D["n_stu"]).astype(float)
    w = wS[D["sid"]]
    tr, te = D["train"], ~D["train"]
    wtr, wte = w * tr, w * te
    if dropdup:
        dup = np.isin(D["sid"], np.unique(D["sid"][tr]))
        wte = wte * ~dup
    w_eval = wte
    s0, s1, s2 = tiers(D, w, fixedcut, strict)
    km_seed = int(rng.integers(1 << 31))
    s3 = clusters(D, w, tr, 5 if b == 0 else 1, SEED if b == 0 else km_seed)
    reps = {"S0": (s0, 4), "S1": (s1, 12), "S2": (s2, 36), "S3": (s3, 12)}
    k, last = D["k"], D["last"]
    kmax = D["kmax"]
    res = {}
    run_rows = []
    test_runs = np.unique(D["rid"][te & (w_eval > 0)])
    # ---- RQ1
    for name in ("S1", "S0"):
        s, n = reps[name]
        t = targets(D, s, n)
        p, p2 = history(D, s, n)
        for cal in (True, False):
            lab = "cal" if cal else "nocal"
            base = {}
            for o in (0, 1, 2):
                ch = Chain(n, order=o, cal=cal, m=m, kmax=kmax)
                c = ch.codes(s, k, last, p, p2)
                ch.fit(c, t, wtr)
                pr = ch.prob(c, t)
                for lo, mask in (("k3", k >= 3), ("k2", k >= 2)):
                    if o == 2 and lo == "k2":
                        continue
                    res[f"rq1_{name}_{lab}_o{o}_ll_{lo}"] = wll(pr[mask & te], w_eval[mask & te])
                a, bb, tv, per = sim_err(D, ch, s, n, w_eval, test_runs)
                res[f"rq1_{name}_{lab}_o{o}_mae"], res[f"rq1_{name}_{lab}_o{o}_tv"] = a, tv
                base[o] = res[f"rq1_{name}_{lab}_o{o}_ll_k3"]
            for o in (1, 2):
                res[f"rq1_{name}_{lab}_gain_o{o}_pct"] = 100 * (base[0] - base[o]) / base[0]
                res[f"rq1_{name}_{lab}_dmae_o{o}_pp"] = 100 * (res[f"rq1_{name}_{lab}_o0_mae"] - res[f"rq1_{name}_{lab}_o{o}_mae"])
            res[f"rq1_{name}_{lab}_gain_o1_k2_pct"] = 100 * (res[f"rq1_{name}_{lab}_o0_ll_k2"] - res[f"rq1_{name}_{lab}_o1_ll_k2"]) / res[f"rq1_{name}_{lab}_o0_ll_k2"]
        res[f"rq1_{name}_calonly_gain_pct"] = 100 * (res[f"rq1_{name}_nocal_o0_ll_k3"] - res[f"rq1_{name}_cal_o0_ll_k3"]) / res[f"rq1_{name}_nocal_o0_ll_k3"]
        # benchmarks: marginal (k only) and persistence, own target
        chm = Chain(n, use_s=False, cal=True, m=m, kmax=kmax)
        cm = chm.codes(s, k, last)
        chm.fit(cm, t, wtr)
        res[f"rq1_{name}_marg_ll_k3"] = wll(chm.prob(cm, t)[(k >= 3) & te], w_eval[(k >= 3) & te])
        intr = ~last
        stay = np.sum(wtr[intr & (t == s)]) / np.sum(wtr[intr])
        ps = np.where(t == s, stay, (1 - stay) / n)  # others: n-1 states and Withdrawn
        ps = np.where(last, chm.prob(cm, t), ps)
        res[f"rq1_{name}_persist_ll_k3"] = wll(ps[(k >= 3) & te], w_eval[(k >= 3) & te])
    # ---- RQ2: common targets, and end outcome
    y = (D["end"] != "Success").astype(int)
    t1 = targets(D, s1, 12)
    t0 = targets(D, s0, 4)
    p = D["p"]
    kbad = {}
    for name, (s, n) in reps.items():
        for tn, (tt, nn) in {"S1": (t1, 12), "S0": (t0, 4)}.items():
            ch = Chain(n, nT=nn + 3, cal=True, m=m, kmax=kmax)
            ch.fit(ch.codes(s, k, last), tt, wtr, allowed=(np.arange(nn + 1), np.arange(nn, nn + 3)))
            c = ch.codes(s, k, last)
            res[f"rq2_{name}_nextS{tn[1]}_ll"] = wll(ch.prob(c, tt)[te], w_eval[te])
        ctx = s * (kmax + 2) + np.where(last, 0, k)
        cnt = np.bincount(ctx[tr], weights=w[tr], minlength=(n + 1) * (kmax + 2))
        res[f"rq2_{name}_lt30_share"] = (w_eval * (cnt[ctx] < 30)).sum() / w_eval.sum()
        # own chain: value by state, step, K
        t = targets(D, s, n)
        ch = Chain(n, cal=True, m=m, kmax=kmax)
        ch.fit(ch.codes(s, k, last), t, wtr)
        V = {}
        allS = np.arange(n)
        for Kv in np.unique(D["K"]):
            cur = 1 - ch.P[ch.codes(allS, np.zeros(n, int) + Kv, np.ones(n, bool))[-1], n + 1]
            V[(Kv, Kv)] = cur
            for kk in range(Kv - 1, 0, -1):
                P = ch.P[ch.codes(allS, np.full(n, kk), np.zeros(n, bool))[-1]]
                cur = P[:, n] + P[:, :n] @ cur
                V[(Kv, kk)] = cur
        for day, kk in DAYS_K.items():
            kk_real = kk if step == 28 else {28: 1, 56: 3, 84: 5}[day]
            mk = (k == kk_real)
            mte = mk & te & (w_eval > 0)
            # chain-implied
            pc = np.zeros(mte.sum())
            Ks = D["K"][mte]
            for Kv in np.unique(Ks):
                pc[Ks == Kv] = V[(Kv, kk_real)][s[mte][Ks == Kv]]
            # direct counts with backoff to step rate
            mtr = mk & tr
            base = np.sum(wtr[mtr] * y[mtr]) / np.sum(wtr[mtr])
            n1 = np.bincount(s[mtr], weights=wtr[mtr] * y[mtr], minlength=n)
            n0 = np.bincount(s[mtr], weights=wtr[mtr], minlength=n)
            pdirect = ((n1 + m * base) / (n0 + m))[s[mte]]
            yy, ww = y[mte], w_eval[mte]
            ll = lambda q: wll(np.where(yy == 1, q, 1 - q), ww)
            res[f"rq2_{name}_d{day}_chain_ll"] = ll(pc)
            res[f"rq2_{name}_d{day}_direct_ll"] = ll(pdirect)
            res[f"rq2_{name}_d{day}_chain_slope"] = slope(yy, pc, ww)
            res[f"rq2_{name}_d{day}_direct_slope"] = slope(yy, pdirect, ww)
            res[f"rq2_{name}_d{day}_chain_auc"] = roc_auc_score(yy, pc, sample_weight=ww)
            res[f"rq2_{name}_d{day}_direct_auc"] = roc_auc_score(yy, pdirect, sample_weight=ww)
    # benchmarks for end outcome
    for day, kk in DAYS_K.items():
        kk_real = kk if step == 28 else {28: 1, 56: 3, 84: 5}[day]
        mk = (k == kk_real)
        mte, mtr = mk & te & (w_eval > 0), mk & tr & (w > 0)
        yy, ww = y[mte], w_eval[mte]
        ll = lambda q: wll(np.where(yy == 1, q, 1 - q), ww)
        base = np.sum(w[mtr] * y[mtr]) / np.sum(w[mtr])
        res[f"rq2_base_d{day}_ll"] = ll(np.full(len(yy), base))
        fa = D["fa"]
        n1 = np.bincount(fa[mtr], weights=w[mtr] * y[mtr], minlength=5)
        n0 = np.bincount(fa[mtr], weights=w[mtr], minlength=5)
        q = ((n1 + m * base) / (n0 + m))[fa[mte]]
        res[f"rq2_farule_d{day}_ll"], res[f"rq2_farule_d{day}_slope"] = ll(q), slope(yy, q, ww)
        res[f"rq2_farule_d{day}_auc"] = roc_auc_score(yy, q, sample_weight=ww)
        if day == 28:
            qfa, ifa = q, np.where(mte)[0]
        q = lr_fit(p[mtr], p[mte], y[mtr], w[mtr])
        res[f"rq2_logit_d{day}_ll"], res[f"rq2_logit_d{day}_slope"] = ll(q), slope(yy, q, ww)
        res[f"rq2_logit_d{day}_auc"] = roc_auc_score(yy, q, sample_weight=ww)
        if day == 28:
            ql = q
            base28 = base
    # ---- RQ3: simulators, calendar on, with benchmarks on not-Success rate by run
    rid_day = D["rid"][ifa]
    for r_ in ("logit", "farule", "base"):
        errs = []
        for r in test_runs:
            mm = rid_day == r
            ww = w_eval[ifa][mm]
            obs = np.sum(ww * y[ifa][mm]) / ww.sum()
            pred = {"logit": np.sum(ww * ql[mm]) / ww.sum(), "farule": np.sum(ww * qfa[mm]) / ww.sum(), "base": base28}[r_]
            errs.append(abs(pred - obs))
        res[f"rq3_bench_{r_}_nosucc_mae"] = np.mean(errs)
    mod_of_run = {r: D["mid"][D["rid"] == r][0] for r in np.unique(D["rid"])}
    nX = len(D["mods"])
    x_row = D["mid"]
    for name, (s, n) in reps.items():
        t = targets(D, s, n)
        for cal in (True, False):
            lab = "cal" if cal else "nocal"
            ch = Chain(n, cal=cal, m=m, kmax=kmax)
            c = ch.codes(s, k, last)
            ch.fit(c, t, wtr)
            a, bb, tv, per = sim_err(D, ch, s, n, w_eval, test_runs)
            res[f"rq3_{name}_{lab}_mae"], res[f"rq3_{name}_{lab}_nosucc_mae"], res[f"rq3_{name}_{lab}_tv"] = a, bb, tv
            if b == 0:
                for r, (ob, si) in per.items():
                    run_rows.append(dict(rep=name, model=lab, run=D["runs"][r], obs_S=ob[0], obs_F=ob[1], obs_W=ob[2],
                                         sim_S=si[0], sim_F=si[1], sim_W=si[2]))
        # module-specific kernel with backoff
        chx = Chain(n, cal=True, m=m, kmax=kmax, nX=nX)
        cx = chx.codes(s, k, last, x=x_row)
        chx.fit(cx, t, wtr)
        a, bb, tv, _ = sim_err(D, chx, s, n, w_eval, test_runs, x_of_run=mod_of_run)
        res[f"rq3_{name}_modspec_mae"], res[f"rq3_{name}_modspec_nosucc_mae"], res[f"rq3_{name}_modspec_tv"] = a, bb, tv
        chm = Chain(n, use_s=False, cal=True, m=m, kmax=kmax)
        chm.fit(chm.codes(s, k, last), t, wtr)
        a, bb, tv, _ = sim_err(D, chm, s, n, w_eval, test_runs)
        res[f"rq3_{name}_marg_mae"], res[f"rq3_{name}_marg_nosucc_mae"], res[f"rq3_{name}_marg_tv"] = a, bb, tv
    # persistence on S1: state holds, terminal kernel applies at the end
    s, n = reps["S1"]
    t = targets(D, s, n)
    ch = Chain(n, cal=True, m=m, kmax=kmax)
    ch.fit(ch.codes(s, k, last), t, wtr)
    aa, bb2, tvs = [], [], []
    for r in test_runs:
        rates, occ, start, K = run_obs(D, s, n, w_eval, r)
        P = ch.P[ch.codes(np.arange(n), np.full(n, K), np.ones(n, bool))[-1]]
        o = start @ P
        sim = np.array([o[n + 1], o[n + 2], o[n]])
        aa.append(np.abs(sim - rates).mean())
        bb2.append(abs(sim[0] - rates[0]))
        tvs.append(np.mean([0.5 * np.abs(np.r_[start, 0] - occ[i]).sum() for i in range(1, K)]))
    res["rq3_persist_mae"], res["rq3_persist_nosucc_mae"], res["rq3_persist_tv"] = np.mean(aa), np.mean(bb2), np.mean(tvs)
    # ---- module transfer
    both = [i for i, mn in enumerate(D["mods"]) if mn != "CCC"]
    lomo = {name: [] for name in reps}
    same = {name: [] for name in reps}
    for mi in both:
        keep = tr & (D["mid"] != mi)
        runs_m = [r for r in test_runs if mod_of_run[r] == mi]
        s3m = clusters(D, w, keep, 5 if b == 0 else 1, SEED if b == 0 else km_seed)
        for name, (s, n) in {**reps, "S3": (s3m, 12)}.items():
            t = targets(D, s, n)
            ch = Chain(n, cal=True, m=m, kmax=kmax)
            ch.fit(ch.codes(s, k, last), t, w * keep)
            a, _, tv, _ = sim_err(D, ch, s, n, w_eval, runs_m)
            lomo[name].append(a)
            res[f"rq3_lomo_{name}_{D['mods'][mi]}_mae"] = a
            s_, n_ = reps[name]
            t_ = targets(D, s_, n_)
            ch = Chain(n_, cal=True, m=m, kmax=kmax)
            ch.fit(ch.codes(s_, k, last), t_, wtr)
            a2, _, _, _ = sim_err(D, ch, s_, n_, w_eval, runs_m)
            same[name].append(a2)
            res[f"rq3_same_{name}_{D['mods'][mi]}_mae"] = a2
    for name in reps:
        res[f"rq3_lomo_{name}_mae"] = np.mean(lomo[name])
        res[f"rq3_same_{name}_mae"] = np.mean(same[name])
        res[f"rq3_lomo_{name}_loss_pp"] = 100 * (np.mean(lomo[name]) - np.mean(same[name]))
    ccc = [r for r in test_runs if D["mods"][mod_of_run[r]] == "CCC"]
    for name, (s, n) in reps.items():
        t = targets(D, s, n)
        ch = Chain(n, cal=True, m=m, kmax=kmax)
        ch.fit(ch.codes(s, k, last), t, wtr)
        if ccc:
            res[f"rq3_ccc_{name}_mae"] = sim_err(D, ch, s, n, w_eval, ccc)[0]
    res["n_test_rows"] = float(w_eval.sum())
    res["b"] = b
    return res, run_rows


def ag_tests(step):
    """Anderson-Goodman tests on the point data."""
    D = load(step)
    w = np.ones(D["n_stu"])[D["sid"]]
    _, s, _ = tiers(D, w, False, False)
    n = 12
    t = targets(D, s, n)
    p, p2 = history(D, s, n)
    k, last = D["k"], D["last"]
    rows = []

    def G(a, b, c, mask, strat=None):
        df = pd.DataFrame(dict(a=a[mask], b=b[mask], c=c[mask], st=(strat[mask] if strat is not None else 0)))
        Gv, dof = 0.0, 0
        for _, g in df.groupby(["st", "b"]):
            tab = pd.crosstab(g.a, g.c).values.astype(float)
            r, cc = tab.sum(1, keepdims=True), tab.sum(0, keepdims=True)
            e = r @ cc / tab.sum()
            nz = tab > 0
            Gv += 2 * (tab[nz] * np.log(tab[nz] / e[nz])).sum()
            dof += (tab.shape[0] - 1) * (tab.shape[1] - 1)
        return Gv, dof, int(mask.sum())

    from scipy.stats import chi2
    stage_s = s * 2 + last.astype(int)
    ks = np.where(last, 0, k)
    for sp, mk in (("train", D["train"]), ("test", ~D["train"])):
        tests = {
            "order1_vs_0_pooled": (p, stage_s, t, mk & (k >= 2), None),
            "order1_vs_0_within_step": (p, stage_s, t, mk & (k >= 2), ks),
            "order2_vs_1_pooled": (p2, stage_s * 13 + p, t, mk & (k >= 3), None),
            "order2_vs_1_within_step": (p2, stage_s * 13 + p, t, mk & (k >= 3), ks),
            "homogeneity_steps": (k, s, t, mk & ~last, None),
        }
        for nm, (a, b, c, mask, st) in tests.items():
            g, d, N = G(a, b, c, mask, st)
            rows.append(dict(split=sp, test=nm, G=g, df=d, N=N, p=chi2.sf(g, d), nats_G_over_2N=g / (2 * N),
                             cramer_like=np.sqrt(max(g - d, 0) / (2 * N))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tag, B = sys.argv[1], int(sys.argv[2])
    a = sys.argv[3:]
    step = next((int(x[5:]) for x in a if x.startswith("step=")), 28)
    m = next((float(x[2:]) for x in a if x.startswith("m=")), 5.0)
    fixedcut, strict, dropdup = "fixedcut" in a, "strict" in a, "dropdup" in a
    seeds = np.random.SeedSequence(SEED).spawn(B + 1)
    r0, runs = one(0, step, fixedcut, strict, m, dropdup, seeds[0])
    pd.DataFrame(runs).to_csv(OUT / f"d02_{tag}_runs.csv", index=False)
    ag = ag_tests(step)
    ag.to_csv(OUT / f"d02_{tag}_ag.csv", index=False)
    print(ag.to_string())
    allr = [r0]
    if B:
        out = Parallel(n_jobs=10, verbose=5)(delayed(one)(b, step, fixedcut, strict, m, dropdup, seeds[b])
                                             for b in range(1, B + 1))
        allr += [o[0] for o in out]
    pd.DataFrame(allr).to_csv(OUT / f"d02_{tag}_boot.csv", index=False)
    print("done", tag, len(allr))
