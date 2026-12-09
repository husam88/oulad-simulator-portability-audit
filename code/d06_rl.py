"""Known-truth worlds, assumed action effects and policy search (Section IV-E), used by h02 and k02.
Effects are assumed and show how the method behaves, not what advising achieves.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
import d02_rq123 as q

from paths import RESULTS as OUT
EFFECTS = {"placebo": (0.0, 0.0), "e2_5": (0.02, 0.05), "e5_10": (0.05, 0.10)}
COSTS = {"low": (0.005, 0.02), "mid": (0.01, 0.05), "high": (0.02, 0.10)}
EPIS, BATCH, SEEDS = 200_000, 128, 10
_C = {}


def base():
    if not _C:
        D = q.load(28)
        w = np.ones(D["n_stu"])[D["sid"]]
        s0, s1, s2 = q.tiers(D, w, False, False)
        _C.update(D=D, w=w, s1=s1, s2=s2)
    return _C


class World:
    """kind 'S1prev': context (s, prev S1). kind 'S2': context (S2 state). kmax 9; terminal kc = 0."""

    def __init__(self, kind, mask, effect, cost, rF=-1.0):
        C = base()
        D = C["D"]
        k, last = D["k"], D["last"]
        self.kind, self.cost, self.rF = kind, np.array((0.0,) + cost), rF
        s = C["s1"] if kind == "S1prev" else C["s2"]
        n = 12 if kind == "S1prev" else 36
        self.n, self.np = n, (13 if kind == "S1prev" else 1)
        p, p2 = q.history(D, s, n)
        ch = q.Chain(n, order=1 if kind == "S1prev" else 0, cal=True, m=5.0, kmax=D["kmax"])
        wt = C["w"] * mask
        ch.fit(ch.codes(s, k, last, p, p2), q.targets(D, s, n), wt)
        self.ch = ch
        self.kmax = D["kmax"]
        S, P = np.meshgrid(np.arange(n), np.arange(self.np), indexing="ij")
        S, P = S.ravel(), P.ravel()
        self.Ta = np.zeros((10, n, self.np, 3, n + 3))  # kc, s, p, a, target
        tier_step = 3 if n == 12 else 9
        tier = (np.arange(n) // tier_step)
        for kc in range(10):
            stage = np.full(len(S), kc == 0)
            pr = ch.P[ch.codes(S, np.full(len(S), kc), stage, P if self.np > 1 else None)[-1]]
            pr = pr.reshape(n, self.np, n + 3)
            sh = np.zeros_like(pr)
            if kc == 0:
                sh[..., n + 1] = pr[..., n + 1] + pr[..., n + 2]
                sh[..., n + 2] = pr[..., n]
            else:
                for t in range(n):
                    tgt = t + tier_step if tier[t] in (1, 2) else t
                    sh[..., tgt] += pr[..., t]
                for s_ in range(n):
                    sh[s_, :, s_] += pr[s_, :, n]
            self.Ta[kc, ..., 0, :] = pr
            for a, e in enumerate(effect):
                self.Ta[kc, ..., a + 1, :] = (1 - e) * pr + e * sh
        self.Ks = np.unique(D["K"])
        f = (k == 1) & (mask > 0)
        self.start = {K: np.bincount(s[f & (D["K"] == K)], weights=C["w"][f & (D["K"] == K)], minlength=n) for K in self.Ks}
        tot = sum(v.sum() for v in self.start.values())
        self.Ks = np.array([K for K in self.Ks if self.start[K].sum() > 0])
        self.pK = {K: self.start[K].sum() / tot for K in self.Ks}
        self.start = {K: self.start[K] / self.start[K].sum() for K in self.Ks}
        self.R = np.zeros(n + 3)
        self.R[n], self.R[n + 1], self.R[n + 2] = -1.0, 1.0, rF
        if kind == "S1prev":
            self.s1_of, self.s0_of = np.arange(n), np.arange(n) // 3
        else:
            self.s1_of, self.s0_of = np.arange(n) // 3, np.arange(n) // 9
        self.obs_tables()

    def obs_tables(self):
        n, npv = self.n, self.np
        self.obs = {}
        S = np.arange(n)[:, None].repeat(npv, 1)
        self.obs["S0"] = self.s0_of[S]
        self.obs["S1"] = self.s1_of[S]
        if self.kind == "S2":
            self.obs["S2"] = S.copy()
        else:
            P = np.arange(npv)[None, :].repeat(n, 0)
            a, e = S // 3, S % 3
            pa, pe = np.minimum(P, 11) // 3, np.minimum(P, 11) % 3
            da = np.where((a > 0) & (pa > 0), a - pa, 0)
            tr = np.where(P == 12, 0, np.sign(da + e - pe)).astype(int) + 1
            self.obs["S2"] = S * 3 + tr
        self.nobs = {"S0": 4, "S1": 12, "S2": 36}

    def next_p(self, s):
        return s if self.np > 1 else np.zeros_like(s)

    def solve(self):
        """Backward induction on the true context. Returns value and policy by K and k."""
        n, npv = self.n, self.np
        pol, val = {}, 0.0
        V = {}
        for K in self.Ks:
            Q = self.Ta[0] @ self.R - self.cost
            v = Q.max(-1)
            pol[(K, K)] = Q.argmax(-1)
            for k_ in range(K - 1, 0, -1):
                T = self.Ta[k_]
                Vn = v[:, :] if npv == 1 else v
                cont = np.zeros((n, npv, 3))
                for s_ in range(n):
                    nv = Vn[:, s_] if npv > 1 else Vn[:, 0]
                    cont[s_] = T[s_][..., :n] @ nv + T[s_][..., n:] @ self.R[n:]
                Q = cont - self.cost
                v = Q.max(-1)
                pol[(K, k_)] = Q.argmax(-1)
            V[K] = v[:, -1 if npv > 1 else 0]
            val += self.pK[K] * (self.start[K] @ V[K])
        return val, pol

    def evaluate(self, act):
        """act(K, k) gives an (n, np) action table. Returns value, share of steps with action, intensive share."""
        n, npv = self.n, self.np
        val, acts, inten, steps = 0.0, 0.0, 0.0, 0.0
        for K in self.Ks:
            J = np.zeros((n, npv))
            J[:, -1] = self.start[K]
            v_k = 0.0
            for k_ in range(1, K + 1):
                A = act(K, k_)
                steps += self.pK[K] * J.sum()
                acts += self.pK[K] * J[A > 0].sum()
                inten += self.pK[K] * J[A == 2].sum()
                v_k -= (J * self.cost[A]).sum()
                kc = 0 if k_ == K else k_
                T = np.take_along_axis(self.Ta[kc], A[..., None, None], 2).squeeze(2)
                M = J[..., None] * T
                v_k += (M[..., n:] @ self.R[n:]).sum()
                if k_ < K:
                    Jn = np.zeros((n, npv))
                    if npv > 1:
                        Jn[:, :n] = M[..., :n].sum(1).T
                    else:
                        Jn[:, 0] = M[..., :n].sum((0, 1))
                    J = Jn
            val += self.pK[K] * v_k
        return val, acts / steps, inten / steps

    def occupancy_agree(self, polO, act):
        """Agreement with the oracle: visit-weighted (oracle visits) and plain over contexts and steps."""
        n, npv = self.n, self.np
        wa, wt, pa, pt = 0.0, 0.0, 0.0, 0.0
        for K in self.Ks:
            J = np.zeros((n, npv))
            J[:, -1] = self.start[K]
            for k_ in range(1, K + 1):
                A, O = act(K, k_), polO[(K, k_)]
                wa += self.pK[K] * J[A == O].sum()
                wt += self.pK[K] * J.sum()
                pa += (A == O).sum(); pt += A.size
                if k_ < K:
                    T = np.take_along_axis(self.Ta[k_], O[..., None, None], 2).squeeze(2)
                    M = J[..., None] * T
                    Jn = np.zeros((n, npv))
                    if npv > 1:
                        Jn[:, :n] = M[..., :n].sum(1).T
                    else:
                        Jn[:, 0] = M[..., :n].sum((0, 1))
                    J = Jn
        return wa / wt, pa / pt


def qlearn(W, rep, seed, episodes):
    rng = np.random.default_rng(seed)
    obs, nO = W.obs[rep], W.nobs[rep]
    n = W.n
    Q = np.zeros((nO, 10, 3))
    N = np.zeros_like(Q)
    cum = W.Ta.cumsum(-1)
    Ks = np.array(W.Ks)
    pK = np.array([W.pK[K] for K in Ks])
    nb = episodes // BATCH
    for b in range(nb):
        eps = max(0.05, 1 - (b / nb) / 0.8 * 0.95)
        K = rng.choice(Ks, BATCH, p=pK)
        s = np.concatenate([rng.choice(n, (K == x).sum(), p=W.start[x]) for x in Ks])
        K = np.concatenate([np.full((K == x).sum(), x) for x in Ks])
        p = np.full(BATCH, W.np - 1)
        k_ = 1
        while len(s):
            last = K == k_
            kc = np.where(last, 0, k_)
            o = obs[s, p]
            a = Q[o, kc].argmax(1)
            ex = rng.random(len(s)) < eps
            a[ex] = rng.integers(0, 3, ex.sum())
            u = rng.random(len(s))[:, None]
            nx = (u > cum[kc, s, p, a]).sum(1)
            r = -W.cost[a]
            done = nx >= n
            tgt = r + W.R[np.minimum(nx, n + 2)] * done
            if (~done).any():
                sc, pc = nx[~done], W.next_p(s[~done])
                kn = np.where(K[~done] == k_ + 1, 0, k_ + 1)
                tgt[~done] += Q[obs[sc, pc], kn].max(1)
            fl = np.ravel_multi_index((o, kc, a), Q.shape)
            m = np.bincount(fl, minlength=Q.size).reshape(Q.shape)
            sm = np.bincount(fl, weights=tgt, minlength=Q.size).reshape(Q.shape)
            h = m > 0
            N[h] += m[h]
            al = np.minimum(1.0, m[h] * N[h] ** -0.6)
            Q[h] += al * (sm[h] / m[h] - Q[h])
            keep = ~done
            s, K, p = nx[keep], K[keep], W.next_p(s[keep])
            k_ += 1
    return Q.argmax(-1)


def table_act(W, rep, A):
    obs = W.obs[rep]
    return lambda K, k_: A[obs, 0 if K == k_ else k_]


def rules(W):
    n = W.nobs["S1"]
    tier = np.arange(12) // 3
    eng = np.arange(12) % 3
    tr = np.where(tier == 1, 2, np.where(tier == 2, 1, 0))
    s1r = np.where((tier == 1) | ((tier == 2) & (eng == 0)), 2, np.where((tier == 2) | ((tier == 3) & (eng == 0)), 1, 0))
    out = {"none": lambda K, k_: np.zeros((W.n, W.np), int),
           "tier": lambda K, k_: tr[W.obs["S1"]], "S1rule": lambda K, k_: s1r[W.obs["S1"]]}
    # top 20% by no-action risk (S1 chain, no-action world), per step
    n_ = W.n
    Vns = {}
    for K in W.Ks:
        v = 1 - W.Ta[0, ..., 0, n_ + 1]
        Vns[(K, K)] = v
        for k_ in range(K - 1, 0, -1):
            T = W.Ta[k_, ..., 0, :]
            c = np.zeros((n_, W.np))
            for s_ in range(n_):
                nv = v[:, s_] if W.np > 1 else v[:, 0]
                c[s_] = T[s_][..., :n_] @ nv + T[s_][..., n_]
            v = c
            Vns[(K, k_)] = v
    Occ = {}
    for K in W.Ks:
        J = np.zeros((n_, W.np))
        J[:, -1] = W.start[K]
        for k_ in range(1, K + 1):
            Occ[(K, k_)] = J
            if k_ < K:
                T = W.Ta[k_, ..., 0, :]
                M = J[..., None] * T
                Jn = np.zeros((n_, W.np))
                if W.np > 1:
                    Jn[:, :n_] = M[..., :n_].sum(1).T
                else:
                    Jn[:, 0] = M[..., :n_].sum((0, 1))
                J = Jn
    def top(a):
        def f(K, k_):
            J, v = Occ[(K, k_)], Vns[(K, k_)]
            o1 = W.obs["S1"]
            risk = np.bincount(o1.ravel(), weights=(J * v).ravel(), minlength=12)
            mass = np.bincount(o1.ravel(), weights=J.ravel(), minlength=12)
            r_ = np.where(mass > 0, risk / np.maximum(mass, 1e-12), -1)
            order = np.argsort(-r_)
            cum = np.cumsum(mass[order]) / mass.sum()
            pick = order[: int(np.searchsorted(cum, 0.2)) + 1]
            A1 = np.zeros(12, int)
            A1[pick] = a
            return A1[o1]
        return f
    out["top20_light"], out["top20_intensive"] = top(1), top(2)
    return out


def one_run(kind, ename, cname, rF, rep, seed, episodes, tag):
    C = base()
    W = World(kind, C["D"]["train"].astype(float), EFFECTS[ename], COSTS[cname], rF)
    vO, polO = W.solve()
    A = qlearn(W, rep, seed, episodes)
    act = table_act(W, rep, A)
    v, sh, it = W.evaluate(act)
    w_ag, p_ag = W.occupancy_agree(polO, act)
    return dict(tag=tag, world=kind, effect=ename, cost=cname, rF=rF, rep=rep, seed=seed, episodes=episodes,
                oracle=vO, value=v, regret=vO - v, share_action=sh, share_intensive=it,
                agree_visit=w_ag, agree_plain=p_ag)


def rule_rows(kind, ename, cname, rF, tag):
    C = base()
    W = World(kind, C["D"]["train"].astype(float), EFFECTS[ename], COSTS[cname], rF)
    vO, polO = W.solve()
    oact = lambda K, k_: polO[(K, k_)]
    vv, sh, it = W.evaluate(oact)
    rows = [dict(tag=tag, world=kind, effect=ename, cost=cname, rF=rF, rule="oracle", value=vv, regret=vO - vv,
                 share_action=sh, share_intensive=it, agree_visit=1.0, agree_plain=1.0)]
    for nm, f in rules(W).items():
        v, sh, it = W.evaluate(f)
        wa, pa = W.occupancy_agree(polO, f)
        rows.append(dict(tag=tag, world=kind, effect=ename, cost=cname, rF=rF, rule=nm, value=v, regret=vO - v,
                         share_action=sh, share_intensive=it, agree_visit=wa, agree_plain=pa))
    return rows


def transfer_run(rep, seed):
    C = base()
    D = C["D"]
    e, c = EFFECTS["e5_10"], COSTS["mid"]
    tr = D["train"].astype(float)
    W13 = World("S1prev", tr, e, c)
    W14 = World("S1prev", (~D["train"]).astype(float), e, c)
    vO14, polO14 = W14.solve()
    A = qlearn(W13, rep, seed, EPIS)
    v, sh, it = W14.evaluate(table_act(W14, rep, A))
    A14 = qlearn(W14, rep, seed + 1000, EPIS)
    v14, _, _ = W14.evaluate(table_act(W14, rep, A14))
    same = (A[W14.obs[rep][:, -1] if False else np.arange(A.shape[0])] == A14).mean()
    rows = [dict(kind="2013to2014", heldout="2014", rep=rep, seed=seed, oracle=vO14, value=v, regret=vO14 - v,
                 regret_own=vO14 - v14, share_action=sh, same_action_tables=same)]
    for mi, mn in enumerate(D["mods"]):
        if mn == "CCC":
            continue
        tr_m = (D["train"] & (D["mid"] != mi)).astype(float)
        te_m = ((~D["train"]) & (D["mid"] == mi)).astype(float)
        Wa = World("S1prev", tr_m, e, c)
        Wb = World("S1prev", te_m, e, c)
        vO, _ = Wb.solve()
        Am = qlearn(Wa, rep, seed + mi * 10, EPIS // 2)
        vm, shm, _ = Wb.evaluate(table_act(Wb, rep, Am))
        rows.append(dict(kind="module_out", heldout=mn, rep=rep, seed=seed, oracle=vO, value=vm, regret=vO - vm,
                         regret_own=np.nan, share_action=shm, same_action_tables=np.nan))
    return rows


def world_boot(b, seed):
    C = base()
    D = C["D"]
    rng = np.random.default_rng(seed)
    wS = rng.multinomial(D["n_stu"], np.ones(D["n_stu"]) / D["n_stu"]).astype(float)
    C["w_saved"] = C["w"]
    C["w"] = wS[D["sid"]]
    rows = []
    for en in EFFECTS:
        rows += rule_rows("S1prev", en, "mid", -1.0, f"boot{b}")
    C["w"] = C["w_saved"]
    return rows


if __name__ == "__main__":
    jobs = []
    for en in EFFECTS:
        for cn in COSTS:
            for rep in ("S0", "S1", "S2"):
                for sd in range(SEEDS):
                    jobs.append(("S1prev", en, cn, -1.0, rep, 2026 + sd, EPIS, "grid"))
    for en in ("placebo", "e5_10"):
        for rep in ("S0", "S1", "S2"):
            for sd in range(SEEDS):
                jobs.append(("S1prev", en, "mid", -1.0, rep, 2026 + sd, EPIS * 10, "converged"))
    for en in EFFECTS:
        for rep in ("S0", "S1", "S2"):
            for sd in range(SEEDS):
                jobs.append(("S2", en, "mid", -1.0, rep, 2026 + sd, EPIS, "planworld"))
    for rep in ("S0", "S1", "S2"):
        for sd in range(SEEDS):
            jobs.append(("S1prev", "e5_10", "mid", -0.5, rep, 2026 + sd, EPIS, "rewardF"))
    print("jobs", len(jobs), flush=True)
    res = Parallel(n_jobs=12, verbose=5)(delayed(one_run)(*j) for j in jobs)
    pd.DataFrame(res).to_csv(OUT / "d06_runs.csv", index=False)
    rr = []
    for en in EFFECTS:
        for cn in COSTS:
            rr += rule_rows("S1prev", en, cn, -1.0, "grid")
        rr += rule_rows("S2", en, "mid", -1.0, "planworld")
    rr += rule_rows("S1prev", "e5_10", "mid", -0.5, "rewardF")
    pd.DataFrame(rr).to_csv(OUT / "d06_rules.csv", index=False)
    tr = Parallel(n_jobs=12)(delayed(transfer_run)(rep, 2026 + sd) for rep in ("S0", "S1", "S2") for sd in range(SEEDS))
    pd.DataFrame([x for t in tr for x in t]).to_csv(OUT / "d06_transfer.csv", index=False)
    ss = np.random.SeedSequence(2026).spawn(100)
    wb = Parallel(n_jobs=12)(delayed(world_boot)(b, ss[b]) for b in range(100))
    pd.DataFrame([x for t in wb for x in t]).to_csv(OUT / "d06_world_boot.csv", index=False)
    print("done")
