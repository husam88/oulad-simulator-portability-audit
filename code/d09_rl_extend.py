"""Helpers for the known-truth policy experiments (Section IV-E), used by d10 and h02."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
import d06_rl as r

from paths import RESULTS as OUT
pd.set_option("display.width", 200, "display.max_rows", 200)


def improve(W, rep, A0, sweeps=60):
    """Repeated backward improvement over (state, step). Returns best table and its value."""
    obs, nO = W.obs[rep], W.nobs[rep]
    n, npv = W.n, W.np
    A = A0.copy()
    best, bestA = -np.inf, A.copy()
    for _ in range(sweeps):
        v = W.evaluate(r.table_act(W, rep, A))[0]
        if v > best + 1e-12:
            best, bestA = v, A.copy()
        Num = np.zeros((nO, 10, 3))
        for K in W.Ks:
            # forward occupancy under A
            Js, J = {}, np.zeros((n, npv))
            J[:, -1] = W.start[K]
            for k_ in range(1, K + 1):
                Js[k_] = J
                if k_ < K:
                    a = A[obs, k_]
                    T = np.take_along_axis(W.Ta[k_], a[..., None, None], 2).squeeze(2)
                    M = J[..., None] * T
                    Jn = np.zeros((n, npv))
                    if npv > 1:
                        Jn[:, :n] = M[..., :n].sum(1).T
                    else:
                        Jn[:, 0] = M[..., :n].sum((0, 1))
                    J = Jn
            # backward values under A
            Qk = W.Ta[0] @ W.R - W.cost
            vv = np.take_along_axis(Qk, A[obs, 0][..., None], 2).squeeze(2)
            np.add.at(Num, (obs.ravel(), 0), (W.pK[K] * Js[K][..., None] * Qk).reshape(-1, 3))
            for k_ in range(K - 1, 0, -1):
                cont = np.zeros((n, npv, 3))
                for s_ in range(n):
                    nv = vv[:, s_] if npv > 1 else vv[:, 0]
                    cont[s_] = W.Ta[k_][s_][..., :n] @ nv + W.Ta[k_][s_][..., n:] @ W.R[n:]
                Qk = cont - W.cost
                vv = np.take_along_axis(Qk, A[obs, k_][..., None], 2).squeeze(2)
                np.add.at(Num, (obs.ravel(), k_), (W.pK[K] * Js[k_][..., None] * Qk).reshape(-1, 3))
        Anew = Num.argmax(-1)
        if (Anew == A).all():
            break
        A = Anew
    return bestA, best


def limit(en, cn, rep):
    C = r.base()
    W = r.World("S1prev", C["D"]["train"].astype(float), r.EFFECTS[en], r.COSTS[cn])
    vO, pol = W.solve()
    obs, nO = W.obs[rep], W.nobs[rep]
    maj = np.zeros((nO, 10, 3))
    for K in W.Ks:
        J = np.zeros((W.n, W.np)); J[:, -1] = W.start[K]
        for k_ in range(1, K + 1):
            kc = 0 if k_ == K else k_
            np.add.at(maj, (obs.ravel(), kc, pol[(K, k_)].ravel()), (W.pK[K] * J).ravel())
            if k_ < K:
                T = np.take_along_axis(W.Ta[k_], pol[(K, k_)][..., None, None], 2).squeeze(2)
                M = J[..., None] * T
                Jn = np.zeros((W.n, W.np))
                Jn[:, :W.n] = M[..., :W.n].sum(1).T
                J = Jn
    res = [improve(W, rep, np.zeros((nO, 10), int)), improve(W, rep, maj.argmax(-1))]
    A, v = max(res, key=lambda x: x[1])
    va, sh, it = W.evaluate(r.table_act(W, rep, A))
    wa, pa = W.occupancy_agree(pol, r.table_act(W, rep, A))
    return dict(effect=en, cost=cn, rep=rep, oracle=vO, value=v, limit_regret=vO - v, share_action=sh,
                share_intensive=it, agree_visit=wa, agree_plain=pa)


def aaa(rep, seed):
    C = r.base()
    D = C["D"]
    e, c = r.EFFECTS["e5_10"], r.COSTS["mid"]
    mi = list(D["mods"]).index("AAA")
    Wa = r.World("S1prev", (D["train"] & (D["mid"] != mi)).astype(float), e, c)
    Wb = r.World("S1prev", ((~D["train"]) & (D["mid"] == mi)).astype(float), e, c)
    vO, _ = Wb.solve()
    A = r.qlearn(Wa, rep, seed + mi * 10, r.EPIS // 2)
    v, sh, _ = Wb.evaluate(r.table_act(Wb, rep, A))
    return dict(kind="module_out", heldout="AAA", rep=rep, seed=seed, oracle=vO, value=v, regret=vO - v, share_action=sh)


if __name__ == "__main__":
    lim = Parallel(n_jobs=12)(delayed(limit)(en, cn, rp) for en in r.EFFECTS for cn in r.COSTS for rp in ("S0", "S1", "S2"))
    lim = pd.DataFrame(lim)
    lim.to_csv(OUT / "d09_limits.csv", index=False)
    print(lim.round(4).to_string(index=False), flush=True)
    pd.DataFrame(Parallel(n_jobs=12)(delayed(aaa)(rp, 2026 + s) for rp in ("S0", "S1", "S2") for s in range(10))).to_csv(OUT / "d09_aaa.csv", index=False)
    jobs = [("S1prev", en, cn, -1.0, rp, 2026 + s, r.EPIS * 10, "grid2M") for en in r.EFFECTS for cn in r.COSTS
            for rp in ("S0", "S1", "S2") for s in range(10)]
    jobs += [("S1prev", en, "mid", -1.0, rp, 2026 + s, r.EPIS * 100, "conv20M") for en in ("placebo", "e5_10")
             for rp in ("S1", "S2") for s in range(3)]
    res = Parallel(n_jobs=12, verbose=5)(delayed(r.one_run)(*j) for j in jobs)
    x = pd.DataFrame(res)
    x.to_csv(OUT / "d09_runs.csv", index=False)
    print("done")
