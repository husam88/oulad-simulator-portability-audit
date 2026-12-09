"""Best-found tables fitted on one world and valued on another (Section IV-E), used by h02."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
import d06_rl as r
import d09_rl_extend as x

from paths import RESULTS as OUT
E, C_ = r.EFFECTS["e5_10"], r.COSTS["mid"]


def best_table(W, rep):
    """Better of the two d09 starts: no action, and the oracle's majority action."""
    _, pol = W.solve()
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
    return max([x.improve(W, rep, np.zeros((nO, 10), int)), x.improve(W, rep, maj.argmax(-1))], key=lambda t: t[1])[0]


def pair(name, src, tgt):
    Wa, Wb = r.World("S1prev", src.astype(float), E, C_), r.World("S1prev", tgt.astype(float), E, C_)
    vO, _ = Wb.solve()
    rows = []
    for rep in ("S0", "S1", "S2"):
        A = best_table(Wa, rep)
        v, sh, _ = Wb.evaluate(r.table_act(Wb, rep, A))
        vt, _, _ = Wb.evaluate(r.table_act(Wb, rep, best_table(Wb, rep)))
        rows.append(dict(pair=name, policy=f"exact_{rep}", oracle=vO, value=v, regret=vO - v, regret_own_limit=vO - vt, share_action=sh))
    for nm, f in r.rules(Wb).items():
        v, sh, _ = Wb.evaluate(f)
        rows.append(dict(pair=name, policy=nm, oracle=vO, value=v, regret=vO - v, regret_own_limit=np.nan, share_action=sh))
    return rows


def q2m(rep, seed):
    D = r.base()["D"]
    W13, W14 = r.World("S1prev", D["train"].astype(float), E, C_), r.World("S1prev", (~D["train"]).astype(float), E, C_)
    vO, _ = W14.solve()
    v, sh, _ = W14.evaluate(r.table_act(W14, rep, r.qlearn(W13, rep, seed, r.EPIS * 10)))
    return dict(rep=rep, seed=seed, oracle=vO, value=v, regret=vO - v, share_action=sh)


if __name__ == "__main__":
    D = r.base()["D"]
    jobs = [("2013to2014", D["train"], ~D["train"])]
    for mi, mn in enumerate(D["mods"]):
        if mn != "CCC":
            jobs.append((mn, D["train"] & (D["mid"] != mi), (~D["train"]) & (D["mid"] == mi)))
    res = Parallel(n_jobs=7)(delayed(pair)(*j) for j in jobs)
    t = pd.DataFrame([y for z in res for y in z])
    t.to_csv(OUT / "d10_transfer.csv", index=False)
    print(t.pivot(index="pair", columns="policy", values="regret").round(4).to_string(), flush=True)
    print(t[t.policy.str.startswith("exact")].pivot(index="pair", columns="policy", values="regret_own_limit").round(4).to_string(), flush=True)
    print(t[t.policy == "none"][["pair", "oracle", "value"]].round(4).to_string(index=False), flush=True)
    q = pd.DataFrame(Parallel(n_jobs=12)(delayed(q2m)(rp, 2026 + s) for rp in ("S0", "S1", "S2") for s in range(10)))
    q.to_csv(OUT / "d10_q2M.csv", index=False)
    print(q.groupby("rep")[["oracle", "value", "regret", "share_action"]].agg(["mean", "std"]).round(4).to_string())
