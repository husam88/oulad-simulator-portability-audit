"""False-positive rate and power of the specified test (Section IV-C). Uses 2014 state counts and 2013 outcomes only;
2014 outcomes are never used. Writes results/p01b_power.out and results/p01b_power.csv.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from paths import RESULTS as HERE
from p02_cross_presentation import M5, design, fit_add, pair, stat

DRAWS = 2000
ROWS = ((0, 0), (0, 2), (2, 2), (3, 2), (4, 2), (5, 2))


def job(gJ, gB, base, ts, tp, seed):
    """gJ, gB: all cells with counts. Shared and specific SD are in points, on the probability scale."""
    rng = np.random.default_rng(seed)
    XJ, XB = design(gJ), design(gB)
    nJ, nB = gJ.n.values.astype(float), gB.n.values.astype(float)
    P = pair(gJ, gB)
    bJ, bB = gJ.s.map(base).fillna(.5).clip(.03, .97).values, gB.s.map(base).fillna(.5).clip(.03, .97).values
    keys = sorted(set(zip(gJ.s, gJ["mod"])) | set(zip(gB.s, gB["mod"])))
    pos_key = {x: i for i, x in enumerate(keys)}
    iJ = np.array([pos_key[x] for x in zip(gJ.s, gJ["mod"])])
    iB = np.array([pos_key[x] for x in zip(gB.s, gB["mod"])])
    mi = {m: i for i, m in enumerate(M5)}
    mJ, mB = gJ["mod"].map(mi).values, gB["mod"].map(mi).values
    res, bad = np.zeros((DRAWS, 2)), 0
    for d in range(DRAWS):
        u = rng.normal(0, .5, 5)
        sh = rng.normal(0, ts / 100, len(keys))
        pJ = 1 / (1 + (1 - bJ) / bJ * np.exp(-u[mJ])) + sh[iJ] + rng.normal(0, tp / 100, len(bJ))
        pB = 1 / (1 + (1 - bB) / bB * np.exp(-u[mB])) + sh[iB] + rng.normal(0, tp / 100, len(bB))
        yJ, yB = rng.binomial(nJ.astype(int), np.clip(pJ, .01, .99)).astype(float), rng.binomial(nB.astype(int), np.clip(pB, .01, .99)).astype(float)
        fJ, cJ, _ = fit_add(yJ, nJ, XJ)
        fB, cB, _ = fit_add(yB, nB, XB)
        bad += (not cJ) + (not cB)
        res[d, 0], res[d, 1], _ = stat(yJ / nJ - fJ, yB / nB - fB, P)
    return ts, tp, res, bad, len(P["iJ"]), np.median(nJ[P["iJ"]]), np.median(nB[P["iB"]])


if __name__ == "__main__":
    import d02_rq123 as q
    D = q.load(28)
    _, S1, _ = q.tiers(D, np.ones(D["n_stu"])[D["sid"]], False, False)
    k, tr, rid = D["k"], D["train"], D["rid"]
    runs = np.array(D["runs"])
    mods = np.array([r[:3] for r in runs])[rid]
    pres = np.array([r[-1] for r in runs])[rid]
    E13 = (D["end"][tr] == "Success").astype(float)
    jobs, rows = [], []
    for k0 in (4, 3, 5):
        t = tr & (k == k0)
        base = pd.Series(E13[k[tr] == k0]).groupby(S1[t]).mean()
        gs = {}
        for pr in "JB":
            m = (~tr) & (k == k0) & np.isin(mods, M5) & (pres == pr)
            gs[pr] = pd.DataFrame(dict(s=S1[m], mod=mods[m])).groupby(["s", "mod"]).size().rename("n").reset_index()
        for i, (ts, tp) in enumerate(ROWS):
            jobs.append((k0, gs["J"], gs["B"], base, ts, tp, [2026, k0, i]))
    done = Parallel(n_jobs=9)(delayed(job)(*j[1:]) for j in jobs)
    with open(HERE / "p01b_power.out", "w", encoding="utf-8") as f:
        for k0 in (4, 3, 5):
            sub = [(j, x) for j, x in zip(jobs, done) if j[0] == k0]
            c95 = np.quantile(next(x for j, x in sub if x[0] == 0 and x[1] == 0)[2][:, 0], .95)
            x0 = sub[0][1]
            print(f"day {28 * k0}: kept cells {x0[4]}, median n J {x0[5]:.0f}, B {x0[6]:.0f}, null 95th percentile of r {c95:.3f}", file=f)
            for j, (ts, tp, res, bad, *_) in sub:
                r_, pos = res[:, 0], res[:, 1]
                rep = (r_ >= .30) & (r_ >= c95) & (pos >= 4)
                no = r_ <= .10
                row = dict(day=28 * k0, shared=ts, specific=tp, median_r=np.median(r_), p_le_05=np.mean(r_ >= c95), replicated=rep.mean(), not_replicated=no.mean(), inconclusive=1 - rep.mean() - no.mean(), non_converged=bad)
                row["mcse"] = np.sqrt(row["replicated"] * (1 - row["replicated"]) / DRAWS)
                rows.append(row)
                print("  " + "  ".join(f"{a} {b:.3f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items() if a != "day"), file=f)
    pd.DataFrame(rows).to_csv(HERE / "p01b_power.csv", index=False)
    print(open(HERE / "p01b_power.out", encoding="utf-8").read())
