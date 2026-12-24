"""Regret of the pooled 2013 policy on each course against a sampling null (Table S12), equal effects, large effect.
Null: the same fixed policy is valued in worlds fitted to random 2014 enrollments with the size and length of each course.
Writes results/k10_regret_null.csv, results/k10_null_draws.csv and results/k10_report.txt. Values are in points of Success."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from paths import RESULTS
import h02_course_policy as h
r, t10 = h.r, h.t10
Cst, SEED, DRAWS, E = h.Cst, 2026, 40, "e5_10"


def regret(mask, Ap):
    """Regret of the pooled table in the world fitted to these rows."""
    W = r.World("S1prev", mask.astype(float), r.EFFECTS[E], Cst)
    vO, _ = W.solve()
    return (vO - W.evaluate(r.table_act(W, "S1", Ap))[0]) / 0.02


def real(c, Ap):
    _, D, _, course, _ = h.info()
    te = ~D["train"] & (course == c)
    f = te & (D["k"] == 1)
    return dict(course=c, n=f.sum(), K=D["K"][f][0], pooled_regret=regret(te, Ap))


def null(c, b, Ap):
    _, D, _, course, _ = h.info()
    rng = np.random.default_rng([SEED, 99, b, sum(map(ord, c))])
    te = ~D["train"]
    f = te & (course == c) & (D["k"] == 1)
    pool = np.unique(D["enr"][te & (D["K"] == D["K"][f][0])])  # same course length as the real course
    pick = rng.choice(pool, f.sum(), replace=False)
    return dict(course=c, draw=b, regret=regret(te & np.isin(D["enr"], pick), Ap))


if __name__ == "__main__":
    _, D, _, _, both = h.info()
    Ap = t10.best_table(r.World("S1prev", D["train"].astype(float), r.EFFECTS[E], Cst), "S1")
    t = pd.DataFrame(Parallel(n_jobs=9)(delayed(real)(c, Ap) for c in both))
    n = pd.DataFrame(Parallel(n_jobs=9)(delayed(null)(c, b, Ap) for c in both for b in range(DRAWS)))
    g = n.groupby("course").regret
    t = t.merge(pd.DataFrame(dict(null_mean=g.mean(), null_975=g.quantile(.975))).reset_index(), on="course")
    t["excess"] = t.pooled_regret - t.null_mean
    t.to_csv(RESULTS / "k10_regret_null.csv", index=False)
    n.to_csv(RESULTS / "k10_null_draws.csv", index=False)
    txt = "Table S12\n" + t.round(3).to_string(index=False) + f"\nmean pooled regret {t.pooled_regret.mean():.3f}, mean null {t.null_mean.mean():.3f}\n"
    (RESULTS / "k10_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
