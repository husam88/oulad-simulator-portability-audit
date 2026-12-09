"""Pooled simulator within course length (Table V), ten other state definitions under the rule of the specified
test (Table S1), and the leave-one-module-out refit (Table S8). Fixed seed. Writes results/k04_report.txt.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import numpy as np
import pandas as pd
from pathlib import Path

from paths import RESULTS as HERE
pass
import d02_rq123 as q
from p02_cross_presentation import design, fit_add, pair, stat, null_draws, verdict, M5

SEED, B = 2026, 2000
rep = open(HERE / "k04_report.txt", "w", encoding="utf-8")


def say(*a):
    print(*a, file=rep, flush=True)


D = q.load(28)
p = D["p"]
W1 = np.ones(D["n_stu"])[D["sid"]]
_, S1, _ = q.tiers(D, W1, False, False)
k, K, tr, rid, last = D["k"], D["K"], D["train"], D["rid"], D["last"]
runs = np.array(D["runs"])
mods = np.array([r[:3] for r in runs])[rid]
pres = np.array([r[-1] for r in runs])[rid]
E = (D["end"] == "Success").astype(float)

# 1
say("== 1. Pooled chain, m = 5, rolled from each run's day-28 states, nine courses in both years, 2014 (points)")
T = q.targets(D, S1, 12)
P1, P2 = q.history(D, S1, 12)


def chain(mask):
    ch = q.Chain(12, cal=True, m=5.0, kmax=D["kmax"])
    return ch.fit(ch.codes(S1, k, last), T, mask.astype(float))


pool = chain(tr)
byK = {x: chain(tr & (K == x)) for x in np.unique(K)}
both = sorted({r[:3] + r[-1] for r in runs if "2013" in r} & {r[:3] + r[-1] for r in runs if "2014" in r})
rows = []
for i, r in enumerate(runs):
    if "2014" not in r or r[:3] + r[-1] not in both:
        continue
    ra, _, st, Kr = q.run_obs(D, S1, 12, W1, i)
    ra = np.array(ra)
    for lab, ch in (("ignoring course length", pool), ("within course length", byK[Kr])):
        S_, F_, W_, _ = ch.roll(st, Kr)
        rows.append(dict(model=lab, run=r, K=Kr, obs=ra[0], sim=S_, s_err=100 * abs(S_ - ra[0]), mae=100 * np.abs(np.array([S_, F_, W_]) - ra).mean()))
c = pd.DataFrame(rows)
for lab, g in c.groupby("model"):
    say(f"  {lab}: Success error {g.s_err.mean():.2f}, MAE {g.mae.mean():.2f}, r {g.obs.corr(g.sim):.3f}, runs {len(g)}")
say("  course length by presentation: " + ", ".join(f"{r[-1]}={int(K[rid == i][0])}" for i, r in enumerate(runs) if "2014" in r and r[:3] == "FFF"))

# 2
c28, c14 = p.clicks_w28.values.astype(float), p.clicks_w14.values.astype(float)
n_due = p.n_due.values
mean0 = p.mean0.values
mean_sub = np.nan_to_num(p.mean_sub.values.astype(float), nan=0.0)


def engagement(c, parts):
    """Within run and step; the cut is the sorted value at rank ceil(n q / parts); zero clicks is always the lowest group."""
    out = np.zeros(len(c), int)
    for g in np.unique(D["gid"]):
        i = np.flatnonzero(D["gid"] == g)
        v = np.sort(c[i])
        cuts = [v[min(int(np.ceil(len(v) * j / parts)) - 1, len(v) - 1)] for j in range(1, parts)]
        e = np.searchsorted(cuts, c[i], side="left")
        out[i] = np.where(c[i] == 0, 0, e)
    return out


def tier(score, lo, hi):
    return np.select([n_due == 0, score >= hi, score >= lo], [0, 3, 2], 1)


defs = [("baseline, must reproduce 0.716", tier(mean0, 40, 70), engagement(c28, 3), 3),
        ("1 tier cuts 30/60", tier(mean0, 30, 60), engagement(c28, 3), 3),
        ("2 tier cuts 50/70", tier(mean0, 50, 70), engagement(c28, 3), 3),
        ("3 tier cuts 40/60", tier(mean0, 40, 60), engagement(c28, 3), 3),
        ("4 tier cuts 50/80", tier(mean0, 50, 80), engagement(c28, 3), 3),
        ("5 tier cuts 40/80", tier(mean0, 40, 80), engagement(c28, 3), 3),
        ("6 tier from submitted work only", tier(mean_sub, 40, 70), engagement(c28, 3), 3),
        ("7 engagement median split", tier(mean0, 40, 70), engagement(c28, 2), 2),
        ("8 engagement quartiles", tier(mean0, 40, 70), engagement(c28, 4), 4),
        ("9 engagement tertiles, last 14 days", tier(mean0, 40, 70), engagement(c14, 3), 3),
        ("10 tier only", tier(mean0, 40, 70), np.zeros(len(k), int), 1)]
m5 = np.isin(mods, M5) & ~tr


def cells(st, m):
    g = pd.DataFrame(dict(s=st[m], mod=mods[m], y=E[m])).groupby(["s", "mod"]).y.agg(["sum", "count"]).reset_index()
    return g.rename(columns={"sum": "y", "count": "n"})


def fitted(g):
    X, y, n = design(g), g.y.values.astype(float), g.n.values.astype(float)
    mu, ok, _ = fit_add(y, n, X)
    return X, y, n, mu, ok


say("\n== 2. State definitions. Day 112, 2014J to 2014B, five modules. Post hoc; rule as in the specified test. Seed 2026, one run per definition")
rows = []
for i, (lab, t_, e_, parts) in enumerate(defs):
    st = t_ * parts + e_
    a, b = cells(st, m5 & (pres == "J") & (k == 4)), cells(st, m5 & (pres == "B") & (k == 4))
    XA, yA, nA, muA, okA = fitted(a)
    XB, yB, nB, muB, okB = fitted(b)
    P = pair(a, b)
    ob, pos, _ = stat(yA / nA - muA, yB / nB - muB, P)
    rng = np.random.default_rng([SEED, i])
    nu, _, bad = null_draws(muA, nA, XA, muB, nB, XB, P, B, rng)
    pv = (1 + (nu >= ob).sum()) / (1 + (~np.isnan(nu)).sum())
    rows.append(dict(definition=lab, cells=len(P["iJ"]), r=ob, p=pv, mc_se=np.sqrt(pv * (1 - pv) / B), positive=pos, decision=verdict(ob, pv, pos), converged=okA and okB, non_converged_draws=bad))
d = pd.DataFrame(rows)
d.to_csv(HERE / "k04_definitions.csv", index=False)
say(d.round(4).to_string(index=False))
assert abs(d.r[0] - 0.7160) < .001, "baseline does not reproduce the specified test"

# 3
say("\n== 3. Specified test, refit with each module left out (no draws)")
vals = []
for mo in M5:
    keep = [x for x in M5 if x != mo]
    ms = np.isin(mods, keep) & ~tr
    a, b = cells(S1, ms & (pres == "J") & (k == 4)), cells(S1, ms & (pres == "B") & (k == 4))
    _, yA, nA, muA, _ = fitted(a)
    _, yB, nB, muB, _ = fitted(b)
    P = pair(a, b)
    ob = np.corrcoef((yA / nA - muA)[P["iJ"]], (yB / nB - muB)[P["iB"]])[0, 1]
    vals.append(ob)
    say(f"  without {mo}: r {ob:.3f}, cells {len(P['iJ'])}")
say(f"  range {min(vals):.3f} to {max(vals):.3f}")
rep.close()
print(open(HERE / "k04_report.txt", encoding="utf-8").read())
