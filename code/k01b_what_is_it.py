"""Where the repeating pattern sits: leverage of single cells, tiers, and module-specific tier gradients (Section V-A).
Writes results/k01b_report.txt.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

from paths import RESULTS as HERE
pass
import d02_rq123 as q
from p02_cross_presentation import fit_add, M5

pd.set_option("display.width", 200, "display.max_rows", 200)
D = q.load(28)
W1 = np.ones(D["n_stu"])[D["sid"]]
_, S1, _ = q.tiers(D, W1, False, False)
k, K, tr, rid, last = D["k"], D["K"], D["train"], D["rid"], D["last"]
runs = np.array(D["runs"])
mods = np.array([r[:3] for r in runs])[rid]
pres = np.array([r[-1] for r in runs])[rid]
course = np.char.add(mods, pres)
E = (D["end"] == "Success").astype(float)
TIER = ["no work", "below 40", "40-69.99", "70+"]
ENG = ["low", "mid", "high"]
rep = open(HERE / "k01b_report.txt", "w", encoding="utf-8")


def say(*a):
    print(*a, file=rep, flush=True)


def cells(unit, m):
    g = pd.DataFrame(dict(s=S1[m], u=unit[m], y=E[m])).groupby(["s", "u"]).y.agg(["sum", "count"]).reset_index()
    g = g.rename(columns={"sum": "y", "count": "n"})
    g["tier"], g["eng"] = g.s // 3, g.s % 3
    return g


def X_of(g, kind):
    parts = [pd.get_dummies(g.s.astype(str)), pd.get_dummies(g.u)]
    if "tier" in kind:
        parts.append(pd.get_dummies(g.u + "_t" + g.tier.astype(str)))
    if "eng" in kind:
        parts.append(pd.get_dummies(g.u + "_e" + g.eng.astype(str)))
    return pd.concat(parts, axis=1).astype(float).values


def resid(g, kind):
    mu, ok, _ = fit_add(g.y.values.astype(float), g.n.values.astype(float), X_of(g, kind), maxit=200)
    return pd.Series(g.y.values / g.n.values - mu, index=pd.MultiIndex.from_frame(g[["u", "s"]])), ok


def compare(a, b, label):
    say(f"\n{label}")
    rows = []
    for kind in ("additive", "tier", "eng", "tier eng"):
        ra, oa = resid(a, kind)
        rb, ob = resid(b, kind)
        ka = a[a.n >= 30].set_index(["u", "s"]).index.intersection(b[b.n >= 30].set_index(["u", "s"]).index)
        x, y = ra.loc[ka].values, rb.loc[ka].values
        cov = np.cov(x, y)[0, 1]
        rows.append(dict(model=kind, cells=len(x), r=np.corrcoef(x, y)[0, 1], spearman=stats.spearmanr(x, y).statistic, shared_sd=100 * np.sqrt(max(cov, 0)), sd_a=100 * x.std(ddof=1), sd_b=100 * y.std(ddof=1), converged=oa and ob))
    say(pd.DataFrame(rows).round(3).to_string(index=False))
    ra, _ = resid(a, "additive")
    rb, _ = resid(b, "additive")
    x, y = ra.loc[ka], rb.loc[ka]
    f = pd.DataFrame(dict(a=100 * x.values, b=100 * y.values), index=ka).reset_index()
    f["tier"], f["eng"] = f.s // 3, f.s % 3
    f["cp"] = (f.a - f.a.mean()) * (f.b - f.b.mean())
    na = a.set_index(["u", "s"]).n.loc[ka].values
    nb = b.set_index(["u", "s"]).n.loc[ka].values
    w = 1 / (1 / na + 1 / nb)
    mx, my = np.average(f.a, weights=w), np.average(f.b, weights=w)
    wr = np.average((f.a - mx) * (f.b - my), weights=w) / np.sqrt(np.average((f.a - mx) ** 2, weights=w) * np.average((f.b - my) ** 2, weights=w))
    say(f"precision-weighted r {wr:.3f}")
    o = f.sort_values("cp", ascending=False)
    for d_ in (1, 3, 5):
        z = o.iloc[d_:]
        say(f"without the {d_} cells with the largest cross-product: r {np.corrcoef(z.a, z.b)[0, 1]:.3f}")
    say("largest five: " + "; ".join(f"{r_.u} {TIER[r_.tier]}/{ENG[r_.eng]} ({r_.a:.1f}, {r_.b:.1f})" for r_ in o.head(5).itertuples()))
    t_ = f.groupby("tier").apply(lambda z: pd.Series(dict(cells=len(z), r=np.corrcoef(z.a, z.b)[0, 1] if len(z) > 2 else np.nan, share_of_covariance=z.cp.sum() / f.cp.sum(), sd_a=z.a.std(), sd_b=z.b.std())), include_groups=False)
    t_.index = [TIER[i] for i in t_.index]
    say(t_.round(3).to_string())
    e_ = f.groupby("eng").apply(lambda z: pd.Series(dict(cells=len(z), r=np.corrcoef(z.a, z.b)[0, 1], share_of_covariance=z.cp.sum() / f.cp.sum())), include_groups=False)
    e_.index = [ENG[i] for i in e_.index]
    say(e_.round(3).to_string())
    return f


m5 = np.isin(mods, M5) & ~tr
for k0 in (3, 4, 5):
    compare(cells(mods, m5 & (pres == "J") & (k == k0)), cells(mods, m5 & (pres == "B") & (k == k0)), f"== 2014J to 2014B, five modules, day {28 * k0}")
for k0 in (3, 4, 5):
    compare(cells(course, tr & (k == k0)), cells(course, (~tr) & (k == k0)), f"== 2013 to 2014, day {28 * k0}")

say("\n== Weight due and middle-tier Success across runs, Spearman (descriptive)")
dg = pd.read_csv(HERE / "k01_design.csv")
for yr in ("2013", "2014"):
    z = dg[dg.run.str.contains(yr)]
    for t_ in (84, 112):
        s_ = stats.spearmanr(z[f"w_due_{t_}"], z[f"mid_{t_}"], nan_policy="omit")
        say(f"  {yr} ({len(z)} runs), day {t_}: {s_.statistic:.2f}")
z = dg.assign(mod=dg.run.str[:3]).groupby("mod")[["w_due_112", "mid_112"]].mean()
say(f"  module means (7), day 112: {stats.spearmanr(z.w_due_112, z.mid_112).statistic:.2f}")

say("\n== Identity with chains fitted within course length: mean error over 2013 runs (three-outcome, points)")
P1, P2 = q.history(D, S1, 12)
T = q.targets(D, S1, 12)
trn = [i for i, r_ in enumerate(runs) if (tr & (rid == i)).any()]
for m_ in (1e-6, 5.0):
    for nm, o_, us in (("step only", 0, False), ("order 0", 0, True), ("order 1", 1, True), ("order 2", 2, True)):
        errs = []
        for i in trn:
            ra, _, st_, Kr = q.run_obs(D, S1, 12, W1, i)
            ch = q.Chain(12, order=o_, cal=True, m=m_, use_s=us, kmax=D["kmax"])
            ch.fit(ch.codes(S1, k, last, P1, P2), T, (tr & (K == Kr)).astype(float))
            S_, F_, W_, _ = ch.roll(st_, Kr)
            errs.append(np.abs(np.array([S_, F_, W_]) - np.array(ra)).mean())
        say(f"m {m_:g}, {nm}: {100 * np.mean(errs):.2f}")
rep.close()
print(open(HERE / "k01b_report.txt", encoding="utf-8").read())
