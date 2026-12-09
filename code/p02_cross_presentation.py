"""The specified test: repeat of residuals between 2014J and 2014B on five modules (Section IV-C).
Usage: python p02_cross_presentation.py dry   simulated outcomes only, writes results/p02_dry.out
       python p02_cross_presentation.py run   the test itself, writes results/p02_run.out
The reference distribution is a parametric bootstrap under the additive model, fitted separately in J and B.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

from paths import RESULTS as HERE
SEED, B_DRAWS, MIN_N = 2026, 2000, 30
M5 = ["CCC", "DDD", "EEE", "FFF", "GGG"]


def design(g):
    X = pd.get_dummies(g[["s", "mod"]].astype(str), drop_first=True).astype(float).values
    return np.c_[np.ones(len(g)), X]


def fit_add(y, n, X, maxit=50, tol=1e-9):
    """Logit Success ~ state + module on cell counts, by IRLS. Returns fitted rates, converged flag, iterations."""
    mu = (y + .5) / (n + 1.0)
    eta = np.log(mu / (1 - mu))
    dev0, I = np.inf, np.eye(X.shape[1]) * 1e-10
    for it in range(1, maxit + 1):
        w = n * mu * (1 - mu)
        z = eta + (y - n * mu) / np.maximum(w, 1e-10)
        XW = X * w[:, None]
        eta = np.clip(X @ np.linalg.solve(XW.T @ X + I, XW.T @ z), -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        dev = -2 * (y * np.log(mu) + (n - y) * np.log1p(-mu)).sum()
        if abs(dev - dev0) < tol * (abs(dev) + .1):
            return mu, True, it
        dev0 = dev
    return mu, False, maxit


def pair(gJ, gB):
    """Positions of the cells with at least MIN_N rows in both presentations, aligned, and per-module slices."""
    a = gJ.reset_index(drop=True).reset_index().rename(columns={"index": "iJ"})
    b = gB.reset_index(drop=True).reset_index().rename(columns={"index": "iB"})
    k = a[a.n >= MIN_N][["s", "mod", "iJ"]].merge(b[b.n >= MIN_N][["s", "mod", "iB"]], on=["s", "mod"])
    per = {m: np.flatnonzero(k["mod"].values == m) for m in k["mod"].unique()}
    return dict(iJ=k.iJ.values, iB=k.iB.values, per=per)


def stat(rJ, rB, P):
    """Pooled r across kept cells, and the number of modules with a positive within-module r."""
    x, y = rJ[P["iJ"]], rB[P["iB"]]
    per = {m: (np.corrcoef(x[i], y[i])[0, 1] if len(i) > 2 else np.nan) for m, i in P["per"].items()}
    return np.corrcoef(x, y)[0, 1], int(sum(v > 0 for v in per.values())), per


def null_draws(muJ, nJ, XJ, muB, nB, XB, P, B, rng):
    """Simulate each presentation from its own fitted additive model, refit, recompute."""
    r_, pos, bad = np.full(B, np.nan), np.zeros(B, int), 0
    for b in range(B):
        yJ, yB = rng.binomial(nJ.astype(int), muJ).astype(float), rng.binomial(nB.astype(int), muB).astype(float)
        fJ, cJ, _ = fit_add(yJ, nJ, XJ)
        fB, cB, _ = fit_add(yB, nB, XB)
        bad += (not cJ) + (not cB)
        r_[b], pos[b], _ = stat(yJ / nJ - fJ, yB / nB - fB, P)
    return r_, pos, bad


def verdict(r_, p_, pos):
    if r_ >= .30 and p_ <= .05 and pos >= 4:
        return "REPLICATED"
    return "NOT REPLICATED" if r_ <= .10 else "INCONCLUSIVE"


def main(MODE):
    pass
    import d02_rq123 as q
    import statsmodels.api as sm
    path = HERE / f"p02_{MODE}.out"
    out = open(path, "w", encoding="utf-8")

    def say(*a):
        print(*a, file=out, flush=True)

    D = q.load(28)
    W1 = np.ones(D["n_stu"])[D["sid"]]
    _, S1, _ = q.tiers(D, W1, False, False)
    _, S1F, _ = q.tiers(D, W1, True, False)
    k, tr, rid = D["k"], D["train"], D["rid"]
    runs = np.array(D["runs"])
    mods = np.array([r[:3] for r in runs])[rid]
    pres = np.array([r[-1] for r in runs])[rid]
    rng = np.random.default_rng(SEED)
    if MODE == "run":
        E = (D["end"] == "Success").astype(float)
    else:
        E = np.full(len(k), np.nan)
        E[tr] = (D["end"][tr] == "Success").astype(float)
        for k0 in np.unique(k):
            base = pd.Series(E[tr & (k == k0)]).groupby(S1[tr & (k == k0)]).mean()
            m = (~tr) & (k == k0)
            E[m] = rng.binomial(1, pd.Series(S1[m]).map(base).fillna(.5).values)

    def cells(st, k0, pr, ms, keep):
        m = (~tr) & (k == k0) & np.isin(mods, ms) & (pres == pr) & keep
        g = pd.DataFrame(dict(s=st[m], mod=mods[m], y=E[m])).groupby(["s", "mod"]).y.agg(["sum", "count"]).reset_index()
        return g.rename(columns={"sum": "y", "count": "n"})

    def fits(g, lab):
        X, y, n = design(g), g.y.values.astype(float), g.n.values.astype(float)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mu, ok, it = fit_add(y, n, X)
        ext = int(((y == 0) | (y == n)).sum())
        sep = int(((mu < 1e-6) | (mu > 1 - 1e-6)).sum())
        say(f"   fit {lab}: cells {len(g)}, params {X.shape[1]}, converged {ok} in {it}, zero or full cells {ext}, fitted near 0 or 1 {sep}, warnings {[str(x.message) for x in w]}")
        return X, y, n, mu

    def test(label, st, k0, ms, keep, check=False):
        say(f"\n{label}, day {28 * k0}")
        gJ, gB = cells(st, k0, "J", ms, keep), cells(st, k0, "B", ms, keep)
        XJ, yJ, nJ, muJ = fits(gJ, "J")
        XB, yB, nB, muB = fits(gB, "B")
        if check:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                sJ = sm.GLM(np.c_[yJ, nJ - yJ], XJ, family=sm.families.Binomial()).fit().predict(XJ)
            say(f"   statsmodels cross-check, largest difference in J fitted rate {np.abs(sJ - muJ).max():.2e}, warnings {[str(x.message) for x in w]}")
        P = pair(gJ, gB)
        ob, pos, per = stat(yJ / nJ - muJ, yB / nB - muB, P)
        nu, npos, bad = null_draws(muJ, nJ, XJ, muB, nB, XB, P, B_DRAWS, rng)
        val = ~np.isnan(nu)
        p_ = (1 + (nu[val] >= ob).sum()) / (1 + val.sum())
        c95 = np.quantile(nu[val], .95)
        fp = np.mean((nu >= .30) & (nu >= c95) & (npos >= 4))
        say(f"   r {ob:.3f}, kept cells {len(P['iJ'])}, bootstrap p {p_:.4f} ({B_DRAWS} draws, {int(val.sum())} usable, {bad} non-converged fits)")
        say(f"   null: mean {np.nanmean(nu):.3f}, SD {np.nanstd(nu):.3f}, 95th percentile {c95:.3f}, largest {np.nanmax(nu):.3f}; share meeting the full rule {fp:.4f} (MCSE {np.sqrt(fp * (1 - fp) / val.sum()):.4f})")
        say(f"   modules positive {pos} of {len(ms)}; per module { {m: round(float(v), 3) for m, v in per.items()} }")
        return ob, p_, pos, per

    all_ = np.ones(len(k), bool)
    say("mode", MODE, "seed", SEED)
    r_, p_, pos, per5 = test("PRIMARY S1", S1, 4, M5, all_, check=True)
    say("\nDECISION:", verdict(r_, p_, pos))
    say("\nSecondary and sensitivity analyses. These do not change the decision.")
    test("Secondary S1", S1, 3, M5, all_)
    test("Secondary S1", S1, 5, M5, all_)
    test("Sensitivity, fixed 2013 cutpoints", S1F, 4, M5, all_)
    test("Sensitivity, without students also in 2013", S1, 4, M5, ~np.isin(D["sid"], np.unique(D["sid"][tr])))
    te = ~tr
    both = np.intersect1d(D["sid"][te & (pres == "J")], D["sid"][te & (pres == "B")])
    say(f"\nStudents enrolled in both 2014B and 2014J, any module: {len(both)}")
    test("Sensitivity, without students in both 2014B and 2014J", S1, 4, M5, ~np.isin(D["sid"], both))
    _, _, _, per6 = test("BBB prediction, fit across six modules", S1, 4, ["BBB"] + M5, all_)
    say(f"   BBB r {per6.get('BBB', np.nan):.3f}; median of the five primary modules {np.median(list(per5.values())):.3f}")
    out.close()
    print("wrote", path)


if __name__ == "__main__":
    assert sys.argv[1] in ("dry", "run")
    main(sys.argv[1])
