"""Bootstrap intervals for the shift and interaction split (Table S5) and the information-matched lookup (Table V).
Set UNIT=module for module-level resampling. Writes results/k07_report.txt, k07_split_ci.csv and k07_equal_info.csv.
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
from p02_cross_presentation import design, fit_add

pd.set_option("display.width", 220, "display.max_rows", 500, "display.max_columns", 40)
UNIT = os.environ.get("UNIT", "course")
SEED, NB, NV = 2026, int(os.environ.get("NB", 1000)), 30
rng = np.random.default_rng(SEED)
D = q.load(28)
p = D["p"]
W1 = np.ones(D["n_stu"])[D["sid"]]
_, S1, _ = q.tiers(D, W1, False, False)
k, K, tr, rid = D["k"], D["K"], D["train"], D["rid"]
runs = np.array(D["runs"])
run = runs[rid]
mods = np.array([r[:3] for r in runs])[rid]
pres = np.array([r[-1] for r in runs])[rid]
course = np.char.add(mods, pres)
E = (D["end"] == "Success").astype(float)
SFX = "" if UNIT == "course" else "_module"
rep = open(HERE / f"k07_report{SFX}.txt", "w", encoding="utf-8")


def say(*a):
    print(*a, file=rep, flush=True)


def cells(st, unit, m):
    g = pd.DataFrame(dict(s=st[m], mod=unit[m], y=E[m])).groupby(["s", "mod"]).y.agg(["sum", "count"]).reset_index()
    return g.rename(columns={"sum": "y", "count": "n"})


def split(g, nv_draws):
    """SDs and shares as in k01 size(); noise floor from nv_draws refits of data simulated under the additive fit."""
    X = design(g)
    y, n = g.y.values.astype(float), g.n.values.astype(float)
    mu, ok_, _ = fit_add(y, n, X)
    if not ok_:
        return None
    st_rate = g.groupby("s").y.transform("sum") / g.groupby("s").n.transform("sum")
    keep = n >= 30
    rate = y / n
    dev, add, res = (rate - st_rate.values)[keep], (mu - st_rate.values)[keep], (rate - mu)[keep]
    nv = []
    for _ in range(nv_draws):
        ys = rng.binomial(n.astype(int), mu).astype(float)
        f, _, _ = fit_add(ys, n, X)
        nv.append(((ys / n - f)[keep]).var(ddof=1))
    nv = np.mean(nv)
    inter = max(res.var(ddof=1) - nv, 0)
    return dict(sd_total=100 * dev.std(ddof=1), sd_shift=100 * add.std(ddof=1), sd_interaction=100 * np.sqrt(inter),
                share_shift=add.var(ddof=1) / dev.var(ddof=1), share_interaction=inter / dev.var(ddof=1),
                shift_over_inter=add.std(ddof=1) / max(np.sqrt(inter), 1e-9))


# ---- (6) bootstrap over courses -------------------------------------------------------------
say(f"== 6. Bootstrap over {UNIT}s: whole {UNIT}s resampled with replacement, additive model refitted, noise floor re-simulated "
    f"({NB} draws, {NV} refits each). Interval is the 2.5th to 97.5th percentile of the draws.")
rows = []
for k0 in (2, 3, 4, 5):
    for yr, ym in ((2013, tr), (2014, ~tr)):
        g = cells(S1, course, ym & (k == k0))
        point = split(g, 500)
        courses = g["mod"].unique()
        units = np.array(sorted({c[:3] for c in courses})) if UNIT == "module" else courses
        draws = []
        for b in range(NB):
            pick = rng.choice(units, len(units), replace=True)
            parts = []
            for j, c in enumerate(pick):
                gg = (g[g["mod"].str[:3] == c] if UNIT == "module" else g[g["mod"] == c]).copy()
                gg["mod"] = gg["mod"] + f"#{j}"
                parts.append(gg)
            r_ = split(pd.concat(parts, ignore_index=True), NV)
            if r_ is not None:
                draws.append(r_)
        d = pd.DataFrame(draws).replace([np.inf, -np.inf], np.nan).dropna()
        row = dict(year=yr, day=28 * k0, courses=len(courses), units=len(units), draws=len(d))
        for c in ("sd_shift", "sd_interaction", "share_shift", "share_interaction", "shift_over_inter"):
            lo, hi = d[c].quantile([.025, .975])
            row.update({c: point[c], c + "_lo": lo, c + "_hi": hi})
        row["p_shift_gt_inter"] = float((d.sd_shift > d.sd_interaction).mean())
        row["p_share_shift_gt_half"] = float((d.share_shift > .5).mean())
        rows.append(row)
        say(pd.DataFrame([row]).round(3).to_string(index=False, header=len(rows) == 1))
ci = pd.DataFrame(rows)
ci.to_csv(HERE / f"k07_split_ci{SFX}.csv", index=False)

# ---- (7) equal-information baseline ---------------------------------------------------------
say("\n== 7. Equal-information baselines for 2014 course Success, nine matched courses (points). All three use the 2014 day-28 state mix.")
st28 = k == 1
M = 5.0
pooled13 = {s: E[tr & st28 & (S1 == s)].sum() for s in range(12)}
pooled13n = {s: (tr & st28 & (S1 == s)).sum() for s in range(12)}
rates = {}
for r_ in runs:
    m = (run == r_) & st28
    rates[r_] = np.array([(D["end"][m] == x).mean() for x in ("Success", "Fail", "Withdrawn")])
rows = []
for c in sorted({r[:3] + r[-1] for r in runs if "2013" in r} & {r[:3] + r[-1] for r in runs if "2014" in r}):
    r13 = [r for r in runs if r[:3] + r[-1] == c and "2013" in r][0]
    r14 = [r for r in runs if r[:3] + r[-1] == c and "2014" in r][0]
    m13, m14 = (run == r13) & st28, (run == r14) & st28
    pi14 = np.bincount(S1[m14], minlength=12) / m14.sum()
    obs = E[m14].mean()
    sp, sc = np.zeros(12), np.zeros(12)
    for s in range(12):
        pool = pooled13[s] / max(pooled13n[s], 1)
        sp[s] = pool
        n_, y_ = (m13 & (S1 == s)).sum(), E[m13 & (S1 == s)].sum()
        sc[s] = (y_ + M * pool) / (n_ + M)
    outs = ("Success", "Fail", "Withdrawn")
    def three(prior_pooled):
        f = np.zeros(3)
        for j, o in enumerate(outs):
            for s in range(12):
                pool = (D["end"][tr & st28 & (S1 == s)] == o).mean()
                if prior_pooled:
                    v = pool
                else:
                    n_ = (m13 & (S1 == s)).sum()
                    v = ((D["end"][m13 & (S1 == s)] == o).sum() + M * pool) / (n_ + M)
                f[j] += pi14[s] * v
        return f
    ob3 = np.array([(D["end"][m14] == o).mean() for o in outs])
    mae_p, mae_c = 100 * np.abs(three(True) - ob3).mean(), 100 * np.abs(three(False) - ob3).mean()
    fc_p, fc_c = three(True)[0], three(False)[0]
    rows.append(dict(course=c, module=c[:3], obs=100 * obs, mae_state_pooled=mae_p, mae_state_course=mae_c, f_state_pooled=100 * fc_p, f_state_course=100 * fc_c,
                     e_state_pooled=100 * abs((pi14 * sp).sum() - obs),
                     e_state_course=100 * abs((pi14 * sc).sum() - obs),
                     e_last_year=100 * abs(rates[r13][0] - obs)))
t = pd.DataFrame(rows).set_index("course")
sim = pd.read_csv(HERE / "k01_forecast.csv").set_index("course")
t["e_simulator"] = sim.s_chain
t["e_simulator_pooled"] = sim.s_pooled
t.to_csv(HERE / f"k07_equal_info{SFX}.csv")
say(t.round(2).to_string())
cols = ["e_simulator_pooled", "e_simulator", "e_last_year", "e_state_pooled", "e_state_course"]
say("\nMean Success error, all nine / without BBBJ / without AAAJ")
for c in cols:
    say(f"  {c:20s} {t[c].mean():.2f} / {t.drop(index='BBBJ')[c].mean():.2f} / {t.drop(index='AAAJ')[c].mean():.2f}")


def tci(x):
    v = x.groupby(t.module).mean()
    h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return f"{v.mean():.2f} ({v.mean() - h:.2f} to {v.mean() + h:.2f})"


say("\nThree-outcome error (MAE, points), mean over nine courses: state mix with pooled rates %.2f, with course rates %.2f" % (t.mae_state_pooled.mean(), t.mae_state_course.mean()))
say("r with observed Success: state mix with pooled rates %.2f, with course rates %.2f" % (np.corrcoef(t.obs, t.f_state_pooled)[0, 1], np.corrcoef(t.obs, t.f_state_course)[0, 1]))
say("\nModule means, t(5): difference in Success error (first minus second; positive means the second is better)")
for a_, b_ in (("e_simulator", "e_state_course"), ("e_last_year", "e_state_course"), ("e_simulator", "e_last_year"), ("e_state_pooled", "e_state_course"), ("e_simulator", "e_state_pooled")):
    say(f"  {a_} minus {b_}: {tci(t[a_] - t[b_])}")
rep.close()
print(open(HERE / f"k07_report{SFX}.txt", encoding="utf-8").read())
