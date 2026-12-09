"""Build the enrollment-step panel from raw OULAD (Section III).

Writes work/panel_step28.pkl and work/panel_step14.pkl (tiers are built later, inside each resample) and d01_report.txt.
"""
import numpy as np
import pandas as pd
from pathlib import Path

from paths import WORK as HERE
from paths import RAW, WORK
KEY = ["code_module", "code_presentation", "id_student"]
RUN = ["code_module", "code_presentation"]
TRAIN_P = ["2013B", "2013J"]

rep = []
def log(s=""):
    print(s); rep.append(str(s))

info = pd.read_csv(RAW / "studentInfo.csv", na_values="?")
reg = pd.read_csv(RAW / "studentRegistration.csv", na_values="?")
ass = pd.read_csv(RAW / "assessments.csv", na_values="?")
sa = pd.read_csv(RAW / "studentAssessment.csv", na_values="?")
courses = pd.read_csv(RAW / "courses.csv")
VCACHE = WORK / "vle_daily.pkl"
if VCACHE.exists():
    vle = pd.read_pickle(VCACHE)
else:  # clicks per enrollment and day, read in chunks
    parts = [ch.groupby(KEY + ["date"], as_index=False)["sum_click"].sum()
             for ch in pd.read_csv(RAW / "studentVle.csv", chunksize=2_000_000,
                                   usecols=KEY + ["date", "sum_click"])]
    vle = pd.concat(parts).groupby(KEY + ["date"], as_index=False)["sum_click"].sum()
    vle.to_pickle(VCACHE)

df = info.merge(reg, on=KEY, how="left").merge(courses, on=RUN)
df["split"] = np.where(df.code_presentation.isin(TRAIN_P), "train", "test")
df["run"] = df.code_module + "_" + df.code_presentation
log(f"Enrolments {len(df)}; students {df.id_student.nunique()}; modules {df.code_module.nunique()}; "
    f"runs {df.run.nunique()}; repeat students {(df.groupby('id_student').size() > 1).sum()}")
log(f"By semester {df.code_presentation.value_counts().sort_index().to_dict()}")
log(f"Train {(df.split == 'train').sum()}; test {(df.split == 'test').sum()}")

# A4: withdrawal day
last_vle = vle[vle.date >= 0].groupby(KEY)["date"].max().rename("last_vle")
df = df.merge(last_vle, on=KEY, how="left")
w = df.final_result == "Withdrawn"
df["w_day"] = np.where(w, df.date_unregistration.fillna(df.last_vle).fillna(29), np.inf)
df["end"] = np.where(df.final_result.isin(["Pass", "Distinction"]), "Success",
                     np.where(w, "Withdrawn", "Fail"))

a = ass[ass.assessment_type != "Exam"].dropna(subset=["date"])
sa2 = sa.merge(a[["id_assessment", "code_module", "code_presentation", "date", "weight"]],
               on="id_assessment", how="inner")
pre = vle[vle.date < 0].groupby(KEY)["sum_click"].sum().rename("clicks_pre")


def build(step):
    d0 = df[~(df.date_unregistration <= 28)].copy()  # A3, as EWS-D D2
    d0["K"] = 1 + (d0.module_presentation_length - 28) // step  # decision points in the run
    rows = []
    for k in range(1, int(d0.K.max()) + 1):
        t = 28 + (k - 1) * step
        d = d0[(d0.K >= k) & (d0.w_day > t)][KEY + ["run", "split", "K", "w_day", "end"]].copy()
        # 93 undated withdrawals can have last_vle <= 28: they enter and withdraw in step 1
        if k == 1:
            d = d0[(d0.K >= 1)][KEY + ["run", "split", "K", "w_day", "end"]].copy()
        d["k"] = k
        d["t"] = t
        d["n_due"] = d.set_index(RUN).index.map(a[a.date <= t].groupby(RUN).size()).fillna(0).astype(float)
        s = sa2[(sa2.date <= t) & ((sa2.date_submitted <= t) | (sa2.is_banked == 1))].copy()
        s["on_time"] = ((s.date_submitted <= s.date) | (s.is_banked == 1)).astype(int)
        s["late"] = 1 - s.on_time
        s["wscore"] = s.weight * s.score.fillna(0) / 100.0
        s["sc0"] = s.score.fillna(0)
        g = s.groupby(KEY).agg(n_sub_ontime=("on_time", "sum"), n_sub_late=("late", "sum"),
                               mean_sub=("score", "mean"), sum0=("sc0", "sum"), wscore=("wscore", "sum"))
        d = d.merge(g, on=KEY, how="left")
        for c in ["n_sub_ontime", "n_sub_late", "wscore", "sum0"]:
            d[c] = d[c].fillna(0)
        d["n_missing"] = (d.n_due - d.n_sub_ontime - d.n_sub_late).clip(lower=0)
        d["score_missing"] = d.mean_sub.isna().astype(int)
        d["mean_score"] = d.mean_sub.fillna(0)
        d["mean0"] = np.where(d.n_due > 0, d.sum0 / d.n_due.replace(0, np.nan), np.nan)  # A5
        v = vle[(vle.date >= 0) & (vle.date <= t)]
        gv = v.groupby(KEY).agg(clicks=("sum_click", "sum"), active_days=("date", "nunique"))
        l7 = v[v.date > t - 7].groupby(KEY)["sum_click"].sum().rename("clicks_last7")
        l28 = v[v.date > t - 28].groupby(KEY)["sum_click"].sum().rename("clicks_w28")
        l14 = v[v.date > t - 14].groupby(KEY)["sum_click"].sum().rename("clicks_w14")
        d = d.merge(gv, on=KEY, how="left").merge(l7, on=KEY, how="left").merge(l28, on=KEY, how="left")
        d = d.merge(l14, on=KEY, how="left").merge(pre, on=KEY, how="left")
        for c in ["clicks", "active_days", "clicks_last7", "clicks_w28", "clicks_w14", "clicks_pre"]:
            d[c] = d[c].fillna(0)
        rows.append(d)
    p = pd.concat(rows, ignore_index=True)
    # first assessment of each run with its student score, for the first-assessment rule
    fa = a.sort_values("date").groupby(RUN).first().reset_index()[RUN + ["id_assessment", "date"]]
    fs = fa.merge(sa, on="id_assessment")[KEY + ["score", "date_submitted"]].rename(
        columns={"score": "fa_score", "date_submitted": "fa_sub"})
    p = p.merge(fs, on=KEY, how="left")
    fd = fa[RUN + ["date"]].rename(columns={"date": "fa_due_run"})
    p = p.merge(fd, on=RUN, how="left")
    p = p.merge(info[KEY + ["num_of_prev_attempts", "studied_credits"]], on=KEY, how="left")
    p = p.merge(reg[KEY + ["date_registration"]], on=KEY, how="left")
    # next-step outcome flags
    next_t = p.t + step
    p["last"] = p.k == p.K
    p["w_next"] = p.w_day <= next_t
    return p.sort_values(KEY + ["k"]).reset_index(drop=True)


for step in (28, 14):
    p = build(step)
    p.to_pickle(HERE / f"panel_step{step}.pkl")
    e = p[p.k == 1]
    log(f"\n=== step {step}: rows {len(p)}; enrolments at day 28 {len(e)}; "
        f"train {(e.split == 'train').sum()}; test {(e.split == 'test').sum()}; "
        f"K values {sorted(p.K.unique().tolist())}; steps per k {p.groupby('k').size().to_dict()}")
    te = e[e.split == "test"]
    tr_ids = set(e.loc[e.split == "train", "id_student"])
    log(f"test enrolments whose student is also in training: {te.id_student.isin(tr_ids).sum()} "
        f"({te.id_student.isin(tr_ids).mean():.1%})")
    log(f"share of rows with new due work since previous step: "
        f"{(p.sort_values(KEY + ['k']).groupby(KEY).n_due.diff().dropna() > 0).mean():.3f}")
(HERE / "d01_report.txt").write_text("\n".join(rep), encoding="utf-8")
