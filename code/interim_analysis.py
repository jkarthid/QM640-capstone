# -*- coding: utf-8 -*-
"""
QM 640 Capstone: Interim Report Supplementary Analysis
=======================================================
Reproduces the data-quality checks, sample-size calculations, baseline and
alternative models, and extra figures cited in the Interim Report.

Run from the repository root:
    python code/interim_analysis.py

Outputs:
    data/processed/student_combined_clean.csv
    results/interim_results.json
    figures/interim_*.png
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GroupKFold, KFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
FIG = os.path.join(BASE, "figures")
RES = os.path.join(BASE, "results")
PROC = os.path.join(DATA, "processed")
for d in (FIG, RES, PROC):
    os.makedirs(d, exist_ok=True)

RS = 42
out = {}
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
                     "font.family": "serif", "axes.titlesize": 10,
                     "axes.labelsize": 9, "figure.autolayout": True})
BLUE, RED, GREEN, GREY = "#2F5D8C", "#B5473A", "#4E8A5B", "#8C8C8C"

# ------------------------------------------------------------------
# 1. Load and combine
# ------------------------------------------------------------------
mat = pd.read_csv(os.path.join(DATA, "student-mat.csv"))
por = pd.read_csv(os.path.join(DATA, "student-por.csv"))
mat["course"], por["course"] = "mathematics", "portuguese"
df = pd.concat([mat, por], ignore_index=True)

# Students who appear in both files (same keys as data/student-merge.R)
KEYS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu",
        "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet"]
overlap = mat.merge(por, on=KEYS).shape[0]
df["student_group"] = df.groupby(KEYS, sort=False).ngroup()

out["data"] = {"n_mat": len(mat), "n_por": len(por), "n_total": len(df),
               "n_cols_raw": mat.shape[1], "overlap_students": int(overlap),
               "n_groups": int(df["student_group"].nunique())}

# ------------------------------------------------------------------
# 2. Data quality: missing, duplicates, outliers, anomalies
# ------------------------------------------------------------------
num_cols = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures",
            "famrel", "freetime", "goout", "Dalc", "Walc", "health",
            "absences", "G1", "G2", "G3"]
iqr = {}
for c in num_cols:
    q1, q3 = df[c].quantile([.25, .75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    n = int(((df[c] < lo) | (df[c] > hi)).sum())
    iqr[c] = {"n": n, "pct": round(100 * n / len(df), 2),
              "lower": round(float(lo), 2), "upper": round(float(hi), 2)}
z_abs = int((np.abs(stats.zscore(df["absences"])) > 3).sum())
p99 = float(df["absences"].quantile(.99))
zero_g3 = df[df["G3"] == 0]
out["quality"] = {
    "missing_total": int(df.isna().sum().sum()),
    "duplicates_exact": int(df.duplicated().sum()),
    "duplicates_within_mat": int(mat.duplicated().sum()),
    "duplicates_within_por": int(por.duplicated().sum()),
    "iqr": iqr, "absences_z3": z_abs, "absences_p99": round(p99, 2),
    "absences_n_above_p99": int((df["absences"] > p99).sum()),
    "g3_zero_n": int(len(zero_g3)),
    "g3_zero_pct": round(100 * len(zero_g3) / len(df), 2),
    "g3_zero_mat": int((zero_g3["course"] == "mathematics").sum()),
    "g3_zero_por": int((zero_g3["course"] == "portuguese").sum()),
    "g3_zero_with_g2_zero": int((zero_g3["G2"] == 0).sum()),
    "g3_zero_mean_g1": round(float(zero_g3["G1"].mean()), 2),
    "g3_zero_mean_absences": round(float(zero_g3["absences"].mean()), 2),
    "dtypes": {c: str(t) for c, t in df.dtypes.items()},
}

# Engineered variables and encodings
df["high_performer"] = (df["G3"] >= 15).astype(int)
df["study_group"] = np.select([df["studytime"] >= 3, df["studytime"] <= 1],
                              ["high", "low"], "middle")
df["absences_capped"] = df["absences"].clip(upper=p99)
binmap = {"school": "GP", "sex": "M", "address": "U", "famsize": "LE3",
          "Pstatus": "T", "schoolsup": "yes", "famsup": "yes", "paid": "yes",
          "activities": "yes", "nursery": "yes", "higher": "yes",
          "internet": "yes", "romantic": "yes"}
binnames = {"school": "school_gp", "sex": "sex_male", "address": "address_urban",
            "famsize": "famsize_le3", "Pstatus": "pstatus_together"}
bin_cols = []
for c, v in binmap.items():
    name = binnames.get(c, f"{c}_yes")
    df[name] = (df[c] == v).astype(int)
    bin_cols.append(name)
df["course_por"] = (df["course"] == "portuguese").astype(int)
df.to_csv(os.path.join(PROC, "student_combined_clean.csv"), index=False)

# ------------------------------------------------------------------
# 3. Descriptive statistics
# ------------------------------------------------------------------
desc = {}
for c in ["G3", "G1", "G2", "age", "studytime", "failures", "absences",
          "Medu", "Fedu", "famrel", "goout", "Dalc", "Walc", "health"]:
    s = df[c]
    desc[c] = {"mean": round(float(s.mean()), 2), "sd": round(float(s.std()), 2),
               "median": float(s.median()), "min": int(s.min()),
               "max": int(s.max()), "skew": round(float(s.skew()), 2)}
out["desc"] = desc
out["by_course"] = df.groupby("course")["G3"].agg(["mean", "std", "count"]).round(2).to_dict("index")
out["high_perf_pct"] = round(100 * df["high_performer"].mean(), 1)
out["g3_by_failures"] = df.groupby("failures")["G3"].agg(["mean", "count"]).round(2).to_dict("index")
out["g3_by_higher"] = df.groupby("higher")["G3"].agg(["mean", "count"]).round(2).to_dict("index")
out["g3_by_studytime"] = df.groupby("studytime")["G3"].agg(["mean", "count"]).round(2).to_dict("index")
out["famsup_counts"] = df["famsup"].value_counts().to_dict()
out["corr_g3"] = df[num_cols].corr()["G3"].round(3).to_dict()
out["corr_g3_spearman"] = df[num_cols].corr(method="spearman")["G3"].round(3).to_dict()

# ------------------------------------------------------------------
# 4. Sample size calculations (alpha = .05 two-tailed, power = .80)
# ------------------------------------------------------------------
za, zb = stats.norm.ppf(.975), stats.norm.ppf(.80)
p1, p2 = .40, .20
pbar = (p1 + p2) / 2
n_rq1 = (za * np.sqrt(2 * pbar * (1 - pbar)) +
         zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p1 - p2) ** 2
h = 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))
d = .40
n_rq2 = 2 * (za + zb) ** 2 / d ** 2


def n_regression(u, f2=.15, power=.80, alpha=.05):
    for n in range(u + 2, 5000):
        v = n - u - 1
        fcrit = stats.f.ppf(1 - alpha, u, v)
        if 1 - stats.ncf.cdf(fcrit, u, v, f2 * n) >= power:
            return n


# Precision-based (CI) check: estimate P(high performer) within +/-5 points
n_ci = za ** 2 * .195 * (1 - .195) / .05 ** 2
out["sample_size"] = {
    "z_alpha": round(float(za), 3), "z_beta": round(float(zb), 3),
    "rq1_per_group": int(np.ceil(n_rq1)), "rq1_h": round(float(h), 3),
    "rq2_per_group": int(np.ceil(n_rq2)), "rq2_raw": round(float(n_rq2), 2),
    "rq3_u12": n_regression(12), "rq3_u25": n_regression(25),
    "rq4_10m": 10 * 12, "rq4_70m": 70 * 12,
    "ci_prop_n": int(np.ceil(n_ci)),
}

# ------------------------------------------------------------------
# 5. Models (RQ3): baseline, linear regression, random forest
# ------------------------------------------------------------------
numeric_preds = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures",
                 "famrel", "freetime", "goout", "Dalc", "Walc", "absences"]
XB = df[numeric_preds + bin_cols].astype(float)
y = df["G3"].values
groups = df["student_group"].values
kf = KFold(5, shuffle=True, random_state=RS)
gkf = GroupKFold(5)
scoring = ["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"]


def cv_summary(model, X, cv, grp=None):
    r = cross_validate(model, X, y, cv=cv, groups=grp, scoring=scoring)
    return {"r2": round(float(r["test_r2"].mean()), 4),
            "r2_sd": round(float(r["test_r2"].std()), 4),
            "rmse": round(float(-r["test_neg_root_mean_squared_error"].mean()), 4),
            "mae": round(float(-r["test_neg_mean_absolute_error"].mean()), 4)}


rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=5,
                           random_state=RS, n_jobs=-1)
models = {
    "baseline_mean": DummyRegressor(strategy="mean"),
    "linear_B": LinearRegression(),
    "random_forest_B": rf,
}
cvres = {k: cv_summary(m, XB, kf) for k, m in models.items()}
cvres_group = {k: cv_summary(m, XB, gkf, groups) for k, m in models.items()}

# Hold-out (80/20) for the random forest, same split as the final analysis
X_tr, X_te, y_tr, y_te = train_test_split(XB, y, test_size=.2, random_state=RS)
rf.fit(X_tr, y_tr)
pred = rf.predict(X_te)
rf_hold = {"train_r2": round(float(rf.score(X_tr, y_tr)), 4),
           "test_r2": round(float(rf.score(X_te, y_te)), 4),
           "test_rmse": round(float(np.sqrt(np.mean((y_te - pred) ** 2))), 4),
           "test_mae": round(float(np.mean(np.abs(y_te - pred))), 4)}

# Leakage demonstration: adding G1 and G2
XL = pd.concat([XB, df[["G1", "G2"]]], axis=1)
leak = cv_summary(LinearRegression(), XL, kf)

# Random-forest importances (fitted on the training split only)
imp = pd.Series(rf.feature_importances_, index=XB.columns).sort_values(ascending=False)
out["models"] = {"cv": cvres, "cv_group": cvres_group, "rf_holdout": rf_hold,
                 "leakage_with_G1G2": leak,
                 "rf_importance_top10": imp.head(10).round(4).to_dict()}

# ------------------------------------------------------------------
# 6. Classification baseline for high performers (RQ1/RQ3 extension)
# ------------------------------------------------------------------
yc = df["high_performer"].values
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(XB, yc, test_size=.2,
                                              random_state=RS, stratify=yc)
clf_res = {}
for name, m in {
    "majority_baseline": DummyClassifier(strategy="most_frequent"),
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "logistic_balanced": make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, class_weight="balanced")),
}.items():
    m.fit(Xc_tr, yc_tr)
    p = m.predict(Xc_te)
    pr = m.predict_proba(Xc_te)[:, 1]
    clf_res[name] = {
        "accuracy": round(float(accuracy_score(yc_te, p)), 4),
        "precision": round(float(precision_score(yc_te, p, zero_division=0)), 4),
        "recall": round(float(recall_score(yc_te, p)), 4),
        "f1": round(float(f1_score(yc_te, p)), 4),
        "auc": round(float(roc_auc_score(yc_te, pr)), 4) if name != "majority_baseline" else 0.5}
out["classifiers"] = clf_res

with open(os.path.join(RES, "interim_results.json"), "w") as f:
    json.dump(out, f, indent=2, default=float)

# ------------------------------------------------------------------
# 7. Figures
# ------------------------------------------------------------------
# Dataset preview
cols = ["school", "sex", "age", "Medu", "Fedu", "studytime", "failures",
        "famsup", "Dalc", "Walc", "absences", "G1", "G2", "G3", "course"]
prev = df[cols].head(8)
fig, ax = plt.subplots(figsize=(9.5, 2.1))
ax.axis("off")
widths = [.06] * 14 + [.11]
t = ax.table(cellText=prev.values, colLabels=cols, loc="center", cellLoc="center",
             colWidths=widths)
t.auto_set_font_size(False); t.set_fontsize(7.5); t.scale(1, 1.35)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor("#BBBBBB")
    if r == 0:
        cell.set_facecolor("#E8EEF5"); cell.set_text_props(weight="bold")
fig.savefig(os.path.join(FIG, "interim_data_preview.png"), bbox_inches="tight"); plt.close(fig)

# Repository tree
tree = """QM640-capstone/
|-- data/
|   |-- student-mat.csv            raw: mathematics (395 rows)
|   |-- student-por.csv            raw: Portuguese (649 rows)
|   |-- student-merge.R            original UCI merge script
|   |-- student_performance.db     SQLite copy of combined data
|   `-- processed/
|       `-- student_combined_clean.csv   cleaned + encoded (1,044 rows)
|-- code/
|   |-- analysis.py                synopsis-stage analysis
|   |-- final_analysis.py          EDA, tests, models, clustering
|   `-- interim_analysis.py        data checks, sample size, model comparison
|-- figures/                       all PNG figures used in the report
|-- results/
|   |-- results.json               model and test outputs
|   `-- interim_results.json       interim checks and comparisons
`-- README.md                      setup and reproduction steps"""
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.axis("off")
ax.text(0, 1, tree, family="monospace", fontsize=8, va="top")
fig.savefig(os.path.join(FIG, "interim_repo_tree.png"), bbox_inches="tight"); plt.close(fig)

# Outliers: absences
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
axes[0].hist(df["absences"], bins=40, color=BLUE, edgecolor="white")
axes[0].axvline(p99, color=RED, ls="--", label=f"99th percentile = {p99:.1f}")
axes[0].set_xlabel("Number of absences"); axes[0].set_ylabel("Number of students")
axes[0].set_title("Distribution of absences"); axes[0].legend(frameon=False)
bp = axes[1].boxplot([df.loc[df.course == "mathematics", "absences"],
                      df.loc[df.course == "portuguese", "absences"]],
                     tick_labels=["Mathematics", "Portuguese"], patch_artist=True)
for b in bp["boxes"]:
    b.set_facecolor("#DCE6F0")
axes[1].set_ylabel("Number of absences"); axes[1].set_title("Absences by course")
fig.savefig(os.path.join(FIG, "interim_absences_outliers.png")); plt.close(fig)

# G3 by course (zero-grade anomaly)
fig, ax = plt.subplots(figsize=(6.4, 3.0))
bins = np.arange(-0.5, 21, 1)
ax.hist(df.loc[df.course == "mathematics", "G3"], bins=bins, alpha=.75,
        color=BLUE, label="Mathematics (n = 395)")
ax.hist(df.loc[df.course == "portuguese", "G3"], bins=bins, alpha=.55,
        color=GREEN, label="Portuguese (n = 649)")
ax.set_xlabel("Final grade (G3, 0-20)"); ax.set_ylabel("Number of students")
ax.set_title("Final grade by course; note the spike at G3 = 0")
ax.legend(frameon=False)
fig.savefig(os.path.join(FIG, "interim_g3_by_course.png")); plt.close(fig)

# G3 by failures and by higher-education aspiration
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
g = df.groupby("failures")["G3"].agg(["mean", "sem", "count"])
axes[0].bar(g.index.astype(str), g["mean"], yerr=1.96 * g["sem"], color=BLUE, capsize=3)
for i, (m, n) in enumerate(zip(g["mean"], g["count"])):
    axes[0].text(i, 0.5, f"n={n}", ha="center", color="white", fontsize=8)
axes[0].set_xlabel("Number of past class failures"); axes[0].set_ylabel("Mean G3 (95% CI)")
axes[0].set_title("Final grade by past failures")
g = df.groupby("higher")["G3"].agg(["mean", "sem", "count"])
axes[1].bar(["No", "Yes"], g["mean"], yerr=1.96 * g["sem"], color=[GREY, GREEN], capsize=3)
for i, n in enumerate(g["count"]):
    axes[1].text(i, 0.5, f"n={n}", ha="center", color="white", fontsize=8)
axes[1].set_xlabel("Wants to pursue higher education"); axes[1].set_ylabel("Mean G3 (95% CI)")
axes[1].set_title("Final grade by higher-education aspiration")
fig.savefig(os.path.join(FIG, "interim_g3_failures_higher.png")); plt.close(fig)

# Model comparison (5-fold CV, random vs grouped)
fig, ax = plt.subplots(figsize=(6.4, 3.0))
labels = ["Baseline (mean)", "Linear regression", "Random forest"]
keys = ["baseline_mean", "linear_B", "random_forest_B"]
x = np.arange(3)
ax.bar(x - .2, [cvres[k]["rmse"] for k in keys], .4, color=BLUE, label="5-fold CV (random)")
ax.bar(x + .2, [cvres_group[k]["rmse"] for k in keys], .4, color=RED,
       label="5-fold CV (grouped by student)")
for i, k in enumerate(keys):
    ax.text(i - .2, cvres[k]["rmse"] + .03, f"{cvres[k]['rmse']:.2f}", ha="center", fontsize=8)
    ax.text(i + .2, cvres_group[k]["rmse"] + .03, f"{cvres_group[k]['rmse']:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 5.2)
ax.set_ylabel("RMSE (grade points; lower is better)")
ax.set_title("Cross-validated RMSE for predicting G3 (25 features)")
ax.legend(frameon=False, loc="upper right", ncol=2)
fig.savefig(os.path.join(FIG, "interim_model_cv.png")); plt.close(fig)

# Hold-out performance of linear feature sets (from results/results.json)
try:
    rr = json.load(open(os.path.join(RES, "results.json")))["rq3"]["models"]
    lab = {"Baseline_mean_only": "Baseline", "A_numeric": "A (12)",
           "B_numeric_binary": "B (25)", "C_full": "C (38)"}
    names = [lab[x["name"]] for x in rr]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, key, title, col in [(axes[0], "test_r2", "Hold-out R² (higher is better)", BLUE),
                                (axes[1], "test_rmse", "Hold-out RMSE (lower is better)", RED)]:
        vals = [x[key] for x in rr]
        ax.bar(names, vals, color=col)
        for i, v in enumerate(vals):
            ax.text(i, max(v, 0) + (0.003 if key == "test_r2" else 0.05),
                    f"{max(v, 0):.3f}" if key == "test_r2" else f"{v:.2f}", ha="center", fontsize=8)
        ax.set_title(title); ax.set_xlabel("Feature set")
    axes[0].set_ylim(0, 0.14); axes[1].set_ylim(0, 4.6)
    fig.savefig(os.path.join(FIG, "interim_holdout.png")); plt.close(fig)
except FileNotFoundError:
    print("Run code/final_analysis.py first to create results/results.json")

# Reproducible workflow diagram
steps = [("1. Ingest", "student-mat.csv|student-por.csv|(UCI, CC0)"),
         ("2. Validate", "types, missing,|duplicates,|student overlap"),
         ("3. Clean", "IQR / z outliers,|G3 = 0 flag,|absence cap"),
         ("4. Encode", "13 binary 0/1,|4 nominal dummies,|z-scaling (k-means)"),
         ("5. Explore", "summaries,|correlations,|group plots"),
         ("6. Model", "tests, baseline,|linear reg., RF,|logistic, k-means"),
         ("7. Validate", "80/20 split,|5-fold CV,|grouped CV")]
fig, ax = plt.subplots(figsize=(9.6, 2.2))
ax.set_xlim(0, 7); ax.set_ylim(0, 1); ax.axis("off")
for i, (head, body) in enumerate(steps):
    ax.add_patch(plt.Rectangle((i + .06, .08), .84, .84, fc="#EEF3F8", ec=BLUE, lw=1))
    ax.text(i + .48, .80, head, ha="center", va="center", weight="bold", fontsize=9)
    ax.text(i + .48, .42, body.replace("|", "\n"), ha="center", va="center", fontsize=7.6)
    if i < len(steps) - 1:
        ax.annotate("", xy=(i + 1.06, .5), xytext=(i + .90, .5),
                    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2))
fig.savefig(os.path.join(FIG, "interim_workflow.png"), bbox_inches="tight"); plt.close(fig)

print(json.dumps(out, indent=1, default=float))
