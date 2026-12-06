# -*- coding: utf-8 -*-
"""
QM 640 Capstone: Final Models, Hypothesis Tests, and Deployment Artefact
=========================================================================
Run from the repository root (after code/final_analysis.py has created the
SQLite database; the script will create it if it is missing):

    python code/final_models.py

Outputs
    results/final_results.json      all metrics and test statistics
    models/early_warning.joblib     deployed at-risk classifier + grade regressor
    figures/final_*.png             figures used in the final report
"""
import json
import os
import platform
import sqlite3
import sys
import time
import warnings
from contextlib import closing

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit,
                                     StratifiedGroupKFold, cross_validate)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import FEATURES, build_features, student_groups  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, FIG, RES, MOD = (os.path.join(BASE, d) for d in ("data", "figures", "results", "models"))
for d in (FIG, RES, MOD):
    os.makedirs(d, exist_ok=True)
RS = 42
OUT = {}
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
                     "font.family": "serif", "axes.titlesize": 10, "figure.autolayout": True})
BLUE, RED, GREEN, ORANGE, PURPLE, GREY = ("#2F5D8C", "#B5473A", "#4E8A5B", "#D08A2E",
                                          "#6B5B95", "#8C8C8C")

# ------------------------------------------------------------------ 1. data access (SQLite)
db = os.path.join(DATA, "student_performance.db")
if not os.path.exists(db):
    mat = pd.read_csv(os.path.join(DATA, "student-mat.csv")).assign(course="mathematics")
    por = pd.read_csv(os.path.join(DATA, "student-por.csv")).assign(course="portuguese")
    with closing(sqlite3.connect(db)) as con:
        pd.concat([mat, por], ignore_index=True).to_sql("students", con, index=False)
with closing(sqlite3.connect(db)) as con:
    df = pd.read_sql_query("SELECT * FROM students", con)
    sql_check = pd.read_sql_query(
        "SELECT course, COUNT(*) AS n, ROUND(AVG(G3), 2) AS mean_g3, "
        "SUM(CASE WHEN G3 < 10 THEN 1 ELSE 0 END) AS at_risk "
        "FROM students GROUP BY course", con)
OUT["data"] = {"n": len(df), "cols": df.shape[1], "sql_by_course": sql_check.to_dict("records")}

# ------------------------------------------------------------------ 2. preprocessing
groups = student_groups(df)
X = build_features(df)
y_reg = df["G3"].values.astype(float)
y_clf = (df["G3"] < 10).astype(int).values          # at risk of failing
OUT["data"].update({"unique_students": int(len(np.unique(groups))),
                    "at_risk_n": int(y_clf.sum()), "at_risk_pct": round(100 * y_clf.mean(), 1),
                    "n_features": len(FEATURES)})

# student-level 80/20 split (both records of a student stay on one side)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RS)
tr, te = next(gss.split(X, y_reg, groups))
Xtr, Xte, gtr = X.iloc[tr], X.iloc[te], groups[tr]
OUT["split"] = {"train": len(tr), "test": len(te),
                "train_students": int(len(np.unique(gtr))),
                "test_students": int(len(np.unique(groups[te]))),
                "train_at_risk_pct": round(100 * y_clf[tr].mean(), 1),
                "test_at_risk_pct": round(100 * y_clf[te].mean(), 1),
                "overlap_students": int(len(set(gtr) & set(groups[te])))}

# ------------------------------------------------------------------ 3. regression models (RQ3)
gkf = GroupKFold(n_splits=5)
reg_candidates = {
    "Baseline (mean)": (DummyRegressor(), None),
    "Linear regression": (LinearRegression(), None),
    "Random forest": (RandomForestRegressor(n_estimators=300, random_state=RS, n_jobs=-1),
                      {"max_features": [0.33, 0.5, 1.0], "min_samples_leaf": [3, 5, 10]}),
    "Gradient boosting": (HistGradientBoostingRegressor(random_state=RS),
                          {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [8, 15],
                           "min_samples_leaf": [20, 40]}),
    "Neural network (MLP)": (make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=2000, random_state=RS)),
        {"mlpregressor__alpha": [0.01, 0.1, 1.0]}),
}


def reg_metrics(y, p):
    return {"r2": round(float(r2_score(y, p)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(y, p))), 3),
            "mae": round(float(mean_absolute_error(y, p)), 3)}


reg_res, reg_fitted = {}, {}
for name, (est, grid) in reg_candidates.items():
    if grid:
        gs = GridSearchCV(est, grid, cv=gkf, scoring="neg_root_mean_squared_error", n_jobs=-1)
        gs.fit(Xtr, y_reg[tr], groups=gtr)
        model, params = gs.best_estimator_, gs.best_params_
    else:
        model, params = est.fit(Xtr, y_reg[tr]), {}
    cv = cross_validate(model, Xtr, y_reg[tr], groups=gtr, cv=gkf,
                        scoring=["neg_root_mean_squared_error", "r2"])
    reg_res[name] = {"train": reg_metrics(y_reg[tr], model.predict(Xtr)),
                     "test": reg_metrics(y_reg[te], model.predict(Xte)),
                     "cv_rmse": round(float(-cv["test_neg_root_mean_squared_error"].mean()), 3),
                     "cv_rmse_sd": round(float(cv["test_neg_root_mean_squared_error"].std()), 3),
                     "cv_r2": round(float(cv["test_r2"].mean()), 3),
                     "params": {k.split("__")[-1]: v for k, v in params.items()}}
    reg_fitted[name] = model
best_reg = min([k for k in reg_res if k != "Baseline (mean)"], key=lambda k: reg_res[k]["cv_rmse"])
OUT["regression"] = reg_res
OUT["best_regressor"] = best_reg

# full-sample OLS for the RQ3 F test
ols = LinearRegression().fit(X, y_reg)
r2_full = r2_score(y_reg, ols.predict(X))
n, p = X.shape
F = (r2_full / p) / ((1 - r2_full) / (n - p - 1))
OUT["rq3"] = {"r2": round(r2_full, 4), "adj_r2": round(1 - (1 - r2_full) * (n - 1) / (n - p - 1), 4),
              "F": round(F, 2), "df1": p, "df2": n - p - 1,
              "p": float(stats.f.sf(F, p, n - p - 1)),
              "std_coef": pd.Series(ols.coef_ * X.std().values / y_reg.std(), index=FEATURES)
              .sort_values(key=np.abs, ascending=False).head(8).round(3).to_dict()}

# ------------------------------------------------------------------ 4. at-risk classifiers
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS)
clf_candidates = {
    "Baseline (majority)": (DummyClassifier(strategy="most_frequent"), None),
    "Logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, class_weight="balanced")), {"logisticregression__C": [0.01, 0.1, 1.0]}),
    "Random forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                             random_state=RS, n_jobs=-1),
                      {"max_features": [0.33, 0.5], "min_samples_leaf": [3, 5, 10]}),
    "Gradient boosting": (HistGradientBoostingClassifier(class_weight="balanced", random_state=RS),
                          {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [8, 15],
                           "min_samples_leaf": [20, 40]}),
    "Neural network (MLP)": (make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=2000, random_state=RS)),
        {"mlpclassifier__alpha": [0.01, 0.1, 1.0]}),
}


def clf_metrics(y, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return {"accuracy": round(float(accuracy_score(y, pred)), 3),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
            "recall": round(float(recall_score(y, pred)), 3),
            "f1": round(float(f1_score(y, pred)), 3),
            "auc": round(float(roc_auc_score(y, prob)), 3) if len(np.unique(prob)) > 1 else 0.5}


clf_res, clf_fitted = {}, {}
for name, (est, grid) in clf_candidates.items():
    if grid:
        gs = GridSearchCV(est, grid, cv=sgkf, scoring="roc_auc", n_jobs=-1)
        gs.fit(Xtr, y_clf[tr], groups=gtr)
        model, params = gs.best_estimator_, gs.best_params_
    else:
        model, params = est.fit(Xtr, y_clf[tr]), {}
    cv = cross_validate(model, Xtr, y_clf[tr], groups=gtr, cv=sgkf, scoring=["roc_auc", "f1"])
    clf_res[name] = {"train": clf_metrics(y_clf[tr], model.predict_proba(Xtr)[:, 1]),
                     "test": clf_metrics(y_clf[te], model.predict_proba(Xte)[:, 1]),
                     "cv_auc": round(float(np.nan_to_num(cv["test_roc_auc"], nan=0.5).mean()), 3),
                     "cv_f1": round(float(cv["test_f1"].mean()), 3),
                     "params": {k.split("__")[-1]: v for k, v in params.items()}}
    clf_fitted[name] = model
best_clf = max([k for k in clf_res if not k.startswith("Baseline")], key=lambda k: clf_res[k]["cv_auc"])
best_model = clf_fitted[best_clf]
prob_te = best_model.predict_proba(Xte)[:, 1]
cm = confusion_matrix(y_clf[te], (prob_te >= 0.5).astype(int))
OUT["classification"] = clf_res
OUT["best_classifier"] = best_clf
OUT["confusion_matrix"] = cm.tolist()

# risk tiers on the test set (used by the deployed dashboard)
tiers = pd.cut(prob_te, [-0.01, 0.4, 0.7, 1.0], labels=["Low", "Medium", "High"])
tier_tab = pd.DataFrame({"tier": tiers, "fail": y_clf[te]}).groupby("tier", observed=False)["fail"].agg(["count", "mean"])
OUT["risk_tiers_test"] = {str(k): {"n": int(v["count"]), "fail_rate": round(float(v["mean"]), 3)}
                          for k, v in tier_tab.iterrows()}

# permutation importance of the best classifier (test set)
pi = permutation_importance(best_model, Xte, y_clf[te], scoring="roc_auc", n_repeats=20,
                            random_state=RS, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
OUT["permutation_importance"] = imp.head(10).round(4).to_dict()

# ------------------------------------------------------------------ 5. hypothesis tests
def two_prop(a, b):
    n1, n2, x1, x2 = len(a), len(b), a.sum(), b.sum()
    p1, p2, pp = x1 / n1, x2 / n2, (x1 + x2) / (n1 + n2)
    z = (p1 - p2) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return {"n1": int(n1), "n2": int(n2), "p1": round(p1, 4), "p2": round(p2, 4), "z": round(z, 3),
            "p": round(float(2 * stats.norm.sf(abs(z))), 4),
            "h": round(float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))), 3),
            "ci": [round(p1 - p2 - 1.96 * se, 4), round(p1 - p2 + 1.96 * se, 4)]}


def t_test(a, b):
    lev = stats.levene(a, b).pvalue
    t = stats.ttest_ind(a, b, equal_var=lev > 0.05)
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return {"n1": len(a), "n2": len(b), "m1": round(a.mean(), 2), "m2": round(b.mean(), 2),
            "sd1": round(a.std(), 2), "sd2": round(b.std(), 2), "levene_p": round(lev, 3),
            "t": round(float(t.statistic), 3), "df": round(float(t.df), 1),
            "p": float(t.pvalue), "d": round(float((a.mean() - b.mean()) / sp), 3)}


hp = (df["G3"] >= 15).astype(int)
tests = {}
for label, mask in {"all": np.ones(len(df), bool), "excl_zero": (df["G3"] > 0).values}.items():
    d = df[mask]
    h = hp[mask]
    tests[label] = {
        "rq1": two_prop(h[d["famsup"] == "yes"], h[d["famsup"] == "no"]),
        "rq2": t_test(d.loc[d["studytime"] >= 3, "G3"], d.loc[d["studytime"] == 1, "G3"]),
    }
    groups_st = [d.loc[d["studytime"] == k, "G3"] for k in (1, 2, 3, 4)]
    fa = stats.f_oneway(*groups_st)
    ss_b = sum(len(g) * (g.mean() - d["G3"].mean()) ** 2 for g in groups_st)
    ss_t = ((d["G3"] - d["G3"].mean()) ** 2).sum()
    tests[label]["rq2_anova"] = {"F": round(float(fa.statistic), 2), "p": float(fa.pvalue),
                                 "eta2": round(float(ss_b / ss_t), 3)}
# RQ1 by course
tests["rq1_by_course"] = {c: two_prop(hp[df["course"] == c][df.loc[df["course"] == c, "famsup"] == "yes"],
                                      hp[df["course"] == c][df.loc[df["course"] == c, "famsup"] == "no"])
                          for c in ("mathematics", "portuguese")}
# regression sensitivity without zero grades (same split, zero rows removed)
nz_tr, nz_te = tr[df["G3"].values[tr] > 0], te[df["G3"].values[te] > 0]
sens = {}
for name in ("Linear regression", best_reg):
    mdl = reg_fitted[name]
    m2 = type(mdl)(**mdl.get_params()) if not hasattr(mdl, "steps") else mdl
    m2.fit(X.iloc[nz_tr], y_reg[nz_tr])
    sens[name] = reg_metrics(y_reg[nz_te], m2.predict(X.iloc[nz_te]))
tests["regression_excl_zero"] = sens

# RQ4 clustering
cvars = ["studytime", "failures", "famrel", "freetime", "goout", "Dalc", "Walc",
         "absences", "Medu", "Fedu", "health", "age"]
Z = StandardScaler().fit_transform(df[cvars])
sil = {k: round(float(silhouette_score(Z, KMeans(k, random_state=RS, n_init=10).fit_predict(Z))), 3)
       for k in range(2, 7)}
km = KMeans(2, random_state=RS, n_init=10).fit(Z)
lab = km.labels_
hc = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(Z)
first = ~pd.Series(groups).duplicated().values           # one record per unique student
Zu = StandardScaler().fit_transform(df.loc[first, cvars])
lab_u = KMeans(2, random_state=RS, n_init=10).fit_predict(Zu)
g0, g1 = df.loc[lab == 0, "G3"], df.loc[lab == 1, "G3"]
wt = stats.ttest_ind(g0, g1, equal_var=False)
prof = df.assign(cluster=lab).groupby("cluster")[["G3", "studytime", "failures", "Dalc", "Walc",
                                                   "absences", "goout", "Medu"]].mean().round(2)
tests["rq4"] = {"silhouette": sil, "sizes": np.bincount(lab).tolist(),
                "welch_t": round(float(wt.statistic), 2), "welch_df": round(float(wt.df), 1),
                "p": float(wt.pvalue),
                "d": round(float((g0.mean() - g1.mean()) / np.sqrt((g0.var() + g1.var()) / 2)), 3),
                "ari_kmeans_vs_ward": round(float(adjusted_rand_score(lab, hc)), 3),
                "ari_full_vs_unique": round(float(adjusted_rand_score(lab[first], lab_u)), 3),
                "at_risk_rate_by_cluster": df.assign(c=lab, r=y_clf).groupby("c")["r"].mean().round(3).tolist(),
                "profiles": prof.to_dict("index")}
OUT["tests"] = tests

# ------------------------------------------------------------------ 6. deployment artefact
final_reg = reg_fitted[best_reg]
joblib.dump({"classifier": best_model, "classifier_name": best_clf,
             "regressor": final_reg, "regressor_name": best_reg,
             "features": FEATURES, "tiers": {"high": 0.7, "medium": 0.4},
             "trained_on": "UCI Student Performance (2005-2006), student-level 80/20 split",
             "test_auc": clf_res[best_clf]["test"]["auc"]},
            os.path.join(MOD, "early_warning.joblib"))

# sample of "new term" students for demonstrating the scoring tool (grades removed)
sample = df.iloc[te].drop(columns=["G1", "G2", "G3"]).sample(25, random_state=RS)
sample.insert(0, "student_ref", [f"S{i:03d}" for i in range(1, 26)])
sample.to_csv(os.path.join(DATA, "sample_new_students.csv"), index=False)

OUT["environment"] = {"python": platform.python_version(), "platform": platform.platform(),
                      "processor": platform.processor(), "runtime_sec": round(time.time() - T0, 1)}
with open(os.path.join(RES, "final_results.json"), "w") as f:
    json.dump(OUT, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# ------------------------------------------------------------------ 7. figures
# 7a architecture / workflow diagram with legend
stages = [("Data Source", "UCI CSV files\n-> SQLite DB\n(SQL access)", BLUE),
          ("Preprocessing", "type checks, outliers,\nzero-grade flag,\nencoding, scaling", GREEN),
          ("EDA", "summaries,\ncorrelations,\ngroup plots", GREEN),
          ("Feature\nEngineering", "26 start-of-year\nfeatures; G1/G2\nexcluded (leakage)", GREEN),
          ("Model", "tests, regression,\nRF, boosting, MLP,\nk-means", ORANGE),
          ("Evaluation", "student-level split,\ngrouped CV,\nAUC / RMSE", ORANGE),
          ("Deployment", "batch scoring +\nHTML risk\ndashboard", PURPLE)]
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.set_xlim(0, 7); ax.set_ylim(-0.55, 1.15); ax.axis("off")
for i, (h, b, col) in enumerate(stages):
    ax.add_patch(plt.Rectangle((i + .07, .12), .82, .86, fc=col, ec="black", lw=.8, alpha=.9))
    ax.text(i + .48, .80, h, ha="center", va="center", color="white", weight="bold", fontsize=9)
    ax.text(i + .48, .40, b, ha="center", va="center", color="white", fontsize=7.2)
    if i < 6:
        ax.annotate("", xy=(i + 1.07, .55), xytext=(i + .89, .55),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2))
ax.plot([6.48, 6.48, 0.48], [0.12, -0.15, -0.15], color=GREY, lw=1.2, ls="--")
ax.annotate("", xy=(0.48, 0.12), xytext=(0.48, -0.15),
            arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
ax.text(3.5, -0.32, "Feedback loop: each new term's records and outcomes are appended to the "
        "database and the models are retrained", ha="center", fontsize=7.5, color="#444444")
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=BLUE, label="Data layer"), Patch(color=GREEN, label="Data preparation"),
                   Patch(color=ORANGE, label="Modelling and evaluation"),
                   Patch(color=PURPLE, label="Deployment / user layer")],
          loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=False, fontsize=8)
fig.savefig(os.path.join(FIG, "final_architecture.png"), bbox_inches="tight"); plt.close(fig)

# 7b ROC curves (test set)
fig, ax = plt.subplots(figsize=(5.2, 4.0))
cols = [GREY, BLUE, GREEN, ORANGE, PURPLE]
for (name, mdl), col in zip(clf_fitted.items(), cols):
    pr = mdl.predict_proba(Xte)[:, 1]
    if name.startswith("Baseline"):
        continue
    fpr, tpr, _ = roc_curve(y_clf[te], pr)
    ax.plot(fpr, tpr, color=col, lw=2 if name == best_clf else 1.2,
            label=f"{name} (AUC = {roc_auc_score(y_clf[te], pr):.2f})")
ax.plot([0, 1], [0, 1], ls="--", color=GREY, label="Chance (AUC = 0.50)")
ax.set_xlabel("False positive rate (1 - specificity)"); ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves on the held-out test set (at-risk: G3 < 10)")
ax.legend(fontsize=7.5, loc="lower right", frameon=False)
fig.savefig(os.path.join(FIG, "final_roc.png")); plt.close(fig)

# 7c confusion matrix of best classifier
fig, ax = plt.subplots(figsize=(3.8, 3.3))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted\nnot at risk", "Predicted\nat risk"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual\nnot at risk", "Actual\nat risk"])
ax.set_title(f"{best_clf}, threshold 0.5")
fig.savefig(os.path.join(FIG, "final_confusion.png")); plt.close(fig)

# 7d train vs test comparison
names = [k for k in reg_res]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
x = np.arange(len(names))
axes[0].bar(x - .2, [reg_res[k]["train"]["rmse"] for k in names], .4, color=BLUE, label="Train")
axes[0].bar(x + .2, [reg_res[k]["test"]["rmse"] for k in names], .4, color=RED, label="Test")
short = ["Baseline", "Linear /\nlogistic", "Random\nforest", "Gradient\nboosting", "Neural\nnet (MLP)"]
axes[0].set_xticks(x); axes[0].set_xticklabels(short, fontsize=7.5)
axes[0].set_ylabel("RMSE (grade points)"); axes[0].set_title("Grade regression: RMSE")
axes[0].legend(frameon=False, fontsize=8)
cn = [k for k in clf_res]
axes[1].bar(x - .2, [clf_res[k]["train"]["auc"] for k in cn], .4, color=BLUE, label="Train")
axes[1].bar(x + .2, [clf_res[k]["test"]["auc"] for k in cn], .4, color=RED, label="Test")
axes[1].set_xticks(x); axes[1].set_xticklabels(short, fontsize=7.5)
axes[1].set_ylabel("AUC"); axes[1].set_ylim(0.4, 1.05); axes[1].set_title("At-risk classifier: AUC")
axes[1].legend(frameon=False, fontsize=8)
fig.savefig(os.path.join(FIG, "final_train_test.png")); plt.close(fig)

# 7e permutation importance
top = imp.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.barh(top.index, top.values, color=BLUE,
        xerr=pd.Series(pi.importances_std, index=FEATURES)[top.index].values, capsize=2)
ax.set_xlabel("Mean drop in test AUC when the feature is shuffled")
ax.set_title(f"Permutation importance: {best_clf}")
fig.savefig(os.path.join(FIG, "final_importance.png")); plt.close(fig)

# 7f risk tiers
fig, ax = plt.subplots(figsize=(5.0, 3.0))
tt = OUT["risk_tiers_test"]
ax.bar(list(tt), [tt[k]["fail_rate"] * 100 for k in tt], color=[GREEN, ORANGE, RED])
for i, k in enumerate(tt):
    ax.text(i, tt[k]["fail_rate"] * 100 + 2, f"{tt[k]['fail_rate']*100:.0f}%\n(n = {tt[k]['n']})",
            ha="center", fontsize=8)
ax.set_ylim(0, 105); ax.set_ylabel("Actual failure rate (%)")
ax.set_xlabel("Predicted risk tier"); ax.set_title("Observed failure rate by risk tier (test set)")
fig.savefig(os.path.join(FIG, "final_risk_tiers.png")); plt.close(fig)

print(json.dumps(OUT, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
