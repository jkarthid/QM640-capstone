# -*- coding: utf-8 -*-
"""
QM 640 Capstone: Final Analysis
================================
Complete analysis for the QM 640 Data Analytics Capstone final report.
Walsh College, Fall 2026. Author: Jayakarthi D. Mentor: Dr. Javed.

Adds beyond the interim analysis:
- SQLite database setup and SQL data access
- Train/test split, 5-fold cross-validation, out-of-sample metrics
- Logistic regression for the binary high-performer outcome (ROC, confusion matrix)
- Cluster stability assessment across seeds and k
- Full figure set for the final report
"""

import json
import os
import sqlite3
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score,
                             recall_score, roc_auc_score, roc_curve,
                             silhouette_score, adjusted_rand_score)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
FIG = os.path.join(BASE, "figures")
RES = os.path.join(BASE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

RANDOM_STATE = 42
results = {}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9, "figure.autolayout": True,
})

# ============================================================
# 1. DATA LOADING + DATABASE SETUP
# ============================================================
print("=" * 64)
print("1. DATA LOADING AND DATABASE SETUP")
print("=" * 64)

df_mat = pd.read_csv(os.path.join(DATA, "student-mat.csv"))
df_por = pd.read_csv(os.path.join(DATA, "student-por.csv"))
df_mat["course"] = "mathematics"
df_por["course"] = "portuguese"
df = pd.concat([df_mat, df_por], ignore_index=True)

print(f"Mathematics students : {len(df_mat)}")
print(f"Portuguese students  : {len(df_por)}")
print(f"Combined dataset     : {df.shape[0]} rows x {df.shape[1]} columns")

# SQLite database setup
db_path = os.path.join(DATA, "student_performance.db")
if os.path.exists(db_path):
    os.remove(db_path)
conn = sqlite3.connect(db_path)
df.to_sql("students", conn, if_exists="replace", index=False)
conn.commit()

# Data access via SQL
df_sql = pd.read_sql_query("SELECT * FROM students", conn)
n_high_sql = pd.read_sql_query(
    "SELECT COUNT(*) AS n FROM students WHERE G3 >= 15", conn).iloc[0, 0]
conn.close()

print(f"SQLite database     : {db_path}")
print(f"Table 'students'    : {df_sql.shape[0]} rows x {df_sql.shape[1]} columns")
print(f"SQL check (G3 >= 15): {n_high_sql} high performers")

results["data"] = {
    "n_mat": int(len(df_mat)), "n_por": int(len(df_por)),
    "n_total": int(df.shape[0]), "n_vars": int(df.shape[1]),
    "db_path": "data/student_performance.db",
    "sql_high_performers": int(n_high_sql),
}

# ============================================================
# 2. PREPROCESSING
# ============================================================
print("\n" + "=" * 64)
print("2. PREPROCESSING")
print("=" * 64)

missing = int(df.isnull().sum().sum())
duplicates = int(df.duplicated().sum())
print(f"Missing values : {missing}")
print(f"Duplicate rows : {duplicates}")

# Derived outcomes / groups
df["high_performer"] = (df["G3"] >= 15).astype(int)
df["high_study"] = (df["studytime"] >= 3).astype(int)
df["low_study"] = (df["studytime"] <= 1).astype(int)

# Binary encodings
binary_map = {
    "school": ("school_gp", "GP"), "sex": ("sex_male", "M"),
    "address": ("address_urban", "U"), "famsize": ("famsize_le3", "LE3"),
    "Pstatus": ("pstatus_together", "T"), "schoolsup": ("schoolsup_yes", "yes"),
    "famsup": ("famsup_yes", "yes"), "paid": ("paid_yes", "yes"),
    "activities": ("activities_yes", "yes"), "nursery": ("nursery_yes", "yes"),
    "higher": ("higher_yes", "yes"), "internet": ("internet_yes", "yes"),
    "romantic": ("romantic_yes", "yes"),
}
for col, (new_col, true_val) in binary_map.items():
    df[new_col] = (df[col] == true_val).astype(int)

# Outlier treatment: cap absences at 99th percentile (sensitivity)
absences_p99 = float(df["absences"].quantile(0.99))
df["absences_capped"] = df["absences"].clip(upper=absences_p99)
print(f"Absences 99th percentile cap : {absences_p99:.2f}")

# Predictor sets
numeric_preds = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures",
                 "famrel", "freetime", "goout", "Dalc", "Walc", "absences"]
binary_preds = [v[0] for v in binary_map.values()]
nominal_preds = ["Mjob", "Fjob", "reason", "guardian"]
cluster_vars = ["studytime", "failures", "famrel", "freetime", "goout",
                "Dalc", "Walc", "absences", "Medu", "Fedu", "health", "age"]

results["preprocessing"] = {
    "missing": missing, "duplicates": duplicates,
    "absences_p99": round(absences_p99, 2),
    "numeric_preds": numeric_preds, "binary_preds": binary_preds,
    "nominal_preds": nominal_preds, "cluster_vars": cluster_vars,
}

# ============================================================
# 3. EDA
# ============================================================
print("\n" + "=" * 64)
print("3. EXPLORATORY DATA ANALYSIS")
print("=" * 64)

desc = df[["G3", "G1", "G2", "absences", "studytime", "failures",
           "Dalc", "Walc", "health", "famrel", "age"]].describe().round(2)
print(desc)
results["eda"] = {
    "G3_mean": round(float(df["G3"].mean()), 2),
    "G3_sd": round(float(df["G3"].std()), 2),
    "G3_min": int(df["G3"].min()), "G3_max": int(df["G3"].max()),
    "high_performer_pct": round(float(df["high_performer"].mean() * 100), 1),
    "absences_mean": round(float(df["absences"].mean()), 2),
    "absences_sd": round(float(df["absences"].std()), 2),
    "studytime_mean": round(float(df["studytime"].mean()), 2),
    "failures_mean": round(float(df["failures"].mean()), 2),
}

# Figure 1: G3 distribution
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.hist(df["G3"], bins=range(0, 22), color="#4C72B0", edgecolor="white")
ax.axvline(df["G3"].mean(), color="#C44E52", ls="--",
           label=f"Mean = {df['G3'].mean():.2f}")
ax.set_xlabel("Final grade (G3)"); ax.set_ylabel("Number of students")
ax.set_title("Distribution of Final Grade (G3)")
ax.legend(); fig.savefig(os.path.join(FIG, "fig1_g3_dist.png")); plt.close(fig)

# Figure 2: G3 by study time
fig, ax = plt.subplots(figsize=(6.2, 3.4))
df.boxplot(column="G3", by="studytime", ax=ax, grid=False)
ax.set_xlabel("Weekly study time (1 = <2 h, 4 = >10 h)")
ax.set_ylabel("Final grade (G3)")
ax.set_title("Final Grade by Weekly Study Time")
fig.suptitle(""); fig.savefig(os.path.join(FIG, "fig2_studytime_box.png")); plt.close(fig)

# Figure 3: G3 by family support
fig, ax = plt.subplots(figsize=(5.4, 3.4))
means = df.groupby("famsup")["G3"].mean()
ax.bar(means.index, means.values, color=["#55A868", "#C44E52"])
ax.set_xlabel("Family educational support"); ax.set_ylabel("Mean final grade (G3)")
ax.set_title("Mean Final Grade by Family Educational Support")
for i, v in enumerate(means.values):
    ax.text(i, v + 0.1, f"{v:.2f}", ha="center")
fig.savefig(os.path.join(FIG, "fig3_famsup_bar.png")); plt.close(fig)

# Figure 4: correlation heatmap
corr_cols = numeric_preds + ["G3"]
corr = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(6.4, 5.2))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_cols))); ax.set_yticks(range(len(corr_cols)))
ax.set_xticklabels(corr_cols, rotation=90); ax.set_yticklabels(corr_cols)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                fontsize=6, color="black")
fig.colorbar(im, fraction=0.046, pad=0.04)
ax.set_title("Correlation Matrix of Predictors and Final Grade (G3)")
fig.savefig(os.path.join(FIG, "fig4_corr_heatmap.png")); plt.close(fig)

# ============================================================
# 4. RQ1: TWO-PROPORTION Z-TEST
# ============================================================
print("\n" + "=" * 64)
print("4. RQ1: TWO-PROPORTION Z-TEST")
print("=" * 64)

g1 = df[df["famsup"] == "yes"]["high_performer"]
g2 = df[df["famsup"] == "no"]["high_performer"]
n1, n2 = len(g1), len(g2)
p1, p2 = g1.mean(), g2.mean()
p_pool = (g1.sum() + g2.sum()) / (n1 + n2)
se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
z_stat = (p1 - p2) / se
p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))
h = 2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))
se_diff = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
ci_low, ci_high = (p1 - p2) - 1.96 * se_diff, (p1 - p2) + 1.96 * se_diff

print(f"famsup=yes : n={n1}, p={p1:.4f}")
print(f"famsup=no  : n={n2}, p={p2:.4f}")
print(f"z = {z_stat:.4f}, p = {p_val:.4f}, Cohen's h = {h:.4f}")
print(f"95% CI for difference: [{ci_low:.4f}, {ci_high:.4f}]")

results["rq1"] = {
    "n1": int(n1), "n2": int(n2), "p1": round(float(p1), 4),
    "p2": round(float(p2), 4), "z": round(float(z_stat), 4),
    "p": round(float(p_val), 4), "h": round(float(h), 4),
    "ci": [round(float(ci_low), 4), round(float(ci_high), 4)],
    "significant": bool(p_val < 0.05),
}

# ============================================================
# 5. RQ2: INDEPENDENT SAMPLES T-TEST
# ============================================================
print("\n" + "=" * 64)
print("5. RQ2: INDEPENDENT SAMPLES T-TEST")
print("=" * 64)

hi = df[df["high_study"] == 1]["G3"]
lo = df[df["low_study"] == 1]["G3"]
lev_stat, lev_p = stats.levene(hi, lo)
t_stat, t_p = stats.ttest_ind(hi, lo, equal_var=(lev_p > 0.05))
pooled_std = np.sqrt(((len(hi) - 1) * hi.var() + (len(lo) - 1) * lo.var()) /
                     (len(hi) + len(lo) - 2))
d = (hi.mean() - lo.mean()) / pooled_std
se_mean = np.sqrt(hi.var() / len(hi) + lo.var() / len(lo))
df_welch = (hi.var() / len(hi) + lo.var() / len(lo)) ** 2 / (
    (hi.var() / len(hi)) ** 2 / (len(hi) - 1) + (lo.var() / len(lo)) ** 2 / (len(lo) - 1))
t_ci_low = (hi.mean() - lo.mean()) - stats.t.ppf(0.975, df_welch) * se_mean
t_ci_high = (hi.mean() - lo.mean()) + stats.t.ppf(0.975, df_welch) * se_mean

print(f"High study : n={len(hi)}, mean={hi.mean():.2f}, sd={hi.std():.2f}")
print(f"Low study  : n={len(lo)}, mean={lo.mean():.2f}, sd={lo.std():.2f}")
print(f"Levene p={lev_p:.4f}; t={t_stat:.4f}, p={t_p:.6f}, d={d:.4f}")
print(f"95% CI for mean difference: [{t_ci_low:.4f}, {t_ci_high:.4f}]")

results["rq2"] = {
    "n_high": int(len(hi)), "n_low": int(len(lo)),
    "mean_high": round(float(hi.mean()), 2), "sd_high": round(float(hi.std()), 2),
    "mean_low": round(float(lo.mean()), 2), "sd_low": round(float(lo.std()), 2),
    "levene_p": round(float(lev_p), 4), "t": round(float(t_stat), 4),
    "p": round(float(t_p), 6), "d": round(float(d), 4),
    "ci": [round(float(t_ci_low), 4), round(float(t_ci_high), 4)],
    "significant": bool(t_p < 0.05),
}

# ============================================================
# 6. RQ3: REGRESSION WITH VALIDATION + CLASSIFIER
# ============================================================
print("\n" + "=" * 64)
print("6. RQ3: REGRESSION (TRAIN/TEST + CV) AND CLASSIFIER")
print("=" * 64)

# Feature matrices
X_A = df[numeric_preds].copy()
X_B = df[numeric_preds + binary_preds].copy()
X_C = pd.concat([X_B, pd.get_dummies(df[nominal_preds], drop_first=True)], axis=1)
X_C = X_C.astype(float)
y = df["G3"].values

X_sets = {"A_numeric": X_A, "B_numeric_binary": X_B, "C_full": X_C}

def evaluate_reg(X, y, name):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE)
    model = LinearRegression()
    model.fit(X_tr, y_tr)
    pred_tr = model.predict(X_tr)
    pred_te = model.predict(X_te)
    # 5-fold shuffled CV on full data
    cv = cross_validate(LinearRegression(), X, y,
                        cv=KFold(n_splits=5, shuffle=True,
                                  random_state=RANDOM_STATE),
                        scoring=["r2", "neg_root_mean_squared_error",
                                 "neg_mean_absolute_error"])
    out = {
        "name": name,
        "n_features": int(X.shape[1]),
        "train_r2": round(float(r2_score(y_tr, pred_tr)), 4),
        "test_r2": round(float(r2_score(y_te, pred_te)), 4),
        "train_rmse": round(float(np.sqrt(mean_squared_error(y_tr, pred_tr))), 4),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_te, pred_te))), 4),
        "train_mae": round(float(mean_absolute_error(y_tr, pred_tr)), 4),
        "test_mae": round(float(mean_absolute_error(y_te, pred_te)), 4),
        "cv_r2_mean": round(float(cv["test_r2"].mean()), 4),
        "cv_r2_sd": round(float(cv["test_r2"].std()), 4),
        "cv_rmse_mean": round(float(-cv["test_neg_root_mean_squared_error"].mean()), 4),
        "cv_rmse_sd": round(float(cv["test_neg_root_mean_squared_error"].std()), 4),
        "cv_mae_mean": round(float(-cv["test_neg_mean_absolute_error"].mean()), 4),
    }
    return out, model, X_tr, X_te, y_tr, y_te

reg_results = []
fitted = {}
for name, X in X_sets.items():
    out, model, X_tr, X_te, y_tr, y_te = evaluate_reg(X, y, name)
    reg_results.append(out)
    fitted[name] = (model, X, X_tr, X_te, y_tr, y_te)
    print(f"{name}: train R2={out['train_r2']}, test R2={out['test_r2']}, "
          f"test RMSE={out['test_rmse']}, CV R2={out['cv_r2_mean']}")

# Baseline mean-only model
X_tr, X_te, y_tr, y_te = train_test_split(
    X_A, y, test_size=0.20, random_state=RANDOM_STATE)
baseline_pred = np.full_like(y_te, y_tr.mean())
baseline = {
    "name": "Baseline_mean_only", "n_features": 0,
    "train_r2": 0.0, "test_r2": round(float(r2_score(y_te, baseline_pred)), 4),
    "train_rmse": round(float(np.sqrt(np.mean((y_tr - y_tr.mean()) ** 2))), 4),
    "test_rmse": round(float(np.sqrt(mean_squared_error(y_te, baseline_pred))), 4),
    "train_mae": round(float(np.mean(np.abs(y_tr - y_tr.mean()))), 4),
    "test_mae": round(float(mean_absolute_error(y_te, baseline_pred)), 4),
}
reg_results.insert(0, baseline)

# Full-sample fit of best model for coefficients/diagnostics
# (best = highest cross-validated R2 among the non-baseline candidates)
best_name = max([m for m in reg_results if m["name"] != "Baseline_mean_only"],
                key=lambda m: m["cv_r2_mean"])["name"]
best_model, best_X, _, _, _, _ = fitted[best_name]
best_model_full = LinearRegression().fit(best_X, y)
y_pred_full = best_model_full.predict(best_X)
resid = y - y_pred_full
r2_full = r2_score(y, y_pred_full)
adj_r2_full = 1 - (1 - r2_full) * (len(y) - 1) / (len(y) - best_X.shape[1] - 1)
f_full = (r2_full / best_X.shape[1]) / ((1 - r2_full) / (len(y) - best_X.shape[1] - 1))
f_p_full = 1 - stats.f.cdf(f_full, best_X.shape[1], len(y) - best_X.shape[1] - 1)

# Standardized coefficients (feature importance)
sd_y = y.std()
std_coefs = best_model_full.coef_ * best_X.std() / sd_y
coef_df = pd.DataFrame({
    "feature": best_X.columns,
    "coefficient": best_model_full.coef_,
    "std_coefficient": std_coefs,
}).sort_values("std_coefficient", key=np.abs, ascending=False)

print(f"\nBest model ({best_name}): full-sample R2={r2_full:.4f}, "
      f"adj R2={adj_r2_full:.4f}, F={f_full:.2f}, p={f_p_full:.3e}")
print(coef_df.head(10).to_string(index=False))

# Residual diagnostics
shapiro_stat, shapiro_p = stats.shapiro(resid)
dw = np.sum(np.diff(resid) ** 2) / np.sum(resid ** 2)  # Durbin-Watson
print(f"Shapiro-Wilk: W={shapiro_stat:.4f}, p={shapiro_p:.3e}; "
      f"Durbin-Watson={dw:.3f}")

results["rq3"] = {
    "models": reg_results,
    "best_model": best_name,
    "full_r2": round(float(r2_full), 4),
    "full_adj_r2": round(float(adj_r2_full), 4),
    "full_f": round(float(f_full), 2),
    "full_f_p": float(f_p_full),
    "rmse_full": round(float(np.sqrt(np.mean(resid ** 2))), 4),
    "mae_full": round(float(np.mean(np.abs(resid))), 4),
    "shapiro_w": round(float(shapiro_stat), 4),
    "shapiro_p": float(shapiro_p),
    "durbin_watson": round(float(dw), 3),
    "top_features": coef_df.head(8).to_dict("records"),
}

# Figure 8: model performance comparison
fig, ax = plt.subplots(figsize=(6.4, 3.6))
names = [m["name"].replace("_", " ") for m in reg_results]
test_r2 = [m["test_r2"] for m in reg_results]
test_rmse = [m["test_rmse"] for m in reg_results]
x = np.arange(len(names))
ax.bar(x - 0.2, test_r2, width=0.4, label="Test R2", color="#4C72B0")
ax2 = ax.twinx()
ax2.bar(x + 0.2, test_rmse, width=0.4, label="Test RMSE", color="#C44E52")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right")
ax.set_ylabel("Test R2"); ax2.set_ylabel("Test RMSE")
ax.set_title("Out-of-Sample Performance by Model")
ax.legend(loc="upper left"); ax2.legend(loc="upper right")
fig.savefig(os.path.join(FIG, "fig8_model_performance.png")); plt.close(fig)

# Figure 10: feature importance (standardized coefficients)
top = coef_df.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
colors = ["#C44E52" if v < 0 else "#4C72B0" for v in top["std_coefficient"]]
ax.barh(top["feature"], top["std_coefficient"], color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Standardized coefficient (beta)")
ax.set_title("Feature Importance in the Final Regression Model (RQ3)")
fig.savefig(os.path.join(FIG, "fig10_feature_importance.png")); plt.close(fig)

# Figure 11: residual diagnostics
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
axes[0].scatter(y_pred_full, resid, s=8, alpha=0.5, color="#4C72B0")
axes[0].axhline(0, color="#C44E52", ls="--")
axes[0].set_xlabel("Fitted values"); axes[0].set_ylabel("Residuals")
axes[0].set_title("Residuals vs Fitted")
stats.probplot(resid, dist="norm", plot=axes[1])
axes[1].set_title("Normal Q-Q Plot")
axes[2].hist(resid, bins=30, color="#55A868", edgecolor="white")
axes[2].set_xlabel("Residuals"); axes[2].set_ylabel("Frequency")
axes[2].set_title("Residual Distribution")
fig.savefig(os.path.join(FIG, "fig11_residuals.png")); plt.close(fig)

# ---- Logistic regression for high_performer (ROC / confusion matrix) ----
print("\n--- Logistic regression classifier (high performer) ---")
X_clf = X_C.values
y_clf = df["high_performer"].values
X_tr, X_te, y_tr, y_te = train_test_split(
    X_clf, y_clf, test_size=0.20, random_state=RANDOM_STATE, stratify=y_clf)
scaler = StandardScaler().fit(X_tr)
clf = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
clf.fit(scaler.transform(X_tr), y_tr)
proba = clf.predict_proba(scaler.transform(X_te))[:, 1]
pred = clf.predict(scaler.transform(X_te))
acc = accuracy_score(y_te, pred)
prec = precision_score(y_te, pred)
rec = recall_score(y_te, pred)
f1 = f1_score(y_te, pred)
auc = roc_auc_score(y_te, proba)
cm = confusion_matrix(y_te, pred)
fpr, tpr, _ = roc_curve(y_te, proba)
print(f"Accuracy={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}, "
      f"F1={f1:.4f}, AUC={auc:.4f}")
print("Confusion matrix:\n", cm)

results["classifier"] = {
    "accuracy": round(float(acc), 4), "precision": round(float(prec), 4),
    "recall": round(float(rec), 4), "f1": round(float(f1), 4),
    "auc": round(float(auc), 4),
    "cm": cm.tolist(),
}

# Figure 9: ROC + confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
axes[0].plot(fpr, tpr, color="#4C72B0", lw=2, label=f"AUC = {auc:.3f}")
axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
axes[0].set_title("ROC Curve"); axes[0].legend(loc="lower right")
im = axes[1].imshow(cm, cmap="Blues")
axes[1].set_xticks([0, 1]); axes[1].set_yticks([0, 1])
axes[1].set_xticklabels(["Not high", "High"]); axes[1].set_yticklabels(["Not high", "High"])
axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual")
axes[1].set_title("Confusion Matrix")
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
fig.savefig(os.path.join(FIG, "fig9_roc_confusion.png")); plt.close(fig)

# ============================================================
# 7. RQ4: K-MEANS CLUSTERING WITH STABILITY
# ============================================================
print("\n" + "=" * 64)
print("7. RQ4: K-MEANS CLUSTERING WITH STABILITY")
print("=" * 64)

X_clu = df[cluster_vars].values
X_scaled = StandardScaler().fit_transform(X_clu)

seeds = [42, 0, 7, 123, 2024]
k_range = range(2, 7)
stab_rows = []
sil_by_k = {}
ari_by_k = {}
for k in k_range:
    sils, aris = [], []
    labels_ref = None
    for s in seeds:
        km = KMeans(n_clusters=k, random_state=s, n_init=10)
        lab = km.fit_predict(X_scaled)
        sils.append(silhouette_score(X_scaled, lab))
        if s == seeds[0]:
            labels_ref = lab
        else:
            aris.append(adjusted_rand_score(labels_ref, lab))
    sil_by_k[k] = sils
    ari_by_k[k] = aris
    stab_rows.append({
        "k": int(k),
        "silhouette_mean": round(float(np.mean(sils)), 4),
        "silhouette_sd": round(float(np.std(sils)), 4),
        "ari_mean": round(float(np.mean(aris)), 4),
        "ari_sd": round(float(np.std(aris)), 4),
    })
    print(f"k={k}: silhouette={np.mean(sils):.4f} (sd {np.std(sils):.4f}), "
          f"ARI={np.mean(aris):.4f} (sd {np.std(aris):.4f})")

best_k = max(stab_rows, key=lambda r: r["silhouette_mean"])["k"]
print(f"Selected k = {best_k}")

km_final = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
df["cluster"] = km_final.fit_predict(X_scaled)
profiles = []
for c in range(best_k):
    sub = df[df["cluster"] == c]
    profiles.append({
        "cluster": int(c), "n": int(len(sub)),
        "G3_mean": round(float(sub["G3"].mean()), 2),
        "studytime": round(float(sub["studytime"].mean()), 2),
        "failures": round(float(sub["failures"].mean()), 2),
        "Dalc": round(float(sub["Dalc"].mean()), 2),
        "Walc": round(float(sub["Walc"].mean()), 2),
        "famrel": round(float(sub["famrel"].mean()), 2),
        "absences": round(float(sub["absences"].mean()), 2),
    })
    print(f"Cluster {c} (n={len(sub)}): G3={sub['G3'].mean():.2f}, "
          f"studytime={sub['studytime'].mean():.2f}, "
          f"Dalc={sub['Dalc'].mean():.2f}, Walc={sub['Walc'].mean():.2f}, "
          f"failures={sub['failures'].mean():.2f}")

results["rq4"] = {
    "stability": stab_rows, "best_k": int(best_k),
    "silhouette_best": round(float(max(r["silhouette_mean"] for r in stab_rows)), 4),
    "profiles": profiles,
}

# Figure 5: elbow + silhouette
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
ks = list(k_range)
axes[0].plot(ks, [r["silhouette_mean"] for r in stab_rows], "o-", color="#4C72B0")
axes[0].set_xlabel("Number of clusters (k)"); axes[0].set_ylabel("Silhouette score")
axes[0].set_title("Silhouette by k")
axes[0].axvline(best_k, color="#C44E52", ls="--", lw=1)
axes[1].bar([str(r["k"]) for r in stab_rows],
            [r["ari_mean"] for r in stab_rows], color="#55A868")
axes[1].set_xlabel("Number of clusters (k)")
axes[1].set_ylabel("Adjusted Rand Index (stability)")
axes[1].set_title("Cluster Stability Across Seeds")
fig.savefig(os.path.join(FIG, "fig5_elbow_sil.png")); plt.close(fig)

# Figure 6: cluster profiles
fig, ax = plt.subplots(figsize=(6.6, 3.8))
prof_df = pd.DataFrame(profiles)
prof_df.set_index("cluster")[["G3_mean", "studytime", "Dalc", "Walc", "failures"]].plot(
    kind="bar", ax=ax, color=["#4C72B0", "#55A868", "#C44E52", "#DD8452", "#8172B3"])
ax.set_xlabel("Cluster"); ax.set_ylabel("Mean value")
ax.set_title("Cluster Profiles (k = %d)" % best_k)
ax.legend(fontsize=7, ncol=3)
plt.setp(ax.get_xticklabels(), rotation=0)
fig.savefig(os.path.join(FIG, "fig6_cluster_profile.png")); plt.close(fig)

# Figure 12: stability heatmap (silhouette across k x seeds)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
sil_matrix = np.array([sil_by_k[k] for k in k_range])
im = ax.imshow(sil_matrix, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(seeds))); ax.set_xticklabels([str(s) for s in seeds])
ax.set_yticks(range(len(ks))); ax.set_yticklabels([str(k) for k in ks])
ax.set_xlabel("Random seed"); ax.set_ylabel("Number of clusters (k)")
ax.set_title("Silhouette Score Across k and Seeds")
fig.colorbar(im, fraction=0.046, pad=0.04)
fig.savefig(os.path.join(FIG, "fig12_cluster_stability.png")); plt.close(fig)

# ============================================================
# 8. ARCHITECTURE / WORKFLOW DIAGRAM
# ============================================================
print("\n" + "=" * 64)
print("8. ARCHITECTURE DIAGRAM")
print("=" * 64)

fig, ax = plt.subplots(figsize=(9.4, 3.0))
ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")

stages = [
    ("Data Source", "CSV files\n(UCI / Kaggle)\n+ SQLite DB", "#4C72B0"),
    ("Preprocessing", "Cleaning\nEncoding\nScaling", "#55A868"),
    ("EDA", "Descriptive\nstatistics\nVisuals", "#8172B3"),
    ("Feature\nEngineering", "Feature sets\nA / B / C\nLeakage control", "#DD8452"),
    ("Model", "Regression\nClassification\nClustering", "#C44E52"),
    ("Evaluation", "Train/test\n5-fold CV\nROC / residuals", "#937860"),
    ("Deployment", "Dashboard\n/ API\nEarly warning", "#64B5CD"),
]
box_w, box_h, y = 1.25, 1.5, 0.85
for i, (title, sub, color) in enumerate(stages):
    x = 0.25 + i * 1.42
    ax.add_patch(plt.Rectangle((x, y), box_w, box_h, facecolor=color,
                               edgecolor="black", alpha=0.85, lw=1))
    ax.text(x + box_w / 2, y + box_h - 0.3, title, ha="center", va="center",
            color="white", fontsize=8, fontweight="bold")
    ax.text(x + box_w / 2, y + 0.45, sub, ha="center", va="center",
            color="white", fontsize=6)
    if i < len(stages) - 1:
        ax.annotate("", xy=(x + 1.42, y + box_h / 2),
                    xytext=(x + box_w, y + box_h / 2),
                    arrowprops=dict(arrowstyle="->", lw=1.4, color="black"))
ax.set_title("End-to-End Workflow of the Proposed System", fontsize=11)
fig.savefig(os.path.join(FIG, "fig7_architecture.png")); plt.close(fig)
print("Architecture figure saved.")

# ============================================================
# 9. SAVE RESULTS
# ============================================================
with open(os.path.join(RES, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 64)
print("ANALYSIS COMPLETE")
print("=" * 64)
print(f"Figures : {FIG}")
print(f"Results : {os.path.join(RES, 'results.json')}")
print(f"Database: {db_path}")
