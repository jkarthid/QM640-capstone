"""
QM 640 Capstone: Predicting Secondary School Student Performance
=================================================================
Complete analysis code for the QM 640 Data Analytics Capstone project.
Walsh College, Fall 2026.

Author: Jayakarthi D
Mentor: Dr. Javed

Data Source: UCI Machine Learning Repository - Student Performance Dataset
https://www.kaggle.com/datasets/uciml/student-alcohol-consumption
License: CC0 (Public Domain)
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. DATA LOADING
# ============================================================
print("=" * 60)
print("1. DATA LOADING")
print("=" * 60)

df_mat = pd.read_csv('data/student-mat.csv')
df_por = pd.read_csv('data/student-por.csv')

print(f"Mathematics students: {len(df_mat)}")
print(f"Portuguese students: {len(df_por)}")
print(f"Combined dataset: {len(df_mat) + len(df_por)} observations")
print(f"Variables: {len(df_mat.columns)}")

# Combine datasets
df = pd.concat([df_mat, df_por], ignore_index=True)
print(f"\nCombined shape: {df.shape}")

# ============================================================
# 2. DATA PREPROCESSING
# ============================================================
print("\n" + "=" * 60)
print("2. DATA PREPROCESSING")
print("=" * 60)

# Create binary outcome: high performer (G3 >= 15)
df['high_performer'] = (df['G3'] >= 15).astype(int)

# Create study time groups
df['high_study'] = (df['studytime'] >= 3).astype(int)
df['low_study'] = (df['studytime'] <= 1).astype(int)

# Encode categorical variables
df['famsup_yes'] = (df['famsup'] == 'yes').astype(int)
df['sex_male'] = (df['sex'] == 'M').astype(int)
df['school_gp'] = (df['school'] == 'GP').astype(int)
df['address_urban'] = (df['address'] == 'U').astype(int)
df['higher_yes'] = (df['higher'] == 'yes').astype(int)
df['internet_yes'] = (df['internet'] == 'yes').astype(int)
df['romantic_yes'] = (df['romantic'] == 'yes').astype(int)

print(f"High performers (G3 >= 15): {df['high_performer'].sum()} ({df['high_performer'].mean()*100:.1f}%)")
print(f"Low performers (G3 < 15): {(df['high_performer']==0).sum()} ({(df['high_performer']==0).mean()*100:.1f}%)")

# ============================================================
# 3. DESCRIPTIVE STATISTICS
# ============================================================
print("\n" + "=" * 60)
print("3. DESCRIPTIVE STATISTICS")
print("=" * 60)

print("\n--- Key Variables ---")
for var in ['G3', 'G1', 'G2', 'absences', 'studytime', 'failures', 'Dalc', 'Walc', 'health', 'famrel']:
    print(f"{var:12s}: mean={df[var].mean():.2f}, std={df[var].std():.2f}, min={df[var].min()}, max={df[var].max()}")

print("\n--- Family Support ---")
print(df['famsup'].value_counts())
print(f"\nHigh performers with family support: {df[df['famsup']=='yes']['high_performer'].mean()*100:.1f}%")
print(f"High performers without family support: {df[df['famsup']=='no']['high_performer'].mean()*100:.1f}%")

# ============================================================
# 4. RQ1: Two-Proportion z-Test
# ============================================================
print("\n" + "=" * 60)
print("4. RQ1: Two-Proportion z-Test")
print("=" * 60)

# Compare high performers: famsup=yes vs famsup=no
group1 = df[df['famsup'] == 'yes']['high_performer']
group2 = df[df['famsup'] == 'no']['high_performer']

n1, n2 = len(group1), len(group2)
p1, p2 = group1.mean(), group2.mean()
p_pool = (group1.sum() + group2.sum()) / (n1 + n2)

print(f"Group 1 (famsup=yes): n={n1}, p={p1:.4f}")
print(f"Group 2 (famsup=no):  n={n2}, p={p2:.4f}")
print(f"Pooled proportion: {p_pool:.4f}")

# Two-proportion z-test (manual implementation)
p_pool = (group1.sum() + group2.sum()) / (n1 + n2)
se = np.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
z_stat = (p1 - p2) / se
p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))
print(f"\nz-statistic: {z_stat:.4f}")
print(f"p-value: {p_val:.6f}")
print(f"Significant at alpha=0.05: {'Yes' if p_val < 0.05 else 'No'}")

# Effect size (Cohen's h)
h = 2 * (np.arcsin(np.sqrt(p2)) - np.arcsin(np.sqrt(p1)))
print(f"Cohen's h: {h:.4f}")

# ============================================================
# 5. RQ2: Independent Samples t-Test
# ============================================================
print("\n" + "=" * 60)
print("5. RQ2: Independent Samples t-Test")
print("=" * 60)

# Compare G3: high study time vs low study time
high_study = df[df['high_study'] == 1]['G3']
low_study = df[df['low_study'] == 1]['G3']

print(f"High study time (studytime >= 3): n={len(high_study)}, mean G3={high_study.mean():.2f}, std={high_study.std():.2f}")
print(f"Low study time (studytime <= 1):  n={len(low_study)}, mean G3={low_study.mean():.2f}, std={low_study.std():.2f}")

# Levene's test for equality of variances
lev_stat, lev_p = stats.levene(high_study, low_study)
print(f"\nLevene's test: statistic={lev_stat:.4f}, p={lev_p:.6f}")
print(f"Equal variances assumed: {'Yes' if lev_p > 0.05 else 'No'}")

# t-test
t_stat, t_p = stats.ttest_ind(high_study, low_study, equal_var=(lev_p > 0.05))
print(f"\nt-statistic: {t_stat:.4f}")
print(f"p-value: {t_p:.6f}")
print(f"Significant at alpha=0.05: {'Yes' if t_p < 0.05 else 'No'}")

# Effect size (Cohen's d)
pooled_std = np.sqrt(((len(high_study)-1)*high_study.var() + (len(low_study)-1)*low_study.var()) / (len(high_study)+len(low_study)-2))
d = (high_study.mean() - low_study.mean()) / pooled_std
print(f"Cohen's d: {d:.4f}")

# ============================================================
# 6. RQ3: Multiple Linear Regression
# ============================================================
print("\n" + "=" * 60)
print("6. RQ3: Multiple Linear Regression")
print("=" * 60)

# Select predictors
predictors = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
              'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'absences']

X = df[predictors].values
y = df['G3'].values

# Fit model
model = LinearRegression()
model.fit(X, y)

# Predictions
y_pred = model.predict(X)

# Metrics
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
r2 = 1 - ss_res / ss_tot
adj_r2 = 1 - (1 - r2) * (len(y) - 1) / (len(y) - len(predictors) - 1)
rmse = np.sqrt(np.mean((y - y_pred) ** 2))
mae = np.mean(np.abs(y - y_pred))

print(f"R-squared: {r2:.4f}")
print(f"Adjusted R-squared: {adj_r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")

# F-statistic
n = len(y)
p = len(predictors)
f_stat = (r2 / p) / ((1 - r2) / (n - p - 1))
f_p = 1 - stats.f.cdf(f_stat, p, n - p - 1)
print(f"\nF-statistic: {f_stat:.4f}")
print(f"p-value: {f_p:.6e}")
print(f"Model significant at alpha=0.05: {'Yes' if f_p < 0.05 else 'No'}")

# Coefficients
print("\n--- Coefficients ---")
coef_df = pd.DataFrame({'Variable': predictors, 'Coefficient': model.coef_})
coef_df = coef_df.sort_values('Coefficient', ascending=False)
print(coef_df.to_string(index=False))

# ============================================================
# 7. RQ4: K-Means Cluster Analysis
# ============================================================
print("\n" + "=" * 60)
print("7. RQ4: K-Means Cluster Analysis")
print("=" * 60)

# Select clustering variables
cluster_vars = ['studytime', 'failures', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'absences', 'Medu', 'Fedu', 'health', 'age']
X_cluster = df[cluster_vars].values

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

# Elbow method
inertias = []
silhouettes = []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, labels))

print("K | Inertia | Silhouette")
print("-" * 30)
for k, inertia, sil in zip(K_range, inertias, silhouettes):
    print(f"{k:2d} | {inertia:8.2f} | {sil:.4f}")

# Optimal k (highest silhouette)
optimal_k = list(K_range)[np.argmax(silhouettes)]
print(f"\nOptimal k (highest silhouette): {optimal_k}")

# Final clustering
km_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['cluster'] = km_final.fit_predict(X_scaled)

# Cluster profiles
print(f"\n--- Cluster Profiles (k={optimal_k}) ---")
for c in range(optimal_k):
    cluster_data = df[df['cluster'] == c]
    print(f"\nCluster {c} (n={len(cluster_data)}):")
    print(f"  Mean G3: {cluster_data['G3'].mean():.2f}")
    print(f"  Mean studytime: {cluster_data['studytime'].mean():.2f}")
    print(f"  Mean famrel: {cluster_data['famrel'].mean():.2f}")
    print(f"  Mean Dalc: {cluster_data['Dalc'].mean():.2f}")
    print(f"  Mean Walc: {cluster_data['Walc'].mean():.2f}")
    print(f"  Mean failures: {cluster_data['failures'].mean():.2f}")

# ============================================================
# 8. SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("8. SUMMARY OF FINDINGS")
print("=" * 60)

print(f"""
RQ1 (Family Support): {'Significant' if p_val < 0.05 else 'Not significant'} difference in high performers
    between famsup=yes ({p1:.1%}) and famsup=no ({p2:.1%}), z={z_stat:.2f}, p={p_val:.4f}

RQ2 (Study Time): {'Significant' if t_p < 0.05 else 'Not significant'} difference in mean G3
    between high study time ({high_study.mean():.2f}) and low study time ({low_study.mean():.2f}),
    t={t_stat:.2f}, p={t_p:.4f}

RQ3 (Regression): Model {'significant' if f_p < 0.05 else 'not significant'}, R²={r2:.3f}, adj R²={adj_r2:.3f}
    Top predictors: {', '.join(coef_df.head(3)['Variable'].tolist())}

RQ4 (Clusters): {optimal_k} clusters identified, silhouette={max(silhouettes):.3f}
""")

print("=" * 60)
print("Analysis complete. Results saved to output.")
print("=" * 60)
