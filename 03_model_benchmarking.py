"""
Algorithm benchmarking for hTERT QSAR model.
Reproduces Section 2.3 of Iraqui & Dang (2026).
5 algorithms x 3 feature sets = 15 combinations
Repeated 5-fold CV (3 repeats = 15 folds total)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RepeatedKFold, cross_validate
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# ── Load data ─────────────────────────────────────────────────────────────────
X_fp    = np.load('data/X_fingerprint.npy')
X_desc  = np.load('data/X_descriptor.npy')
X_union = np.load('data/X_union.npy')
y       = np.load('data/y_pIC50.npy')

# ── Train/test split ──────────────────────────────────────────────────────────
# From paper: 80% training, 20% held-out test, random_state=42
X_fp_tr,    X_fp_te,    y_tr, y_te = train_test_split(
    X_fp, y, test_size=0.2, random_state=42)
X_desc_tr,  X_desc_te  = train_test_split(X_desc,  test_size=0.2, random_state=42)[0:2]
X_union_tr, X_union_te = train_test_split(X_union, test_size=0.2, random_state=42)[0:2]

# Save test indices for reuse in validation script
_, _, idx_tr, idx_te = train_test_split(
    np.arange(len(y)), y, test_size=0.2, random_state=42)
np.save('data/idx_train.npy', idx_tr.astype(int))
np.save('data/idx_test.npy',  idx_te.astype(int))

feature_sets = {
    'Fingerprint': (X_fp_tr,    X_fp_te),
    'Descriptor':  (X_desc_tr,  X_desc_te),
    'Union':       (X_union_tr, X_union_te),
}

# ── Define algorithms ─────────────────────────────────────────────────────────
# From paper Section 2.3:
# RF, XGBoost (v3.2), LightGBM (v4.6), SVR, MLP
# SVR and MLP use StandardScaler within CV fold to prevent leakage
algorithms = {
    'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost':      XGBRegressor(random_state=42, n_jobs=-1, verbosity=0),
    'LightGBM':     LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
    'SVR':          Pipeline([('scaler', StandardScaler()), ('model', SVR())]),
    'MLP':          Pipeline([('scaler', StandardScaler()),
                              ('model', MLPRegressor(random_state=42, max_iter=500))]),
}

# ── Repeated 5-fold CV ────────────────────────────────────────────────────────
# From paper: "repeated five-fold cross-validation (three repeats;
# fifteen folds total)"
cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)

results = []
for feat_name, (X_tr, X_te) in feature_sets.items():
    for alg_name, model in algorithms.items():
        print(f"Running: {alg_name} | {feat_name}...")
        scores = cross_validate(
            model, X_tr, y_tr, cv=cv,
            scoring=['r2', 'neg_root_mean_squared_error', 'neg_mean_absolute_error'],
            n_jobs=-1
        )
        r2_mean   = scores['test_r2'].mean()
        r2_std    = scores['test_r2'].std()
        rmse_mean = -scores['test_neg_root_mean_squared_error'].mean()
        mae_mean  = -scores['test_neg_mean_absolute_error'].mean()

        results.append({
            'Algorithm':    alg_name,
            'Features':     feat_name,
            'CV_R2_mean':   round(r2_mean, 3),
            'CV_R2_std':    round(r2_std, 3),
            'CV_RMSE_mean': round(rmse_mean, 3),
            'CV_MAE_mean':  round(mae_mean, 3),
        })
        print(f"  CV R2 = {r2_mean:.3f} ± {r2_std:.3f}")

df_results = pd.DataFrame(results)
df_results = df_results.sort_values('CV_R2_mean', ascending=False)
print("\n=== Benchmark Results ===")
print(df_results.to_string(index=False))
df_results.to_csv('data/benchmark_results.csv', index=False)

# Verify top result matches paper
top = df_results.iloc[0]
print(f"\nTop model: {top['Algorithm']} | {top['Features']}")
print(f"CV R2 = {top['CV_R2_mean']} ± {top['CV_R2_std']}")
# Expected from paper: XGBoost | Union | R2 = 0.549 ± 0.081
