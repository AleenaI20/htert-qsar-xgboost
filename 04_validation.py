"""
Model validation for hTERT QSAR model.
Reproduces Section 2.3 validation procedures of Iraqui & Dang (2026).
(i)  Nested cross-validation
(ii) Held-out test set evaluation
(iii) Y-scrambling permutation test (50 permutations)
Final model: XGBoost on Union features
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import (train_test_split, KFold,
                                      cross_val_predict, RandomizedSearchCV)
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
import json, warnings
warnings.filterwarnings('ignore')

# ── Load data ─────────────────────────────────────────────────────────────────
X = np.load('data/X_union.npy')
y = np.load('data/y_pIC50.npy')
idx_tr = np.load('data/idx_train.npy').astype(int)
idx_te = np.load('data/idx_test.npy').astype(int)

X_tr, X_te = X[idx_tr], X[idx_te]
y_tr, y_te = y[idx_tr], y[idx_te]
print(f"Training: {X_tr.shape}, Test: {X_te.shape}")

# ── Hyperparameter search space ───────────────────────────────────────────────
# From paper: randomised search, 60 configurations, 5-fold CV
# Tuning: n_estimators, max_depth, learning_rate, subsample,
#         colsample_bytree, min_child_weight, reg_alpha, reg_lambda
param_dist = {
    'n_estimators':      [100, 200, 300, 500, 700],
    'max_depth':         [3, 4, 5, 6, 7, 8],
    'learning_rate':     [0.01, 0.05, 0.1, 0.2, 0.3],
    'subsample':         [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree':  [0.6, 0.7, 0.8, 0.9, 1.0],
    'min_child_weight':  [1, 3, 5, 7],
    'reg_alpha':         [0, 0.1, 0.5, 1.0],
    'reg_lambda':        [1, 2, 5, 10],
}

base_xgb = XGBRegressor(random_state=42, n_jobs=-1, verbosity=0)

# ── (i) Nested cross-validation ───────────────────────────────────────────────
# From paper: "hyperparameter optimization repeated independently
# within each outer fold"
print("\n(i) Nested cross-validation...")
outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)
nested_r2, nested_rmse, nested_mae = [], [], []

for fold, (tr_idx, val_idx) in enumerate(outer_cv.split(X_tr)):
    X_fold_tr, X_fold_val = X_tr[tr_idx], X_tr[val_idx]
    y_fold_tr, y_fold_val = y_tr[tr_idx], y_tr[val_idx]

    inner_search = RandomizedSearchCV(
        base_xgb, param_dist,
        n_iter=60, cv=5, scoring='r2',
        random_state=42, n_jobs=-1
    )
    inner_search.fit(X_fold_tr, y_fold_tr)
    y_pred = inner_search.best_estimator_.predict(X_fold_val)

    nested_r2.append(r2_score(y_fold_val, y_pred))
    nested_rmse.append(mean_squared_error(y_fold_val, y_pred) ** 0.5)
    nested_mae.append(mean_absolute_error(y_fold_val, y_pred))
    print(f"  Fold {fold+1}: R2={nested_r2[-1]:.3f}")

print(f"\nNested CV R2  = {np.mean(nested_r2):.3f} ± {np.std(nested_r2):.3f}")
print(f"Nested CV RMSE = {np.mean(nested_rmse):.3f} ± {np.std(nested_rmse):.3f}")
print(f"Nested CV MAE  = {np.mean(nested_mae):.3f} ± {np.std(nested_mae):.3f}")
# Expected from paper: R2=0.508±0.070, RMSE=0.602±0.068, MAE=0.448±0.049

# ── Train final model with hyperparameter optimisation ────────────────────────
print("\nFitting final model with hyperparameter search...")
final_search = RandomizedSearchCV(
    base_xgb, param_dist,
    n_iter=60, cv=5, scoring='r2',
    random_state=42, n_jobs=-1
)
final_search.fit(X_tr, y_tr)
best_params = final_search.best_params_
print(f"Best params: {best_params}")

import joblib
joblib.dump(final_search.best_estimator_, 'data/xgboost_final_model.pkl')
with open('data/best_params.json', 'w') as f:
    json.dump(best_params, f, indent=2)

# ── (ii) Held-out test set evaluation ────────────────────────────────────────
print("\n(ii) Held-out test set evaluation...")
y_pred_te = final_search.best_estimator_.predict(X_te)
test_r2   = r2_score(y_te, y_pred_te)
test_rmse = mean_squared_error(y_te, y_pred_te) ** 0.5
test_mae  = mean_absolute_error(y_te, y_pred_te)
print(f"Test R2   = {test_r2:.3f}")
print(f"Test RMSE = {test_rmse:.3f}")
print(f"Test MAE  = {test_mae:.3f}")
# Expected from paper: R2=0.533, RMSE=0.507, MAE=0.407

np.save('data/y_test_true.npy', y_te)
np.save('data/y_test_pred.npy', y_pred_te)

# ── (iii) Y-scrambling permutation test ──────────────────────────────────────
# From paper: 50 label permutations, full pipeline re-run each time
print("\n(iii) Y-scrambling permutation test (50 permutations)...")
scrambled_r2 = []
rng = np.random.RandomState(42)

for i in range(50):
    y_scrambled = rng.permutation(y_tr)
    perm_search = RandomizedSearchCV(
        XGBRegressor(random_state=42, n_jobs=-1, verbosity=0),
        param_dist, n_iter=60, cv=5,
        scoring='r2', random_state=i, n_jobs=-1
    )
    perm_search.fit(X_tr, y_scrambled)
    y_perm_pred = perm_search.best_estimator_.predict(X_te)
    sr2 = r2_score(y_te, y_perm_pred)
    scrambled_r2.append(sr2)
    if (i+1) % 10 == 0:
        print(f"  Permutation {i+1}/50: R2={sr2:.3f}")

scrambled_r2 = np.array(scrambled_r2)
true_r2_permtest = test_r2
pval = np.mean(scrambled_r2 >= true_r2_permtest)
print(f"\nY-scrambling: mean R2 = {scrambled_r2.mean():.3f} ± {scrambled_r2.std():.3f}")
print(f"True-label R2 = {true_r2_permtest:.3f}")
print(f"Permutation p-value = {pval:.3f}")
# Expected from paper: scrambled R2=-0.390±0.072, p=0.020

# ── Permutation feature importance ───────────────────────────────────────────
# From paper: 20 repeats per feature, on held-out test set
print("\nComputing permutation feature importance (20 repeats)...")
import json
fp_cols   = json.load(open('data/fp_col_names.json'))
desc_cols = json.load(open('data/descriptor_names_kept.json'))
all_cols  = fp_cols + desc_cols

perm_imp = permutation_importance(
    final_search.best_estimator_, X_te, y_te,
    n_repeats=20, random_state=42, scoring='r2', n_jobs=-1
)
imp_df = pd.DataFrame({
    'Feature':    all_cols,
    'Importance': perm_imp.importances_mean,
    'Std':        perm_imp.importances_std,
}).sort_values('Importance', ascending=False)

imp_df.to_csv('data/feature_importance.csv', index=False)
print("\nTop 15 features by permutation importance:")
print(imp_df.head(15).to_string(index=False))
# Expected top features from paper: FP_1733, SlogP_VSA10, PEOE_VSA10,
# SMR_VSA7, VSA_EState4
