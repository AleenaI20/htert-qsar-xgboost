"""
05_validation.py

Nested cross-validation, held-out evaluation, y-scrambling, permutation
importance, and the production refit.

Changes against the original script:
  - The permutation p-value uses the add-one estimator,
        p = (1 + #{R2_perm >= R2_true}) / (n_perm + 1)
    The original used np.mean(perm >= true), which returns exactly 0.000 when
    no permutation exceeds the true model. The manuscript reported 0.020, which
    that formula cannot produce. Referee 4 comment 6 asks specifically how the
    p-value was calculated; this is the answer, and it must be stated in
    Methods 2.3.
  - 1000 permutations with the tuned hyperparameters fixed (cheap), plus an
    optional 50-permutation run with retuning inside each replicate.
  - The scrambling permutes the training labels and scores the held-out set.
    State this explicitly in Methods; the original code did it but the text
    described something else.
  - The production model is refit on ALL curated compounds, which Methods 2.3
    claims but the original script never did.
"""

import argparse
import importlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV
from scipy.stats import spearmanr

from compounds import RANDOM_STATE

DATA = Path("data")
N_ITER = 60
INNER_CV = 5
N_PERM_FIXED = 1000
N_PERM_RETUNE = 50
N_REPEATS_IMPORTANCE = 20


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retune-perms", action="store_true",
                    help="also run the slow 50-permutation retuned variant")
    args = ap.parse_args()

    bench = importlib.import_module("03_benchmark_all_tuned")
    sel = json.load(open(DATA / "selected_model.json"))
    alg, feat = sel["algorithm"], sel["features"]
    estimator, grid = bench.search_spaces()[alg]
    print(f"Validating: {alg} on {feat}")

    X = np.load(DATA / {"Fingerprint": "X_fingerprint.npy",
                        "Descriptor": "X_descriptor.npy",
                        "Union": "X_union.npy"}[feat])
    y = np.load(DATA / "y_pIC50.npy")
    idx_tr = np.load(DATA / "idx_train_random.npy")
    idx_te = np.load(DATA / "idx_test_random.npy")
    X_tr, y_tr = X[idx_tr], y[idx_tr]
    X_te, y_te = X[idx_te], y[idx_te]
    print(f"train {X_tr.shape[0]}  test {X_te.shape[0]}")

    def make_search(seed=RANDOM_STATE):
        return RandomizedSearchCV(
            estimator, grid, n_iter=N_ITER,
            cv=KFold(n_splits=INNER_CV, shuffle=True, random_state=RANDOM_STATE),
            scoring="r2", random_state=seed, n_jobs=-1, error_score=np.nan)

    # ------------------------------------------------- (i) nested CV
    print("\n(i) Nested cross-validation (tuning repeated inside each outer fold)")
    outer = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    n_r2, n_rmse, n_mae = [], [], []
    for k, (tr, va) in enumerate(outer.split(X_tr), start=1):
        s = make_search()
        s.fit(X_tr[tr], y_tr[tr])
        p = s.best_estimator_.predict(X_tr[va])
        n_r2.append(r2_score(y_tr[va], p))
        n_rmse.append(rmse(y_tr[va], p))
        n_mae.append(mean_absolute_error(y_tr[va], p))
        print(f"  fold {k}: R2={n_r2[-1]:.3f}")
    nested = {
        "R2_mean": float(np.mean(n_r2)), "R2_std": float(np.std(n_r2)),
        "RMSE_mean": float(np.mean(n_rmse)), "RMSE_std": float(np.std(n_rmse)),
        "MAE_mean": float(np.mean(n_mae)), "MAE_std": float(np.std(n_mae)),
    }
    print(f"  nested CV R2 = {nested['R2_mean']:.3f} +/- {nested['R2_std']:.3f}")

    # ------------------------------------------------- tune on training set
    print("\nTuning on the training partition...")
    final = make_search()
    final.fit(X_tr, y_tr)
    best_params = final.best_params_
    model_tr = final.best_estimator_
    print(f"  best params: {best_params}")

    # ------------------------------------------------- (ii) held-out test
    print("\n(ii) Held-out test set")
    pred_te = model_tr.predict(X_te)
    held = {"R2": r2_score(y_te, pred_te),
            "RMSE": rmse(y_te, pred_te),
            "MAE": mean_absolute_error(y_te, pred_te)}
    print(f"  R2={held['R2']:.3f}  RMSE={held['RMSE']:.3f}  MAE={held['MAE']:.3f}")
    np.save(DATA / "y_test_true.npy", y_te)
    np.save(DATA / "y_test_pred.npy", pred_te)

    # Shrinkage: slope of predicted on observed. Below 1 means predictions are
    # pulled toward the dataset mean, which is the global version of the
    # BIBR1532 underprediction (Referee 1 comments 5 and 9).
    slope, intercept = np.polyfit(y_te, pred_te, 1)
    print(f"  shrinkage slope (pred ~ obs) = {slope:.3f}  intercept = {intercept:.3f}")

    # ------------------------------------------------- (iii) y-scrambling
    print(f"\n(iii) y-scrambling, {N_PERM_FIXED} permutations, fixed hyperparameters")
    rng = np.random.RandomState(RANDOM_STATE)
    perm_fixed = []
    for i in range(N_PERM_FIXED):
        m = bench.search_spaces()[alg][0]
        m.set_params(**best_params)
        m.fit(X_tr, rng.permutation(y_tr))
        perm_fixed.append(r2_score(y_te, m.predict(X_te)))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{N_PERM_FIXED}")
    perm_fixed = np.asarray(perm_fixed)
    n_exceed = int(np.sum(perm_fixed >= held["R2"]))
    p_fixed = (1 + n_exceed) / (len(perm_fixed) + 1)
    print(f"  permuted R2 = {perm_fixed.mean():.3f} +/- {perm_fixed.std():.3f}")
    print(f"  true R2 = {held['R2']:.3f}, exceeded by {n_exceed} permutations")
    print(f"  p = (1 + {n_exceed}) / ({len(perm_fixed)} + 1) = {p_fixed:.4f}")
    np.save(DATA / "yscramble_fixed.npy", perm_fixed)

    perm_retune, p_retune = None, None
    if args.retune_perms:
        print(f"\n  secondary: {N_PERM_RETUNE} permutations with retuning (slow)")
        perm_retune = []
        for i in range(N_PERM_RETUNE):
            s = make_search(seed=i)
            s.fit(X_tr, rng.permutation(y_tr))
            perm_retune.append(r2_score(y_te, s.best_estimator_.predict(X_te)))
            if (i + 1) % 10 == 0:
                print(f"    {i + 1}/{N_PERM_RETUNE}")
        perm_retune = np.asarray(perm_retune)
        ex = int(np.sum(perm_retune >= held["R2"]))
        p_retune = (1 + ex) / (len(perm_retune) + 1)
        print(f"    permuted R2 = {perm_retune.mean():.3f} +/- {perm_retune.std():.3f}"
              f"   p = {p_retune:.4f}")
        np.save(DATA / "yscramble_retuned.npy", perm_retune)

    # ------------------------------------------------- permutation importance
    print(f"\nPermutation importance on the held-out set "
          f"({N_REPEATS_IMPORTANCE} repeats)...")
    fp_cols = json.load(open(DATA / "fp_col_names.json"))
    desc_cols = json.load(open(DATA / "descriptor_names_kept.json"))
    cols = {"Fingerprint": fp_cols, "Descriptor": desc_cols,
            "Union": fp_cols + desc_cols}[feat]
    if len(cols) != X.shape[1]:
        raise SystemExit(f"Column-name count {len(cols)} != feature count {X.shape[1]}")

    pi = permutation_importance(
        model_tr, X_te, y_te, n_repeats=N_REPEATS_IMPORTANCE,
        random_state=RANDOM_STATE, scoring="r2", n_jobs=-1)
    imp = pd.DataFrame({"Feature": cols,
                        "Importance": pi.importances_mean,
                        "Std": pi.importances_std})
    imp["Kind"] = np.where(imp["Feature"].str.startswith("FP_"),
                           "Fingerprint bit", "Descriptor")
    imp = imp.sort_values("Importance", ascending=False).reset_index(drop=True)

    pos = imp[imp["Importance"] > 0]
    share = (pos.groupby("Kind")["Importance"].sum()
             / pos["Importance"].sum() * 100).round(1)
    print("\nShare of total positive importance by feature kind (%):")
    print(share.to_string())

    # Spearman direction for the leading descriptors
    desc_index = {n: j for j, n in enumerate(cols)}
    dirs = []
    for name in imp[imp["Kind"] == "Descriptor"]["Feature"].head(12):
        rho, pv = spearmanr(X[:, desc_index[name]], y)
        dirs.append({"Feature": name, "spearman_rho": rho, "p": pv})
    pd.DataFrame(dirs).to_csv(DATA / "feature_direction.csv", index=False)
    imp.to_csv(DATA / "feature_importance.csv", index=False)
    print("\nTop 15 features:")
    print(imp.head(15).to_string(index=False))

    # ------------------------------------------------- production refit
    print("\nRefitting the production model on all curated compounds...")
    prod = bench.search_spaces()[alg][0]
    prod.set_params(**best_params)
    prod.fit(X, y)
    joblib.dump(prod, DATA / "production_model.pkl")
    joblib.dump(model_tr, DATA / "train_partition_model.pkl")

    summary = {
        "algorithm": alg, "features": feat,
        "best_params": {k: (v if not isinstance(v, np.generic) else v.item())
                        for k, v in best_params.items()},
        "nested_cv": nested,
        "held_out": held,
        "shrinkage_slope": float(slope),
        "yscramble_fixed": {
            "n_permutations": int(len(perm_fixed)),
            "permuted_R2_mean": float(perm_fixed.mean()),
            "permuted_R2_std": float(perm_fixed.std()),
            "n_exceeding_true": n_exceed,
            "p_value": float(p_fixed),
            "p_formula": "(1 + n_exceed) / (n_perm + 1)",
        },
        "importance_share_percent": share.to_dict(),
    }
    if perm_retune is not None:
        summary["yscramble_retuned"] = {
            "n_permutations": int(len(perm_retune)),
            "permuted_R2_mean": float(perm_retune.mean()),
            "permuted_R2_std": float(perm_retune.std()),
            "p_value": float(p_retune),
        }
    with open(DATA / "validation_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print("\n--- NUMBERS FOR RESULTS 3.2 AND 3.3 ---")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
