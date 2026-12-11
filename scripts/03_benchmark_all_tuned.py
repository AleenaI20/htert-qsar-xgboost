"""
03_benchmark_all_tuned.py

Factorial benchmark of 5 algorithms x 3 feature representations, with an
IDENTICAL hyperparameter search budget for every cell.

This is the fix for Referee 1 comment 3. The original script 03 evaluated all
five algorithms at library defaults, and only XGBoost was subsequently tuned in
script 04. The conclusion that XGBoost is the optimal architecture was
therefore a comparison between one tuned model and four untuned ones.

Every cell here gets RandomizedSearchCV with the same n_iter and the same inner
CV. The reported score is the best mean CV R2 for that cell. Note in Methods
that this score is selection-optimistic in the same way for every cell, so it
is valid for ranking; the unbiased generalization estimate comes from the
nested CV in 05_validation.py.

Run as a Slurm array (one task per cell) or serially:
    python 03_benchmark_all_tuned.py            # all 15 cells
    python 03_benchmark_all_tuned.py --cell 7   # one cell, for job arrays
    python 03_benchmark_all_tuned.py --combine  # merge per-cell CSVs
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from compounds import RANDOM_STATE

DATA = Path("data")
RESULTS = DATA / "benchmark_cells"
RESULTS.mkdir(parents=True, exist_ok=True)

N_ITER = 60          # identical budget for every algorithm
INNER_CV = 5
TEST_SIZE = 0.20


def search_spaces():
    """Hyperparameter grids. Report this table verbatim as SI Table S2."""
    return {
        "RandomForest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "n_estimators": [100, 200, 300, 500, 700],
                "max_depth": [None, 5, 10, 20, 30],
                "max_features": ["sqrt", "log2", 0.1, 0.3, 0.5],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "XGBoost": (
            XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, verbosity=0),
            {
                "n_estimators": [100, 200, 300, 500, 700],
                "max_depth": [3, 4, 5, 6, 7, 8],
                "learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3],
                "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
                "min_child_weight": [1, 3, 5, 7],
                "reg_alpha": [0, 0.1, 0.5, 1.0],
                "reg_lambda": [1, 2, 5, 10],
            },
        ),
        "LightGBM": (
            LGBMRegressor(random_state=RANDOM_STATE, n_jobs=1, verbose=-1),
            {
                "n_estimators": [100, 200, 300, 500, 700],
                "num_leaves": [15, 31, 63, 127],
                "max_depth": [-1, 4, 6, 8, 12],
                "learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3],
                "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
                "min_child_samples": [5, 10, 20, 40],
                "reg_alpha": [0, 0.1, 0.5, 1.0],
                "reg_lambda": [1, 2, 5, 10],
            },
        ),
        "SVR": (
            Pipeline([("scaler", StandardScaler()), ("model", SVR())]),
            {
                "model__C": [0.1, 1, 10, 100, 1000],
                "model__epsilon": [0.01, 0.05, 0.1, 0.2, 0.5],
                "model__gamma": ["scale", "auto", 1e-4, 1e-3, 1e-2],
                "model__kernel": ["rbf", "linear"],
            },
        ),
        "MLP": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", MLPRegressor(random_state=RANDOM_STATE,
                                             max_iter=2000,
                                             early_stopping=True,
                                             n_iter_no_change=20))]),
            {
                "model__hidden_layer_sizes": [(64,), (128,), (256,),
                                              (128, 64), (256, 128)],
                "model__activation": ["relu", "tanh"],
                "model__alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
                "model__learning_rate_init": [1e-4, 5e-4, 1e-3, 5e-3],
            },
        ),
    }


def load_split():
    y = np.load(DATA / "y_pIC50.npy")
    idx = np.arange(len(y))
    idx_tr, idx_te = train_test_split(
        idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)
    np.save(DATA / "idx_train_random.npy", idx_tr)
    np.save(DATA / "idx_test_random.npy", idx_te)
    feats = {
        "Fingerprint": np.load(DATA / "X_fingerprint.npy"),
        "Descriptor": np.load(DATA / "X_descriptor.npy"),
        "Union": np.load(DATA / "X_union.npy"),
    }
    return feats, y, idx_tr


def cells():
    out = []
    for feat in ("Fingerprint", "Descriptor", "Union"):
        for alg in ("RandomForest", "XGBoost", "LightGBM", "SVR", "MLP"):
            out.append((alg, feat))
    return out


def run_cell(alg, feat, feats, y, idx_tr):
    estimator, grid = search_spaces()[alg]
    X_tr, y_tr = feats[feat][idx_tr], y[idx_tr]
    print(f"[{alg} | {feat}] n={X_tr.shape[0]} p={X_tr.shape[1]} "
          f"budget={N_ITER} configs x {INNER_CV} folds")
    search = RandomizedSearchCV(
        estimator, grid,
        n_iter=N_ITER,
        cv=KFold(n_splits=INNER_CV, shuffle=True, random_state=RANDOM_STATE),
        scoring="r2",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        error_score=np.nan,
    )
    search.fit(X_tr, y_tr)
    i = search.best_index_
    row = {
        "Algorithm": alg,
        "Features": feat,
        "CV_R2_mean": float(search.cv_results_["mean_test_score"][i]),
        "CV_R2_std": float(search.cv_results_["std_test_score"][i]),
        "n_iter": N_ITER,
        "inner_cv": INNER_CV,
        "best_params": json.dumps(search.best_params_, default=str),
    }
    print(f"  best CV R2 = {row['CV_R2_mean']:.3f} +/- {row['CV_R2_std']:.3f}")
    pd.DataFrame([row]).to_csv(
        RESULTS / f"{alg}_{feat}.csv", index=False)
    return row


def combine():
    files = sorted(RESULTS.glob("*.csv"))
    if not files:
        raise SystemExit("No per-cell results found.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.sort_values("CV_R2_mean", ascending=False).reset_index(drop=True)
    df.to_csv(DATA / "S2_benchmark_all_tuned.csv", index=False)

    pivot = df.pivot(index="Algorithm", columns="Features", values="CV_R2_mean")
    pivot = pivot[["Fingerprint", "Descriptor", "Union"]]
    pivot.to_csv(DATA / "benchmark_matrix.csv")

    print("\n=== Benchmark, uniform tuning budget ===")
    print(pivot.round(3).to_string())
    top = df.iloc[0]
    print(f"\nBest cell: {top['Algorithm']} on {top['Features']} "
          f"(CV R2 = {top['CV_R2_mean']:.3f} +/- {top['CV_R2_std']:.3f})")

    # Which cells are statistically indistinguishable from the winner?
    thresh = top["CV_R2_mean"] - top["CV_R2_std"]
    tied = df[df["CV_R2_mean"] >= thresh]
    print(f"\nCells within one SD of the winner ({thresh:.3f}):")
    print(tied[["Algorithm", "Features", "CV_R2_mean", "CV_R2_std"]]
          .round(3).to_string(index=False))
    if len(tied) > 1:
        print("\nMore than one cell is within one SD. State in the Discussion "
              "that these are not reliably separable, and say why the final "
              "architecture was chosen among them.")

    with open(DATA / "selected_model.json", "w") as fh:
        json.dump({"algorithm": top["Algorithm"],
                   "features": top["Features"],
                   "cv_r2_mean": float(top["CV_R2_mean"]),
                   "cv_r2_std": float(top["CV_R2_std"]),
                   "best_params": json.loads(top["best_params"])}, fh, indent=2)
    print("\nWrote data/selected_model.json, data/S2_benchmark_all_tuned.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=int, default=None,
                    help="0-based index of a single cell to run")
    ap.add_argument("--combine", action="store_true")
    args = ap.parse_args()

    if args.combine:
        combine()
        return

    feats, y, idx_tr = load_split()
    todo = cells()
    if args.cell is not None:
        todo = [todo[args.cell]]
    for alg, feat in todo:
        run_cell(alg, feat, feats, y, idx_tr)
    if args.cell is None:
        combine()


if __name__ == "__main__":
    main()
