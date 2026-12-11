"""
04_scaffold_split.py

Bemis-Murcko scaffold split, compared head to head against the random split.

This is the fix for Referee 1 comment 2, Referee 2 comment 2 and Referee 4
comment 2, all of which ask the same thing. Expect the scaffold-split R2 to be
materially lower than the random-split R2. That is the honest number and it is
the one that belongs in the Abstract as the generalization estimate.

The gap between the two also quantifies, directly, the failure mode that the
BIBR1532 underprediction illustrates anecdotally.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split

from compounds import RANDOM_STATE

DATA = Path("data")
TEST_SIZE = 0.20
N_ITER = 60
INNER_CV = 5


def scaffold_split(scaffolds, frac_train=0.8):
    """
    Deterministic Bemis-Murcko split. Scaffold groups are sorted by size
    (largest first, ties broken by first index) and assigned to train until
    the quota is reached; the rest go to test. No scaffold appears in both
    partitions, so every test compound has an unseen core.

    Acyclic compounds have an empty scaffold string; they are grouped together
    under that empty key, which keeps them out of both sides at once.
    """
    groups = defaultdict(list)
    for i, s in enumerate(scaffolds):
        groups[s].append(i)
    ordered = sorted(groups.values(), key=lambda g: (len(g), g[0]), reverse=True)
    n_train = int(frac_train * len(scaffolds))
    train, test = [], []
    for grp in ordered:
        if len(train) + len(grp) <= n_train:
            train.extend(grp)
        else:
            test.extend(grp)
    return np.array(sorted(train)), np.array(sorted(test))


def evaluate(X, y, idx_tr, idx_te, estimator, grid, label):
    """Tune on the training partition only, then score the held-out partition."""
    search = RandomizedSearchCV(
        estimator, grid, n_iter=N_ITER,
        cv=KFold(n_splits=INNER_CV, shuffle=True, random_state=RANDOM_STATE),
        scoring="r2", random_state=RANDOM_STATE, n_jobs=-1, error_score=np.nan)
    search.fit(X[idx_tr], y[idx_tr])
    pred = search.best_estimator_.predict(X[idx_te])
    obs = y[idx_te]
    row = {
        "split": label,
        "n_train": len(idx_tr),
        "n_test": len(idx_te),
        "R2": r2_score(obs, pred),
        "RMSE": float(np.sqrt(np.mean((obs - pred) ** 2))),
        "MAE": mean_absolute_error(obs, pred),
    }
    print(f"  {label:<16} n_test={row['n_test']:<5} R2={row['R2']:.3f}  "
          f"RMSE={row['RMSE']:.3f}  MAE={row['MAE']:.3f}")
    return row, obs, pred, search.best_estimator_


def main():
    sel = json.load(open(DATA / "selected_model.json"))
    alg, feat = sel["algorithm"], sel["features"]
    print(f"Selected architecture from 03: {alg} on {feat}")

    import importlib
    bench = importlib.import_module("03_benchmark_all_tuned")
    estimator, grid = bench.search_spaces()[alg]

    X = np.load(DATA / {"Fingerprint": "X_fingerprint.npy",
                        "Descriptor": "X_descriptor.npy",
                        "Union": "X_union.npy"}[feat])
    y = np.load(DATA / "y_pIC50.npy")
    df = pd.read_csv(DATA / "htert_curated_dataset.csv")
    scaffolds = df["murcko_scaffold"].fillna("").tolist()

    n_scaf = len(set(scaffolds))
    print(f"\n{len(y)} compounds, {n_scaf} distinct Murcko scaffolds")
    if n_scaf < 50:
        print("WARNING: very few distinct scaffolds. A scaffold split will be "
              "coarse and the test partition may be dominated by one series. "
              "Report the scaffold count alongside the result.")

    rows = []
    print("\nRandom split:")
    idx_tr_r, idx_te_r = train_test_split(
        np.arange(len(y)), test_size=TEST_SIZE,
        random_state=RANDOM_STATE, shuffle=True)
    row_r, obs_r, pred_r, _ = evaluate(
        X, y, idx_tr_r, idx_te_r, estimator, grid, "Random 80:20")
    rows.append(row_r)

    print("\nScaffold split:")
    idx_tr_s, idx_te_s = scaffold_split(scaffolds, frac_train=1 - TEST_SIZE)
    scaf_tr = {scaffolds[i] for i in idx_tr_s}
    scaf_te = {scaffolds[i] for i in idx_te_s}
    overlap = scaf_tr & scaf_te
    print(f"  train scaffolds {len(scaf_tr)}, test scaffolds {len(scaf_te)}, "
          f"overlap {len(overlap)} (must be 0)")
    assert not overlap, "Scaffold leakage between partitions"
    row_s, obs_s, pred_s, best_s = evaluate(
        X, y, idx_tr_s, idx_te_s, estimator, grid, "Scaffold 80:20")
    rows.append(row_s)

    out = pd.DataFrame(rows)
    out.to_csv(DATA / "S3_scaffold_vs_random.csv", index=False)
    np.save(DATA / "idx_train_scaffold.npy", idx_tr_s)
    np.save(DATA / "idx_test_scaffold.npy", idx_te_s)
    np.save(DATA / "scaffold_test_obs.npy", obs_s)
    np.save(DATA / "scaffold_test_pred.npy", pred_s)

    gap = row_r["R2"] - row_s["R2"]
    print("\n=== Table 3 ===")
    print(out.round(3).to_string(index=False))
    print(f"\nR2 gap, random minus scaffold: {gap:.3f}")
    print("Interpretation for the Discussion: the random-split figure estimates "
          "interpolation within populated chemotype space; the scaffold-split "
          "figure estimates extrapolation to unseen cores. Quote the scaffold "
          "number as the generalization estimate in the Abstract.")


if __name__ == "__main__":
    main()
