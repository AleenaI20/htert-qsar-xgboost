"""
06_prospective_predictions.py

Predictions for the six target compounds, applicability-domain assessment,
threshold sensitivity sweep, and the similarity-versus-error reliability curve.

Changes against the original script:
  - Structures come from compounds.py, the single source of truth. The original
    script 05 and script 06 carried DIFFERENT SMILES for allicin, raltitrexed
    and BIBR1532; run 00_verify_smiles.py before trusting any output here.
  - The AD threshold is reported at the 5th, 10th and 20th percentiles, with
    the domain call for each compound at each threshold. Referee 2 minor
    comment 3 and Referee 4 comment 3 both ask for this justification.
  - Held-out compounds are binned by maximum Tanimoto similarity to the
    training set and RMSE is reported per bin. This is the analysis that
    actually tests whether a similarity-only AD predicts reliability, which is
    what Referee 4 comment 3 is really asking.
  - Language: these are model-based prioritisations of previously characterised
    compounds, not prospective discoveries (Referee 1 comment 4).
"""

import importlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.SaltRemover import SaltRemover
from sklearn.model_selection import KFold, cross_val_predict

from compounds import COMPOUNDS, RANDOM_STATE

RDLogger.DisableLog("rdApp.*")
DATA = Path("data")
PERCENTILES = (5, 10, 20)

gen = GetMorganGenerator(radius=2, fpSize=2048)
remover = SaltRemover()


def standardise(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = remover.StripMol(mol, dontRemoveEverything=True)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    return mol if mol and mol.GetNumAtoms() else None


def featurise(mol, desc_kept, feat):
    fp = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    if feat == "Fingerprint":
        return fp.reshape(1, -1)
    lookup = dict(Descriptors.descList)
    vals = []
    for name in desc_kept:
        func = lookup.get(name)
        try:
            vals.append(float(func(mol)) if func else np.nan)
        except Exception:                                       # noqa: BLE001
            vals.append(np.nan)
    desc = np.asarray(vals, dtype=np.float32)
    if not np.all(np.isfinite(desc)):
        bad = [n for n, v in zip(desc_kept, desc) if not np.isfinite(v)]
        print(f"    WARNING non-finite descriptors: {bad}")
        desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)
    if feat == "Descriptor":
        return desc.reshape(1, -1)
    return np.concatenate([fp, desc]).reshape(1, -1)


def main():
    bench = importlib.import_module("03_benchmark_all_tuned")
    sel = json.load(open(DATA / "selected_model.json"))
    summary = json.load(open(DATA / "validation_summary.json"))
    alg, feat = sel["algorithm"], sel["features"]
    best_params = summary["best_params"]

    X = np.load(DATA / {"Fingerprint": "X_fingerprint.npy",
                        "Descriptor": "X_descriptor.npy",
                        "Union": "X_union.npy"}[feat])
    y = np.load(DATA / "y_pIC50.npy")
    idx_tr = np.load(DATA / "idx_train_random.npy")
    idx_te = np.load(DATA / "idx_test_random.npy")
    df = pd.read_csv(DATA / "htert_curated_dataset.csv")
    desc_kept = json.load(open(DATA / "descriptor_names_kept.json"))
    production = joblib.load(DATA / "production_model.pkl")

    train_smiles = df["std_smiles"].tolist()
    train_mols = [Chem.MolFromSmiles(s) for s in train_smiles]
    train_fps_all = [gen.GetFingerprint(m) for m in train_mols]
    fps_tr = [train_fps_all[i] for i in idx_tr]
    smiles_tr = [train_smiles[i] for i in idx_tr]

    # ---------------------------------------- AD thresholds, leave-one-out
    print("Leave-one-out maximum-similarity distribution within the training set")
    loo_max = []
    for i, fp in enumerate(fps_tr):
        others = fps_tr[:i] + fps_tr[i + 1:]
        loo_max.append(max(DataStructs.BulkTanimotoSimilarity(fp, others)))
    loo_max = np.asarray(loo_max)
    thresholds = {p: float(np.percentile(loo_max, p)) for p in PERCENTILES}
    for p, t in thresholds.items():
        print(f"  {p:>2}th percentile: {t:.3f}")
    print(f"  distribution: median {np.median(loo_max):.3f}  "
          f"min {loo_max.min():.3f}  max {loo_max.max():.3f}")
    primary = thresholds[5]

    # ---------------------------------------- reliability curve on held-out
    print("\nReliability of the similarity-based AD on the held-out set")
    fps_te = [train_fps_all[i] for i in idx_te]
    sim_te = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, fps_tr))
                       for fp in fps_te])
    obs_te = np.load(DATA / "y_test_true.npy")
    pred_te = np.load(DATA / "y_test_pred.npy")
    edges = [0.0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
    rows = []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = (k == len(edges) - 2)
        m = (sim_te >= lo) & ((sim_te <= hi) if last else (sim_te < hi))
        if m.sum() == 0:
            continue
        err = obs_te[m] - pred_te[m]
        rows.append({"sim_low": lo, "sim_high": hi, "n": int(m.sum()),
                     "RMSE": float(np.sqrt(np.mean(err ** 2))),
                     "MAE": float(np.mean(np.abs(err))),
                     "mean_signed_error": float(np.mean(err))})
    rel = pd.DataFrame(rows)
    rel.to_csv(DATA / "S4_ad_reliability_curve.csv", index=False)
    print(rel.round(3).to_string(index=False))
    if len(rel) > 1:
        if rel["RMSE"].iloc[0] > rel["RMSE"].iloc[-1]:
            print("  Error falls as similarity rises: the AD tracks reliability.")
        else:
            print("  Error does NOT fall as similarity rises. Say so plainly in "
                  "the Discussion and note that a similarity-only AD is a weak "
                  "reliability proxy for this dataset.")

    # ---------------------------------------- out-of-fold for training members
    oof = cross_val_predict(
        bench.search_spaces()[alg][0].set_params(**best_params),
        X[idx_tr], y[idx_tr],
        cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE))

    # ---------------------------------------- predictions
    print("\nPredictions")
    results = []
    for name, (cid, smiles, klass) in COMPOUNDS.items():
        mol = standardise(smiles)
        if mol is None:
            print(f"  {name}: FAILED TO PARSE")
            continue
        std = Chem.MolToSmiles(mol, canonical=True)
        fp = gen.GetFingerprint(mol)
        sims = DataStructs.BulkTanimotoSimilarity(fp, fps_tr)
        max_sim = float(max(sims))

        if std in smiles_tr:
            pos = smiles_tr.index(std)
            pred = float(oof[pos])
            measured = float(y[idx_tr][pos])
            status = "In (training)"
            basis = "out-of-fold"
        else:
            x = featurise(mol, desc_kept, feat)
            pred = float(production.predict(x)[0])
            measured = np.nan
            status = "In" if max_sim >= primary else "Out"
            basis = "production model"

        row = {
            "Compound": name, "CID": cid, "Class": klass,
            "Pred_pIC50": round(pred, 2),
            "Pred_IC50_nM": round(10 ** (-pred) * 1e9, 1),
            "Measured_pIC50": None if np.isnan(measured) else round(measured, 2),
            "Max_Tanimoto": round(max_sim, 2),
            "Domain_p5": status,
            "Prediction_basis": basis,
        }
        for p, t in thresholds.items():
            if p == 5:
                continue
            row[f"Domain_p{p}"] = ("In (training)" if basis == "out-of-fold"
                                   else ("In" if max_sim >= t else "Out"))
        results.append(row)
        print(f"  {name:<12} pIC50={pred:5.2f}  IC50={row['Pred_IC50_nM']:>9.1f} nM  "
              f"maxT={max_sim:.2f}  {status}  [{basis}]")

    out = pd.DataFrame(results).sort_values("Pred_pIC50", ascending=False)
    out.to_csv(DATA / "prospective_predictions.csv", index=False)

    print("\n=== Table 1 ===")
    print(out.to_string(index=False))

    print("\n=== Domain calls across thresholds (SI) ===")
    cols = ["Compound", "Max_Tanimoto"] + [f"Domain_p{p}" for p in PERCENTILES]
    cols = [c for c in cols if c in out.columns]
    print(out[cols].to_string(index=False))

    with open(DATA / "ad_thresholds.json", "w") as fh:
        json.dump({"thresholds": thresholds,
                   "loo_max_median": float(np.median(loo_max)),
                   "n_training": int(len(fps_tr))}, fh, indent=2)
    print("\nWrote data/prospective_predictions.csv, data/ad_thresholds.json,")
    print("      data/S4_ad_reliability_curve.csv")


if __name__ == "__main__":
    main()
