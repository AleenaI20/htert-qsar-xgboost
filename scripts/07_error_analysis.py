"""
07_error_analysis.py

Evidence for the BIBR1532 underprediction, rather than assertion.

Referee 1 comments 5 and 9, Referee 2 comment 4 and Referee 4 comment 7 all
say the same thing: the manuscript attributes the underprediction to chemotype
sparsity but does not demonstrate it. This script produces three pieces of
evidence:

  1. BIBR1532's nearest training neighbours, with their similarities and
     measured potencies. If the prediction sits near their mean, the model is
     doing neighbour averaging, which is the claimed mechanism.
  2. A census of how many training compounds share the non-nucleoside
     chemotype, which quantifies "underrepresented".
  3. The global shrinkage slope and the error-versus-potency profile across the
     whole held-out set, showing that mean reversion affects every extreme
     compound, not BIBR1532 alone.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

from compounds import COMPOUNDS

RDLogger.DisableLog("rdApp.*")
DATA = Path("data")
TARGET_NAME = "BIBR1532"
N_NEIGHBOURS = 10

gen = GetMorganGenerator(radius=2, fpSize=2048)


def main():
    df = pd.read_csv(DATA / "htert_curated_dataset.csv")
    y = np.load(DATA / "y_pIC50.npy")
    idx_tr = np.load(DATA / "idx_train_random.npy")
    preds = pd.read_csv(DATA / "prospective_predictions.csv")
    summary = json.load(open(DATA / "validation_summary.json"))

    smiles_all = df["std_smiles"].tolist()
    mols_all = [Chem.MolFromSmiles(s) for s in smiles_all]
    fps_all = [gen.GetFingerprint(m) for m in mols_all]
    fps_tr = [fps_all[i] for i in idx_tr]

    target_smiles = COMPOUNDS[TARGET_NAME][1]
    target_mol = Chem.MolFromSmiles(target_smiles)
    target_fp = gen.GetFingerprint(target_mol)

    # ------------------------------------------------ 1. nearest neighbours
    print(f"1. Nearest training neighbours of {TARGET_NAME}")
    sims = np.array(DataStructs.BulkTanimotoSimilarity(target_fp, fps_tr))
    order = np.argsort(sims)[::-1][:N_NEIGHBOURS]
    rows = []
    for rank, j in enumerate(order, start=1):
        g = idx_tr[j]
        rows.append({
            "rank": rank,
            "chembl_id": df["molecule_chembl_id"].iloc[g],
            "tanimoto": round(float(sims[j]), 3),
            "measured_pIC50": round(float(y[g]), 2),
            "smiles": smiles_all[g],
        })
    nn = pd.DataFrame(rows)
    nn.to_csv(DATA / "S5_bibr1532_neighbours.csv", index=False)
    print(nn[["rank", "chembl_id", "tanimoto", "measured_pIC50"]]
          .to_string(index=False))

    row = preds[preds["Compound"] == TARGET_NAME]
    pred_val = float(row["Pred_pIC50"].iloc[0]) if len(row) else np.nan
    meas = row["Measured_pIC50"].iloc[0] if len(row) else None
    k5 = nn.head(5)["measured_pIC50"]
    print(f"\n  predicted pIC50            : {pred_val:.2f}")
    if meas is not None and not pd.isna(meas):
        print(f"  measured pIC50 in training : {float(meas):.2f}")
    print(f"  mean of 5 nearest neighbours: {k5.mean():.2f} "
          f"(range {k5.min():.2f}-{k5.max():.2f})")
    print(f"  dataset mean                : {y.mean():.2f}")
    print("  If the prediction sits between the neighbour mean and the dataset "
          "mean rather than near the measured value, neighbour averaging plus "
          "shrinkage is demonstrated, not merely asserted.")

    # ------------------------------------------------ 2. chemotype census
    print("\n2. Chemotype census of the training set")
    cinnamamide = Chem.MolFromSmarts("C=CC(=O)N")          # acrylamide linker
    anthranilic = Chem.MolFromSmarts("c1ccccc1C(=O)O")      # benzoic acid
    naphthalene = Chem.MolFromSmarts("c1ccc2ccccc2c1")
    nucleoside = Chem.MolFromSmarts("[#6]1[#6][#6][#8][#6]1")  # furanose ring

    def count(patt, label):
        n = sum(1 for m in (mols_all[i] for i in idx_tr)
                if m is not None and m.HasSubstructMatch(patt))
        hit = target_mol.HasSubstructMatch(patt)
        print(f"  {label:<34} training hits {n:>4} / {len(idx_tr)} "
              f"({100 * n / len(idx_tr):4.1f}%)   {TARGET_NAME}: {hit}")
        return {"pattern": label, "n_training": n,
                "pct_training": round(100 * n / len(idx_tr), 1),
                "target_matches": bool(hit)}

    census = [
        count(cinnamamide, "alpha,beta-unsaturated amide"),
        count(anthranilic, "benzoic acid on aromatic ring"),
        count(naphthalene, "naphthalene"),
        count(nucleoside, "furanose (nucleoside-like) ring"),
    ]
    both = sum(1 for m in (mols_all[i] for i in idx_tr)
               if m is not None and m.HasSubstructMatch(cinnamamide)
               and m.HasSubstructMatch(naphthalene))
    print(f"  {'acrylamide AND naphthalene':<34} training hits {both:>4}")
    census.append({"pattern": "acrylamide AND naphthalene",
                   "n_training": both,
                   "pct_training": round(100 * both / len(idx_tr), 1),
                   "target_matches": True})
    pd.DataFrame(census).to_csv(DATA / "S5_chemotype_census.csv", index=False)

    # ------------------------------------------------ 3. global shrinkage
    print("\n3. Global shrinkage across the held-out set")
    obs = np.load(DATA / "y_test_true.npy")
    pred = np.load(DATA / "y_test_pred.npy")
    slope, intercept = np.polyfit(obs, pred, 1)
    print(f"  slope of predicted on observed = {slope:.3f} "
          f"(1.0 would be unbiased; below 1 means shrinkage to the mean)")
    print(f"  observed SD {obs.std():.3f}   predicted SD {pred.std():.3f}")

    qs = np.quantile(obs, [0, .2, .4, .6, .8, 1.0])
    bins = []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (obs >= lo) & (obs <= hi)
        if m.sum() == 0:
            continue
        bins.append({"obs_low": round(float(lo), 2),
                     "obs_high": round(float(hi), 2),
                     "n": int(m.sum()),
                     "mean_signed_error": round(float(np.mean(pred[m] - obs[m])), 3)})
    bt = pd.DataFrame(bins)
    bt.to_csv(DATA / "S5_shrinkage_by_potency.csv", index=False)
    print("\n  Mean signed error by observed-potency quintile "
          "(negative = underprediction):")
    print(bt.to_string(index=False))
    print("\n  A negative signed error in the top quintile and a positive one in "
          "the bottom quintile is textbook regression to the mean. Quote this "
          "instead of treating BIBR1532 as a special case.")

    with open(DATA / "error_analysis_summary.json", "w") as fh:
        json.dump({
            "target": TARGET_NAME,
            "predicted_pIC50": pred_val,
            "measured_pIC50": None if meas is None or pd.isna(meas) else float(meas),
            "neighbour_mean_k5": float(k5.mean()),
            "dataset_mean": float(y.mean()),
            "shrinkage_slope": float(slope),
            "held_out_slope_from_validation": summary.get("shrinkage_slope"),
            "chemotype_census": census,
        }, fh, indent=2)
    print("\nWrote data/S5_bibr1532_neighbours.csv, S5_chemotype_census.csv,")
    print("      S5_shrinkage_by_potency.csv, error_analysis_summary.json")


if __name__ == "__main__":
    main()
