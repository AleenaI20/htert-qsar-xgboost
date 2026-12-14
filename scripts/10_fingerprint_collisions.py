"""
10_fingerprint_collisions.py

Fingerprint-collision analysis (Discussion, BIBR1532 underprediction).

Counts curated compounds whose Morgan fingerprint is bit-for-bit identical to
that of at least one other compound, and measures how much potency varies
within each such group. Because a model that sees only the fingerprint (and
the stereochemistry-blind descriptors) cannot tell group members apart, the
best it could do is predict each group's mean. The resulting RMSE is therefore
a floor for the affected compounds.

Uses the fingerprint settings recorded in data/provenance_features.json, so it
always matches 02_feature_generation.py. No chirality is encoded, as in the
modelling pipeline.

Run from the repository root, after 01 and 02:

    export PYTHONPATH=$PWD/scripts:$PYTHONPATH
    python scripts/10_fingerprint_collisions.py

Writes:
    data/fingerprint_collisions.csv           one row per collision group
    data/fingerprint_collisions_summary.json  headline numbers quoted in the paper
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

RDLogger.DisableLog("rdApp.*")
DATA = Path("data")


def main():
    prov = json.load(open(DATA / "provenance_features.json"))
    gen = GetMorganGenerator(radius=prov["morgan_radius"],
                             fpSize=prov["morgan_nbits"])

    df = pd.read_csv(DATA / "htert_curated_dataset.csv")
    mols = [Chem.MolFromSmiles(s) for s in df["std_smiles"]]
    bad = [i for i, m in enumerate(mols) if m is None]
    if bad:
        raise SystemExit(f"{len(bad)} structures failed to parse: {bad[:10]}")
    df["fp_key"] = [gen.GetFingerprint(m).ToBitString() for m in mols]

    size = df.groupby("fp_key")["fp_key"].transform("size")
    aff = df[size > 1].copy()
    aff["group_mean"] = aff.groupby("fp_key")["pIC50"].transform("mean")
    sse = float(((aff["pIC50"] - aff["group_mean"]) ** 2).sum())

    rows = []
    for k, (_, g) in enumerate(aff.groupby("fp_key", sort=False), start=1):
        rows.append({
            "group": k,
            "n_compounds": len(g),
            "pIC50_min": round(g["pIC50"].min(), 3),
            "pIC50_max": round(g["pIC50"].max(), 3),
            "pIC50_span": round(g["pIC50"].max() - g["pIC50"].min(), 3),
            "molecule_chembl_ids": ";".join(g["molecule_chembl_id"]),
        })
    groups = (pd.DataFrame(rows)
              .sort_values("pIC50_span", ascending=False)
              .reset_index(drop=True))
    groups["group"] = np.arange(1, len(groups) + 1)
    groups.to_csv(DATA / "fingerprint_collisions.csv", index=False)

    n, n_aff = len(df), len(aff)
    summary = {
        "n_compounds": n,
        "n_unique_fingerprints": int(df["fp_key"].nunique()),
        "n_affected_compounds": n_aff,
        "pct_affected": round(100 * n_aff / n, 1),
        "n_collision_groups": len(groups),
        "groups_span_gt_0.5": int((groups["pIC50_span"] > 0.5).sum()),
        "groups_span_gt_1.0": int((groups["pIC50_span"] > 1.0).sum()),
        "largest_span": float(groups["pIC50_span"].max()),
        "irreducible_rmse_affected": round(float(np.sqrt(sse / n_aff)), 3),
        "irreducible_rmse_full_dataset": round(float(np.sqrt(sse / n)), 3),
        "morgan_radius": prov["morgan_radius"],
        "morgan_nbits": prov["morgan_nbits"],
        "chirality_encoded": False,
    }
    json.dump(summary, open(DATA / "fingerprint_collisions_summary.json", "w"),
              indent=2)
    print(json.dumps(summary, indent=2))
    print("\nwrote data/fingerprint_collisions.csv and "
          "data/fingerprint_collisions_summary.json")


if __name__ == "__main__":
    main()
