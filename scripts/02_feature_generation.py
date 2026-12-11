"""
02_feature_generation.py

Morgan fingerprints (ECFP4) and RDKit 2D descriptors.

Changes against the original script:
  - The descriptor counts are RECORDED, not asserted. The original hard-coded
    the expectation of 217 total and 204 retained; those counts are
    RDKit-version-dependent and cannot be assumed. Whatever this run produces
    is what goes into Methods 2.2.
  - The exact RDKit version is written to a provenance file, which resolves the
    2023.09 / 2026.03 inconsistency in the manuscript.
  - Bemis-Murcko scaffolds are computed here so 04 can split on them.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

DATA = Path("data")
RADIUS, NBITS = 2, 2048

df = pd.read_csv(DATA / "htert_curated_dataset.csv")
print(f"Loaded {len(df)} compounds")

mols = [Chem.MolFromSmiles(s) for s in df["std_smiles"]]
bad = [i for i, m in enumerate(mols) if m is None]
if bad:
    raise SystemExit(f"{len(bad)} structures failed to parse at indices {bad[:10]}")

# ------------------------------------------------------------- fingerprints
print(f"Morgan fingerprints (radius={RADIUS}, {NBITS} bits)...")
gen = GetMorganGenerator(radius=RADIUS, fpSize=NBITS)
X_fp = np.array([gen.GetFingerprintAsNumPy(m) for m in mols], dtype=np.float32)
fp_cols = [f"FP_{i}" for i in range(NBITS)]
print(f"  shape {X_fp.shape}")

# --------------------------------------------------------------- descriptors
desc_list = list(Descriptors.descList)
n_total = len(desc_list)
print(f"RDKit {rdkit.__version__} exposes {n_total} 2D descriptors")

names_all = [n for n, _ in desc_list]
vals = np.full((len(mols), n_total), np.nan, dtype=np.float64)
for i, mol in enumerate(mols):
    for j, (_, func) in enumerate(desc_list):
        try:
            vals[i, j] = func(mol)
        except Exception:                                       # noqa: BLE001
            vals[i, j] = np.nan

# Filter 1: drop Ipc (unbounded magnitude, overflows)
keep = np.array([n != "Ipc" for n in names_all])
dropped_ipc = int((~keep).sum())

# Filter 2: drop any column with a non-finite value for any compound
finite = np.all(np.isfinite(vals), axis=0)
dropped_nonfinite = [n for n, k, f in zip(names_all, keep, finite) if k and not f]
keep = keep & finite

X_desc = vals[:, keep].astype(np.float32)
desc_names_kept = [n for n, k in zip(names_all, keep) if k]
print(f"  dropped Ipc: {dropped_ipc}")
print(f"  dropped non-finite: {len(dropped_nonfinite)} -> {dropped_nonfinite}")
print(f"  retained: {X_desc.shape[1]}")

# --------------------------------------------------------------------- union
X_union = np.hstack([X_fp, X_desc])
print(f"Union feature matrix: {X_union.shape}")

# ----------------------------------------------------------------- scaffolds
print("Computing Bemis-Murcko scaffolds...")
scaffolds = []
for m in mols:
    try:
        scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(
            mol=m, includeChirality=False))
    except Exception:                                           # noqa: BLE001
        scaffolds.append("")
df["murcko_scaffold"] = scaffolds
n_scaffolds = df["murcko_scaffold"].nunique()
largest = df["murcko_scaffold"].value_counts().head(10)
print(f"  distinct scaffolds: {n_scaffolds} across {len(df)} compounds")
print(f"  compounds with an empty scaffold (acyclic): "
      f"{int((df['murcko_scaffold'] == '').sum())}")
print("  ten largest scaffold groups:")
print(largest.to_string())

# ------------------------------------------------------------------- output
np.save(DATA / "X_fingerprint.npy", X_fp)
np.save(DATA / "X_descriptor.npy", X_desc)
np.save(DATA / "X_union.npy", X_union)
np.save(DATA / "y_pIC50.npy", df["pIC50"].values.astype(np.float64))
df.to_csv(DATA / "htert_curated_dataset.csv", index=False)

with open(DATA / "fp_col_names.json", "w") as fh:
    json.dump(fp_cols, fh)
with open(DATA / "descriptor_names_kept.json", "w") as fh:
    json.dump(desc_names_kept, fh)

provenance = {
    "rdkit_version": rdkit.__version__,
    "morgan_radius": RADIUS,
    "morgan_nbits": NBITS,
    "n_descriptors_total": n_total,
    "n_descriptors_retained": int(X_desc.shape[1]),
    "dropped_nonfinite": dropped_nonfinite,
    "union_dimension": int(X_union.shape[1]),
    "n_compounds": int(len(df)),
    "n_murcko_scaffolds": int(n_scaffolds),
}
with open(DATA / "provenance_features.json", "w") as fh:
    json.dump(provenance, fh, indent=2)

print("\n--- NUMBERS FOR METHODS 2.2 ---")
print(f"RDKit version          : {rdkit.__version__}")
print(f"descriptors computed   : {n_total}")
print(f"descriptors retained   : {X_desc.shape[1]}")
print(f"union dimension        : {X_union.shape[1]}")
print(f"distinct Murcko scaffolds: {n_scaffolds}")
print("Replace the 217 / 204 / 2,252 figures in the manuscript with these.")
