"""
Molecular feature generation for hTERT QSAR model.
Reproduces Section 2.2 of Iraqui & Dang (2026).
Features: Morgan fingerprints (radius=2, 2048 bits) +
          RDKit 2D descriptors (204 after filtering)
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

df = pd.read_csv('data/htert_curated_dataset.csv')
print(f"Loaded {len(df)} compounds")

mols = [Chem.MolFromSmiles(s) for s in df['std_smiles']]

# ── Morgan fingerprints ───────────────────────────────────────────────────────
# From paper: radius=2 (ECFP4), 2048-bit vector, RDKit MorganGenerator
print("Generating Morgan fingerprints (radius=2, nBits=2048)...")
gen = GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprintAsNumPy(mol) for mol in mols]
X_fp = np.array(fps)
fp_cols = [f'FP_{i}' for i in range(2048)]
print(f"Fingerprint matrix shape: {X_fp.shape}")

# ── RDKit 2D descriptors ──────────────────────────────────────────────────────
# From paper: complete set of RDKit 2D descriptors (217 total)
# Filter: remove non-finite columns and Ipc descriptor
print("Computing RDKit 2D descriptors...")
desc_names = [name for name, _ in Descriptors.descList]
print(f"Total RDKit descriptors: {len(desc_names)}")
# Expected: 217 (from paper Section 2.2)

desc_vals = []
for mol in mols:
    vals = []
    for name, func in Descriptors.descList:
        try:
            v = func(mol)
        except Exception:
            v = np.nan
        vals.append(v)
    desc_vals.append(vals)

X_desc_raw = np.array(desc_vals, dtype=float)

# Filter 1: Remove Ipc descriptor (unbounded magnitude)
# From paper: "information-content descriptor Ipc, whose unbounded
# magnitude is prone to floating-point overflow"
ipc_idx = desc_names.index('Ipc') if 'Ipc' in desc_names else None
if ipc_idx is not None:
    X_desc_raw = np.delete(X_desc_raw, ipc_idx, axis=1)
    desc_names_filtered = [n for n in desc_names if n != 'Ipc']
else:
    desc_names_filtered = desc_names.copy()

# Filter 2: Remove columns with any non-finite values in training compounds
# From paper: "descriptor columns returning non-finite values
# (infinite or undefined) for any training compound were removed"
finite_mask = np.all(np.isfinite(X_desc_raw), axis=0)
X_desc = X_desc_raw[:, finite_mask]
desc_names_kept = [n for n, keep in zip(desc_names_filtered, finite_mask) if keep]
print(f"Descriptors retained after filtering: {X_desc.shape[1]}")
# Expected: 204 (from paper Section 2.2)

# ── Save column names for filtering prospective compounds ─────────────────────
import json
with open('data/descriptor_names_kept.json', 'w') as f:
    json.dump(desc_names_kept, f)

# ── Concatenate: unified 2252-dimensional feature vector ─────────────────────
# From paper: "concatenation into a unified 2,252-dimensional vector"
X_union = np.hstack([X_fp, X_desc])
print(f"Union feature matrix shape: {X_union.shape}")
# Expected: (616, 2252)

# ── Save all three representations ───────────────────────────────────────────
np.save('data/X_fingerprint.npy', X_fp)
np.save('data/X_descriptor.npy', X_desc)
np.save('data/X_union.npy', X_union)
np.save('data/y_pIC50.npy', df['pIC50'].values)

# Save column names
with open('data/fp_col_names.json', 'w') as f:
    json.dump(fp_cols, f)

print("\nSaved feature matrices and target vector.")
print(f"Fingerprint: {X_fp.shape}")
print(f"Descriptor:  {X_desc.shape}")
print(f"Union:       {X_union.shape}")
