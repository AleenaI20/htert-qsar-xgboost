"""
Data curation pipeline for hTERT QSAR model.
Reproduces Section 2.1 of Iraqui & Dang (2026).
ChEMBL target: CHEMBL2916
"""

from chembl_webresource_client.new_client import new_client
from rdkit import Chem
from rdkit.Chem.SaltRemover import SaltRemover
import pandas as pd
import numpy as np

# ── Step 1: Query ChEMBL ─────────────────────────────────────────────────────
print("Querying ChEMBL for hTERT IC50 data...")
activity = new_client.activity
results = activity.filter(
    target_chembl_id='CHEMBL2916',
    standard_type='IC50',
    standard_relation='='
).only([
    'molecule_chembl_id',
    'canonical_smiles',
    'standard_value',
    'standard_units',
    'data_validity_comment'
])

df = pd.DataFrame(list(results))
print(f"Raw records retrieved: {len(df)}")

# ── Step 2: Filter records ────────────────────────────────────────────────────
df = df[df['standard_units'] == 'nM']
df['standard_value'] = pd.to_numeric(df['standard_value'], errors='coerce')
df = df.dropna(subset=['standard_value', 'canonical_smiles'])
df = df[df['standard_value'] > 0]
df = df[df['data_validity_comment'].isna()]
df = df.reset_index(drop=True)
print(f"After filtering: {len(df)} records")

# ── Step 3: Structure standardisation ────────────────────────────────────────
# Salt stripping using RDKit SaltRemover, largest fragment, re-canonicalise
remover = SaltRemover()

def standardise_smiles(smi):
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            return None
        # Strip salts
        mol = remover.StripMol(mol, dontRemoveEverything=True)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        # Keep largest fragment manually
        frags = Chem.GetMolFrags(mol, asMols=True)
        if len(frags) > 1:
            mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        # Re-canonicalise
        smi_out = Chem.MolToSmiles(mol, canonical=True)
        return smi_out if smi_out else None
    except Exception:
        return None

print("Standardising structures...")
df['std_smiles'] = df['canonical_smiles'].apply(standardise_smiles)
before = len(df)
df = df.dropna(subset=['std_smiles'])
df = df[df['std_smiles'] != '']
df = df.reset_index(drop=True)
print(f"After standardisation: {len(df)} records (removed {before - len(df)})")

# ── Step 4: Convert IC50 to pIC50 ────────────────────────────────────────────
# pIC50 = -log10(IC50 x 10^-9), IC50 in nM
df['pIC50'] = -np.log10(df['standard_value'].astype(float) * 1e-9)

# ── Step 5: Aggregate duplicates by median pIC50 ─────────────────────────────
df_agg = df.groupby('std_smiles').agg(
    pIC50=('pIC50', 'median'),
    n_measurements=('pIC50', 'count')
).reset_index()

print(f"\nFinal curated dataset: {len(df_agg)} unique compounds")
print(f"pIC50 range: {df_agg['pIC50'].min():.2f} to {df_agg['pIC50'].max():.2f}")
print(f"Mean ± SD: {df_agg['pIC50'].mean():.2f} ± {df_agg['pIC50'].std():.2f}")
print(f"Median: {df_agg['pIC50'].median():.2f}")

# ── Step 6: Save ─────────────────────────────────────────────────────────────
df_agg.to_csv('data/htert_curated_dataset.csv', index=False)
print("\nSaved: data/htert_curated_dataset.csv")
