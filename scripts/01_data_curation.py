"""
01_data_curation.py

ChEMBL retrieval, filtering, standardisation and aggregation for the hTERT
QSAR dataset. Rewritten for the RSC Advances revision.

Changes against the original script:
  - The standard_relation filter is applied CLIENT-SIDE, not in the query, so
    the record-count audit trail in Results 3.1 is reproducible step by step.
    (Original bug: the query passed standard_relation='=', so the number
    printed as "raw records retrieved" was already filtered.)
  - Assay metadata is retrieved and saved (assay_chembl_id, assay_type,
    assay_description, bao_label, target_organism). Referee 2 comment 5 and
    Referee 4 comment 1 cannot be answered without this.
  - The intra-compound pIC50 standard deviation distribution is computed and
    reported in full, not just its median.
  - The ChEMBL release in use is recorded to a provenance file.

Needs internet. Run on an Explorer login node, not a compute node.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from chembl_webresource_client.new_client import new_client
from rdkit import Chem, RDLogger
from rdkit.Chem.SaltRemover import SaltRemover

RDLogger.DisableLog("rdApp.*")

TARGET = "CHEMBL2916"
DATA = Path("data")
DATA.mkdir(exist_ok=True)

audit = {}


def record(step, n, note=""):
    audit[step] = {"n_records": int(n), "note": note}
    print(f"  {step:<42} n = {n}")


# ---------------------------------------------------------------- provenance
print("Recording ChEMBL release...")
release = "unknown"
try:
    r = requests.get("https://www.ebi.ac.uk/chembl/api/data/status.json", timeout=30)
    r.raise_for_status()
    status = r.json()
    release = status.get("chembl_db_version", "unknown")
    print(f"  ChEMBL release: {release}")
    print(f"  activities: {status.get('activities')}  targets: {status.get('targets')}")
except Exception as exc:                                        # noqa: BLE001
    status = {"error": str(exc)}
    print(f"  Could not read ChEMBL status endpoint: {exc}")
    print("  Record the release manually before writing Methods 2.1.")

# -------------------------------------------------------------------- query
# No standard_relation filter here: it is applied below so the audit trail is
# reproducible. Only standard_type is restricted, matching Methods 2.1.
print("\nQuerying ChEMBL...")
fields = [
    "molecule_chembl_id", "canonical_smiles",
    "standard_type", "standard_relation", "standard_value", "standard_units",
    "assay_chembl_id", "assay_type", "assay_description",
    "bao_label", "target_organism",
    "data_validity_comment", "document_chembl_id",
]
records = new_client.activity.filter(
    target_chembl_id=TARGET, standard_type="IC50"
).only(fields)

df = pd.DataFrame(list(records))
record("raw records retrieved", len(df), "standard_type=IC50 only")
df.to_csv(DATA / "chembl_raw_records.csv", index=False)

# ------------------------------------------------------------------ filters
print("\nFiltering...")
for col in fields:
    if col not in df.columns:
        df[col] = np.nan

df = df[df["standard_relation"] == "="]
record("after exact relation (=)", len(df), "censored > and < removed")

df = df[df["standard_units"] == "nM"]
record("after nM units", len(df))

df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
df = df.dropna(subset=["standard_value"])
df = df[df["standard_value"] > 0]
record("after numeric positive value", len(df))

df = df.dropna(subset=["canonical_smiles"])
record("after non-null SMILES", len(df))

df = df[df["data_validity_comment"].isna()]
record("after data-validity flag removed", len(df))
df = df.reset_index(drop=True)

# ---------------------------------------------------------- standardisation
print("\nStandardising structures...")
remover = SaltRemover()


def standardise(smiles):
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        mol = remover.StripMol(mol, dontRemoveEverything=True)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        frags = Chem.GetMolFrags(mol, asMols=True)
        if len(frags) > 1:
            mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        out = Chem.MolToSmiles(mol, canonical=True)
        return out or None
    except Exception:                                           # noqa: BLE001
        return None


before = len(df)
df["std_smiles"] = df["canonical_smiles"].apply(standardise)
df = df.dropna(subset=["std_smiles"])
df = df[df["std_smiles"] != ""].reset_index(drop=True)
record("after standardisation", len(df), f"{before - len(df)} failed to parse")

# ------------------------------------------------------------------- pIC50
df["pIC50"] = -np.log10(df["standard_value"].astype(float) * 1e-9)

# --------------------------------------------------- assay heterogeneity (SI)
# Referee 2 comment 5, Referee 4 comment 1.
print("\nAssay composition of the filtered measurement set...")
ASSAY_TYPE_NAMES = {
    "B": "Binding", "F": "Functional", "A": "ADME",
    "T": "Toxicity", "P": "Physicochemical", "U": "Unclassified",
}
df["assay_type_name"] = df["assay_type"].map(ASSAY_TYPE_NAMES).fillna("Unknown")

desc = df["assay_description"].fillna("").str.lower()
df["mentions_trap"] = desc.str.contains("trap|telomeric repeat amplification")
df["mentions_cell"] = desc.str.contains(
    "cell|cytotox|antiprolifer|growth inhibition|viability|mtt|line")

def classify(row):
    """Coarse split into direct-telomerase vs cell-based readouts."""
    if row["mentions_trap"]:
        return "Telomerase assay (TRAP or direct)"
    if row["mentions_cell"]:
        return "Cell-based readout"
    return "Unclassified"

df["assay_class"] = df.apply(classify, axis=1)

type_tbl = (df.groupby(["assay_type_name", "assay_class"])
              .size().rename("n_measurements").reset_index()
              .sort_values("n_measurements", ascending=False))
print(type_tbl.to_string(index=False))
type_tbl.to_csv(DATA / "S1_assay_distribution.csv", index=False)

bao_tbl = df["bao_label"].fillna("missing").value_counts().rename_axis(
    "bao_label").reset_index(name="n_measurements")
bao_tbl.to_csv(DATA / "S1_bao_distribution.csv", index=False)
print("\nBAO format labels:")
print(bao_tbl.to_string(index=False))

n_docs = df["document_chembl_id"].nunique()
n_assays = df["assay_chembl_id"].nunique()
print(f"\nDistinct assays: {n_assays}   distinct source documents: {n_docs}")

# ------------------------------------------------------------- aggregation
print("\nAggregating to one median pIC50 per unique structure...")
agg = df.groupby("std_smiles").agg(
    pIC50=("pIC50", "median"),
    pIC50_sd=("pIC50", "std"),
    pIC50_min=("pIC50", "min"),
    pIC50_max=("pIC50", "max"),
    n_measurements=("pIC50", "count"),
    n_assays=("assay_chembl_id", "nunique"),
    molecule_chembl_id=("molecule_chembl_id", "first"),
).reset_index()

record("unique compounds after aggregation", len(agg))

# Referee 2 comment 5: report the full replicate-variability distribution.
multi = agg[agg["n_measurements"] > 1]
sd = multi["pIC50_sd"].dropna()
print(f"\nCompounds measured more than once: {len(multi)}")
print(f"Duplicate measurements collapsed:  {int(agg['n_measurements'].sum()) - len(agg)}")
if len(sd):
    print("Intra-compound pIC50 SD across replicated compounds:")
    print(f"  mean {sd.mean():.3f}   median {sd.median():.3f}   "
          f"IQR {sd.quantile(.25):.3f}-{sd.quantile(.75):.3f}   max {sd.max():.3f}")
    print(f"  compounds with SD > 0.5 log units: {(sd > 0.5).sum()}")
    print(f"  compounds with SD > 1.0 log units: {(sd > 1.0).sum()}")

print(f"\nFinal dataset: {len(agg)} unique compounds")
print(f"pIC50 range {agg['pIC50'].min():.2f} to {agg['pIC50'].max():.2f}")
print(f"mean {agg['pIC50'].mean():.2f} +/- {agg['pIC50'].std():.2f}   "
      f"median {agg['pIC50'].median():.2f}")

# ---------------------------------------------------------- biochemical set
# Sensitivity analysis subset (Referee 4 comment 1).
telomerase_smiles = set(
    df.loc[df["assay_class"] == "Telomerase assay (TRAP or direct)", "std_smiles"])
agg["in_telomerase_subset"] = agg["std_smiles"].isin(telomerase_smiles)
print(f"\nCompounds with at least one direct telomerase measurement: "
      f"{int(agg['in_telomerase_subset'].sum())}")

# ------------------------------------------------------------------- output
agg.to_csv(DATA / "htert_curated_dataset.csv", index=False)
df.to_csv(DATA / "htert_filtered_measurements.csv", index=False)

provenance = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chembl_release": release,
    "chembl_status_endpoint": status,
    "target_chembl_id": TARGET,
    "audit_trail": audit,
    "n_distinct_assays": int(n_assays),
    "n_distinct_documents": int(n_docs),
}
with open(DATA / "provenance_curation.json", "w") as fh:
    json.dump(provenance, fh, indent=2, default=str)

print("\nWrote data/htert_curated_dataset.csv, data/S1_assay_distribution.csv,")
print("      data/provenance_curation.json")
print("\nUse the audit trail in provenance_curation.json verbatim in Results 3.1.")
