"""
08_physicochemical_profiling.py

QED, Lipinski and Veber profiling for the six target compounds (Table 2).

Change against the original script: structures are imported from compounds.py
rather than hard-coded a second time. The original hard-coded a second SMILES
dictionary here, which disagreed with the one in the predictions script for
allicin, raltitrexed and BIBR1532.
"""

import json
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors, rdMolDescriptors

from compounds import COMPOUNDS

RDLogger.DisableLog("rdApp.*")
DATA = Path("data")
DATA.mkdir(exist_ok=True)

rows = []
for name, (cid, smiles, klass) in COMPOUNDS.items():
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise SystemExit(f"{name}: unparseable SMILES")

    mw = Descriptors.MolWt(mol)
    clogp = Descriptors.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    tpsa = Descriptors.TPSA(mol)
    rotb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    arom = rdMolDescriptors.CalcNumAromaticRings(mol)

    violations = int(sum([mw > 500, clogp > 5, hbd > 5, hba > 10]))
    rows.append({
        "Compound": name,
        "CID": cid,
        "Formula": rdMolDescriptors.CalcMolFormula(mol),
        "MW_Da": round(mw, 2),
        "cLogP": round(clogp, 2),
        "HBD": hbd,
        "HBA": hba,
        "TPSA_A2": round(tpsa, 1),
        "RotB": rotb,
        "AromRings": arom,
        "QED": round(QED.qed(mol), 3),
        "Lipinski_violations": violations,
        "Lipinski": "Pass" if violations <= 1 else "Fail",
        "Veber": "Pass" if (rotb <= 10 and tpsa <= 140) else "Fail",
    })

df = pd.DataFrame(rows).sort_values("QED", ascending=False)
df.to_csv(DATA / "physicochemical_profiles.csv", index=False)

print("=== Table 2 ===")
print(df.to_string(index=False))
print("\nQED ranking: " + " > ".join(
    f"{r.Compound} ({r.QED})" for r in df.itertuples()))
print("\nThe Formula column is a check: compare each against PubChem for the "
      "CID shown. A mismatch means compounds.py still holds a wrong structure.")

with open(DATA / "physicochemical_profiles.json", "w") as fh:
    json.dump(df.to_dict(orient="records"), fh, indent=2)
