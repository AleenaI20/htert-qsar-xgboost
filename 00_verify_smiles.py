"""
00_verify_smiles.py

Confirms that the six target-compound structures defined in compounds.py match
their PubChem records, by comparing InChIKey connectivity blocks.

Run before any analysis that depends on those structures. Writes
verify_smiles_report.json.

Needs internet; run on a login node.

    python 00_verify_smiles.py
"""

import json
import sys

import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

from compounds import COMPOUNDS

RDLogger.DisableLog("rdApp.*")

PUBCHEM = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}"
           "/property/SMILES,CanonicalSMILES,MolecularFormula,"
           "MolecularWeight,InChIKey/JSON")


def describe(smiles):
    """Formula, molecular weight, canonical SMILES and InChIKey."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mw": Descriptors.MolWt(mol),
        "canonical": Chem.MolToSmiles(mol, canonical=True),
        "inchikey": MolToInchiKey(mol),
    }


def fetch_pubchem(cid):
    """Reference record from PubChem. Returns None if unreachable."""
    try:
        resp = requests.get(PUBCHEM.format(cid=cid), timeout=30)
        resp.raise_for_status()
        props = resp.json()["PropertyTable"]["Properties"][0]
    except Exception as exc:                                    # noqa: BLE001
        print(f"    PubChem lookup failed for CID {cid}: {exc}", file=sys.stderr)
        return None
    smiles = props.get("SMILES") or props.get("CanonicalSMILES")
    return {
        "smiles": smiles,
        "formula": props.get("MolecularFormula"),
        "mw": float(props["MolecularWeight"]) if props.get("MolecularWeight") else None,
        "inchikey": props.get("InChIKey"),
    }


def skeleton(inchikey):
    """First block of an InChIKey: the connectivity hash."""
    return inchikey.split("-")[0] if inchikey else None


def main():
    report = {}
    failures = []
    print(f"{'Compound':<12} {'CID':<11} {'formula':<16} {'MW':>8}  match  InChIKey")

    for name, (cid, smiles, _klass) in COMPOUNDS.items():
        local = describe(smiles)
        ref = fetch_pubchem(cid)
        if local is None:
            print(f"{name:<12} {cid:<11} UNPARSEABLE SMILES in compounds.py")
            failures.append(name)
            continue

        match = (skeleton(local["inchikey"]) == skeleton(ref["inchikey"])) if ref else None
        if match is False:
            failures.append(name)
        flag = {True: "yes", False: "NO", None: "n/a"}[match]
        print(f"{name:<12} {cid:<11} {local['formula']:<16} {local['mw']:8.2f}  "
              f"{flag:<5}  {local['inchikey']}")

        report[name] = {"cid": cid, "local": local, "pubchem": ref,
                        "matches_pubchem": match}

    print()
    if failures:
        print(f"Structures not matching PubChem: {', '.join(failures)}")
        print("Correct compounds.py before running the analysis.")
    else:
        print("All six structures match their PubChem records.")

    with open("verify_smiles_report.json", "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    print("Wrote verify_smiles_report.json")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
