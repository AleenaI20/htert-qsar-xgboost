"""
00_verify_smiles.py

Verifies the six target-compound structures against PubChem, and against the
two conflicting SMILES dictionaries in the original repository
(05_prospective_predictions.py and 06_physicochemical_profiling.py).

Run this FIRST. Its output determines whether Table 1 of the manuscript is
correct or has to be regenerated.

Needs internet. Run on an Explorer login node, not a compute node.

    python 00_verify_smiles.py
"""

import json
import sys

import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

# SMILES exactly as they appear in the original 05_prospective_predictions.py
S05 = {
    "BIBR1532":    r"O=C(Nc1ccc(C(=O)Nc2ccccc2)cc1)/C=C(\C)c1ccc2ccccc2c1",
    "Zidovudine":  "CC1=CN([C@@H]2C[C@H](N=[N+]=[N-])[C@@H](CO)O2)C(=O)NC1=O",
    "Raltitrexed": "CN(Cc1cnc2cc(NC(=O)c3ccc(N)cc3)ccc2n1)c1ccc(F)cc1",
    "Allicin":     "O=S(CC=C)CC=C",
    "EGCG":        "O=C(O[C@@H]1Cc2c(O)cc(O)cc2O[C@H]1c1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1",
    "Quercetin":   "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
}

# SMILES exactly as they appear in the original 06_physicochemical_profiling.py
S06 = {
    "BIBR1532":    r"O=C(/C=C(/C)c1ccc2ccccc2c1)Nc1ccccc1C(=O)O",
    "Zidovudine":  "CC1=CN([C@@H]2C[C@H](N=[N+]=[N-])[C@@H](CO)O2)C(=O)NC1=O",
    "Raltitrexed": "CC1=NC(=O)C2=C(N1)C=CC(=C2)CN(C)C3=CC=C(S3)C(=O)N[C@@H](CCC(=O)O)C(=O)O",
    "Allicin":     "C=CCSS(=O)CC=C",
    "EGCG":        "O=C(O[C@@H]1Cc2c(O)cc(O)cc2O[C@H]1c1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1",
    "Quercetin":   "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
}

# PubChem CIDs exactly as stated in the manuscript Introduction
CIDS = {
    "BIBR1532": 9927531,
    "Zidovudine": 35370,
    "Raltitrexed": 135400182,
    "Allicin": 65036,
    "EGCG": 65064,
    "Quercetin": 5280343,
}

# Molecular weights as printed in Table 2 of the manuscript
TABLE2_MW = {
    "Allicin": 162.3, "EGCG": 458.4, "Quercetin": 302.2,
    "Raltitrexed": 458.5, "BIBR1532": 331.36, "Zidovudine": 267.2,
}

PUBCHEM = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}"
           "/property/SMILES,CanonicalSMILES,MolecularFormula,"
           "MolecularWeight,InChIKey/JSON")


def describe(smiles):
    """Return formula, MW, canonical SMILES and InChIKey, or None if unparseable."""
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
    """Fetch reference structure from PubChem. Returns None on any failure."""
    try:
        resp = requests.get(PUBCHEM.format(cid=cid), timeout=30)
        resp.raise_for_status()
        props = resp.json()["PropertyTable"]["Properties"][0]
    except Exception as exc:                      # noqa: BLE001
        print(f"    PubChem lookup failed for CID {cid}: {exc}", file=sys.stderr)
        return None
    # PubChem renamed CanonicalSMILES to SMILES in 2025; accept either.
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
    print("=" * 100)
    print("STRUCTURE VERIFICATION")
    print("=" * 100)

    for name in TABLE2_MW:
        print(f"\n### {name}  (PubChem CID {CIDS[name]})")
        ref = fetch_pubchem(CIDS[name])
        d05, d06 = describe(S05[name]), describe(S06[name])

        rows = [("PubChem", ref), ("script05", d05), ("script06", d06)]
        print(f"  {'source':<10} {'formula':<18} {'MW':>9} {'dMW vs Table2':>14}  InChIKey")
        for label, d in rows:
            if d is None:
                print(f"  {label:<10} UNAVAILABLE / UNPARSEABLE")
                continue
            mw = d["mw"] if d["mw"] is not None else float("nan")
            print(f"  {label:<10} {str(d['formula']):<18} {mw:9.2f} "
                  f"{mw - TABLE2_MW[name]:14.2f}  {d['inchikey']}")

        ref_skel = skeleton(ref["inchikey"]) if ref else None
        v05 = skeleton(d05["inchikey"]) == ref_skel if (ref and d05) else None
        v06 = skeleton(d06["inchikey"]) == ref_skel if (ref and d06) else None

        same = (d05 and d06 and d05["inchikey"] == d06["inchikey"])
        print(f"  script05 matches PubChem skeleton : {v05}")
        print(f"  script06 matches PubChem skeleton : {v06}")
        print(f"  script05 and script06 identical   : {bool(same)}")

        report[name] = {
            "cid": CIDS[name],
            "pubchem": ref,
            "script05": d05,
            "script06": d06,
            "script05_matches_pubchem": v05,
            "script06_matches_pubchem": v06,
            "scripts_agree": bool(same),
            "table2_mw": TABLE2_MW[name],
        }

    print("\n" + "=" * 100)
    print("VERDICT")
    print("=" * 100)
    bad05 = [n for n, r in report.items() if r["script05_matches_pubchem"] is False]
    bad06 = [n for n, r in report.items() if r["script06_matches_pubchem"] is False]
    print(f"  script05 WRONG for : {', '.join(bad05) if bad05 else 'none'}")
    print(f"  script06 WRONG for : {', '.join(bad06) if bad06 else 'none'}")
    if bad05:
        print("\n  Table 1 and Figure 5 of the manuscript were generated by script 05.")
        print("  If that script produced the published numbers, those numbers are")
        print("  predictions for the wrong molecules and must be regenerated.")
    if not bad05 and not bad06:
        print("\n  Both scripts agree with PubChem. Table 1 structures are sound.")

    with open("verify_smiles_report.json", "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    print("\nWrote verify_smiles_report.json")


if __name__ == "__main__":
    main()
