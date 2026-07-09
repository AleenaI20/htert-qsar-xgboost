"""
Physicochemical and drug-likeness profiling.
Reproduces Section 2.4 and Table 2 of Iraqui & Dang (2026).
All properties calculated with RDKit.
"""

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, QED
import pandas as pd

compounds = {
    'Allicin':     'C=CCSS(=O)CC=C',
    'EGCG':        'O=C(O[C@@H]1Cc2c(O)cc(O)cc2O[C@H]1c1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1',
    'Quercetin':   'O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12',
    'Raltitrexed': 'CC1=NC(=O)C2=C(N1)C=CC(=C2)CN(C)C3=CC=C(S3)C(=O)N[C@@H](CCC(=O)O)C(=O)O',
    'BIBR1532':    'O=C(/C=C(/C)c1ccc2ccccc2c1)Nc1ccccc1C(=O)O',
    'Zidovudine':  'CC1=CN([C@@H]2C[C@H](N=[N+]=[N-])[C@@H](CO)O2)C(=O)NC1=O',
}

results = []
for name, smi in compounds.items():
    mol = Chem.MolFromSmiles(smi)

    mw    = Descriptors.MolWt(mol)
    clogp = Descriptors.MolLogP(mol)
    hbd   = rdMolDescriptors.CalcNumHBD(mol)
    hba   = rdMolDescriptors.CalcNumHBA(mol)
    tpsa  = Descriptors.TPSA(mol)
    rotb  = rdMolDescriptors.CalcNumRotatableBonds(mol)
    arom  = rdMolDescriptors.CalcNumAromaticRings(mol)
    qed   = QED.qed(mol)

    # Lipinski Rule of 5
    # From paper: MW<=500, logP<=5, HBD<=5, HBA<=10
    # "compliant with at most one violation"
    lipinski_viols = sum([
        mw > 500,
        clogp > 5,
        hbd > 5,
        hba > 10,
    ])

    # Veber criteria: rotatable bonds<=10 AND TPSA<=140
    veber = 'Pass' if (rotb <= 10 and tpsa <= 140) else 'Fail'

    results.append({
        'Compound':       name,
        'MW (Da)':        round(mw, 2),
        'cLogP':          round(clogp, 2),
        'HBD':            hbd,
        'HBA':            hba,
        'TPSA (A2)':      round(tpsa, 1),
        'QED':            round(qed, 3),
        'Lipinski (viol)': lipinski_viols,
        'Veber':          veber,
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))
df.to_csv('data/physicochemical_profiles.csv', index=False)

print("\nExpected Table 2 from paper:")
print("Allicin:    162.3 / 1.76 / 0 / 2 / 17.1  / 0.452 / 0 / Pass")
print("EGCG:       458.4 / 2.23 / 8 /11 / 197.4 / 0.212 / 2 / Fail")
print("Quercetin:  302.2 / 1.99 / 5 / 7 / 131.4 / 0.434 / 0 / Pass")
print("Raltitrexed:458.5 / 1.98 / 4 / 7 / 152.7 / 0.380 / 0 / Fail")
print("BIBR1532:   331.36/ 4.58 / 2 / 2 / 66.4  / 0.688 / 0 / Pass")
print("Zidovudine: 267.2 /-0.20 / 2 / 5 / 133.1 / 0.445 / 0 / Pass")
