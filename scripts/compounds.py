"""
Target compounds for the model-based prioritisation (Methods 2.5).

SMILES and PubChem CIDs are the PubChem records for each compound;
00_verify_smiles.py confirms them by InChIKey. Every script that needs these
structures imports them from here.
"""
COMPOUNDS = {
    "Allicin": (
        65036,
        r"C=CCSS(=O)CC=C",
        "Natural organosulfur",
    ),
    "EGCG": (
        65064,
        r"C1[C@H]([C@H](OC2=CC(=CC(=C21)O)O)C3=CC(=C(C(=C3)O)O)O)OC(=O)C4=CC(=C(C(=C4)O)O)O",
        "Natural polyphenol",
    ),
    "Quercetin": (
        5280343,
        r"C1=CC(=C(C=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O)O)O",
        "Natural flavonoid",
    ),
    "Raltitrexed": (
        135400182,
        r"CC1=NC2=C(C=C(C=C2)CN(C)C3=CC=C(S3)C(=O)N[C@@H](CCC(=O)O)C(=O)O)C(=O)N1",
        "Antifolate (FDA-approved)",
    ),
    "BIBR1532": (
        9927531,
        r"C/C(=C\C(=O)NC1=CC=CC=C1C(=O)O)/C2=CC3=CC=CC=C3C=C2",
        "Non-nucleoside synthetic",
    ),
    "Zidovudine": (
        35370,
        r"CC1=CN(C(=O)NC1=O)[C@H]2C[C@@H]([C@H](O2)CO)N=[N+]=[N-]",
        "NRTI (FDA-approved)",
    ),
}

RANDOM_STATE = 42
