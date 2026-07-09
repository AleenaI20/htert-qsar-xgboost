"""
Prospective predictions for six target compounds.
Reproduces Section 3.4 of Iraqui & Dang (2026).
Applicability domain: 5th percentile of LOO max-Tanimoto distribution
"""

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem import Descriptors
from rdkit.Chem.SaltRemover import SaltRemover
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
import json, joblib

# ── Six target compounds from paper ──────────────────────────────────────────
# CIDs exactly as stated in paper Introduction
compounds = {
    'BIBR1532':    ('9927531',  'O=C(Nc1ccc(C(=O)Nc2ccccc2)cc1)/C=C(\\C)c1ccc2ccccc2c1'),
    'Zidovudine':  ('35370',    'CC1=CN([C@@H]2C[C@H](N=[N+]=[N-])[C@@H](CO)O2)C(=O)NC1=O'),
    'Raltitrexed': ('5353562',  'CN(Cc1cnc2cc(NC(=O)c3ccc(N)cc3)ccc2n1)c1ccc(F)cc1'),
    'Allicin':     ('65036',    'O=S(CC=C)CC=C'),
    'EGCG':        ('65064',    'O=C(O[C@@H]1Cc2c(O)cc(O)cc2O[C@H]1c1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1'),
    'Quercetin':   ('5280343',  'O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12'),
}

# ── Load training data and model ──────────────────────────────────────────────
df_train   = pd.read_csv('data/htert_curated_dataset.csv')
X_union    = np.load('data/X_union.npy')
y          = np.load('data/y_pIC50.npy')
idx_tr     = np.load('data/idx_train.npy').astype(int)
model      = joblib.load('data/xgboost_final_model.pkl')
desc_kept  = json.load(open('data/descriptor_names_kept.json'))
best_params = json.load(open('data/best_params.json'))

X_tr = X_union[idx_tr]
y_tr = y[idx_tr]

gen = GetMorganGenerator(radius=2, fpSize=2048)

# ── Helper: standardise and featurise a SMILES ───────────────────────────────
remover = SaltRemover()

def featurise(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None, None
        mol = remover.StripMol(mol, dontRemoveEverything=True)
        if mol is None or mol.GetNumAtoms() == 0:
            return None, None
        # Largest fragment
        frags = Chem.GetMolFrags(mol, asMols=True)
        if len(frags) > 1:
            mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        if mol is None or mol.GetNumAtoms() == 0:
            return None, None
        fp = gen.GetFingerprintAsNumPy(mol)
        desc_vals = []
        for name, func in Descriptors.descList:
            if name == 'Ipc':
                continue
            try:
                v = func(mol)
            except Exception:
                v = np.nan
            desc_vals.append((name, v))
        desc_dict  = dict(desc_vals)
        desc_array = np.array([desc_dict.get(n, np.nan) for n in desc_kept])
        x = np.concatenate([fp, desc_array]).reshape(1, -1)
        return x, mol
    except Exception:
        return None, None

# ── Applicability domain threshold ───────────────────────────────────────────
# From paper: "fifth percentile of the leave-one-out maximum-similarity
# distribution within the training set"
print("Computing applicability domain threshold...")
train_smiles = df_train['std_smiles'].tolist()
train_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in train_smiles]
train_fps_tr = [train_fps[i] for i in idx_tr]

loo_max_sims = []
for i, fp_i in enumerate(train_fps_tr):
    other_fps = [fp_j for j, fp_j in enumerate(train_fps_tr) if j != i]
    sims = DataStructs.BulkTanimotoSimilarity(fp_i, other_fps)
    loo_max_sims.append(max(sims))

domain_threshold = np.percentile(loo_max_sims, 5)
print(f"Domain threshold (5th percentile): {domain_threshold:.3f}")
# Expected from paper: 0.31

# ── Check which target compounds are in training set ─────────────────────────
# From paper: EGCG and BIBR1532 are in training set
# Their predictions are reported as out-of-fold cross-validated values
train_set = set(df_train['std_smiles'].tolist())

# ── Predict for each compound ─────────────────────────────────────────────────
results = []
for name, (cid, smi) in compounds.items():
    x, mol = featurise(smi)
    if x is None:
        print(f"ERROR: Could not parse {name}")
        continue

    std_smi = Chem.MolToSmiles(mol, canonical=True)
    in_training = std_smi in train_set

    # Applicability domain
    fp_query = gen.GetFingerprint(mol)
    sims = DataStructs.BulkTanimotoSimilarity(fp_query, train_fps_tr)
    max_tanimoto = max(sims)
    in_domain = max_tanimoto >= domain_threshold

    # Prediction
    if in_training:
        # Out-of-fold prediction for training compounds
        xgb = XGBRegressor(**best_params, random_state=42,
                            n_jobs=-1, verbosity=0)
        oof_preds = cross_val_predict(xgb, X_tr, y_tr,
                                       cv=KFold(n_splits=5, shuffle=True,
                                                random_state=42))
        # Find this compound's index in training set
        tr_smiles = [train_smiles[i] for i in idx_tr]
        try:
            comp_idx = tr_smiles.index(std_smi)
            pred_pIC50 = oof_preds[comp_idx]
        except ValueError:
            pred_pIC50 = model.predict(x)[0]
        domain_label = 'In (training)'
    else:
        pred_pIC50 = model.predict(x)[0]
        domain_label = 'In' if in_domain else 'Out'

    pred_IC50_nM = 10 ** (-pred_pIC50) * 1e9
    results.append({
        'Compound':      name,
        'Pred_pIC50':    round(pred_pIC50, 2),
        'Pred_IC50_nM':  round(pred_IC50_nM, 1),
        'Max_Tanimoto':  round(max_tanimoto, 2),
        'Domain':        domain_label,
    })
    print(f"{name}: pIC50={pred_pIC50:.2f}, IC50~{pred_IC50_nM:.1f} nM, "
          f"Tanimoto={max_tanimoto:.2f}, Domain={domain_label}")

df_pred = pd.DataFrame(results)
df_pred.to_csv('data/prospective_predictions.csv', index=False)
print("\nExpected results (Table 1 of paper):")
print("Allicin: 6.19 / 642.0 nM / 0.27 / Out")
print("EGCG:    5.76 / 1752.7 nM / 1.00 / In (training)")
print("Quercetin: 5.74 / 1805.7 nM / 0.44 / In")
print("Raltitrexed: 5.27 / 5328.5 nM / 0.24 / Out")
print("BIBR1532: 5.24 / 5793.2 nM / 1.00 / In (training)")
print("Zidovudine: 5.12 / 7526.6 nM / 0.46 / In")
