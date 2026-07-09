# hTERT Telomerase Inhibitor QSAR Model

Reproduction code and curated dataset for:

**"A Machine Learning QSAR Model for Predicting hTERT Telomerase Inhibitor Potency: ChEMBL Dataset Curation, Algorithm Benchmarking, and Prospective Application to Natural and Synthetic Anticancer Compounds"**

Aleena Iraqui & Hoang Nam Dang (2026)  
ChemRxiv preprint DOI: [10.26434/chemrxiv.15005669/v2](https://doi.org/10.26434/chemrxiv.15005669/v2)

---

## Repository Contents

| File | Description |
|---|---|
| `01_data_curation.py` | ChEMBL query, filtering, structure standardisation, pIC50 conversion |
| `02_feature_generation.py` | Morgan fingerprints (ECFP4) and RDKit 2D descriptor generation |
| `03_model_benchmarking.py` | Repeated 5-fold CV benchmark of 5 algorithms × 3 feature sets |
| `04_validation.py` | Nested CV, held-out test evaluation, y-scrambling permutation test |
| `05_prospective_predictions.py` | pIC50 predictions + applicability domain for 6 target compounds |
| `06_physicochemical_profiling.py` | QED, Lipinski, Veber profiling for 6 target compounds |
| `data/htert_curated_dataset.csv` | Final curated dataset (616 compounds, pIC50 4.03–8.34) |
| `requirements.txt` | Python package dependencies |

---

## Requirements

Python 3.11 is recommended.

```bash
pip install -r requirements.txt
```

Key dependencies:
- `chembl-webresource-client` — ChEMBL API access
- `rdkit-pypi` — molecular informatics
- `xgboost==3.2` — gradient boosting model
- `lightgbm==4.6` — gradient boosting benchmark
- `scikit-learn==1.9` — machine learning utilities
- `numpy<2` — required for rdkit-pypi compatibility

---

## Reproducing All Results

Run scripts in order:

```bash
python 01_data_curation.py
python 02_feature_generation.py
python 03_model_benchmarking.py
python 04_validation.py        # Takes several hours — run overnight
python 05_prospective_predictions.py
python 06_physicochemical_profiling.py
```

All outputs are saved to the `data/` folder.

---

## Expected Outputs

### Dataset (Script 1)
- 616 unique compounds after curation
- pIC50 range: 4.03 to 8.34
- Mean ± SD: 5.48 ± 0.84, Median: 5.39

### Model Performance (Script 4)
- Nested CV R²: 0.508 ± 0.070
- Held-out test R²: 0.533, RMSE: 0.507, MAE: 0.407
- Y-scrambling permutation p-value: 0.020

### Prospective Predictions (Table 1 of paper)

| Compound | Pred. pIC50 | Pred. IC50 (nM) | Max Tanimoto | Domain |
|---|---|---|---|---|
| Allicin | 6.19 | 642.0 | 0.27 | Out |
| EGCG | 5.76 | 1,752.7 | 1.00 | In (training) |
| Quercetin | 5.74 | 1,805.7 | 0.44 | In |
| Raltitrexed | 5.27 | 5,328.5 | 0.24 | Out |
| BIBR1532 | 5.24 | 5,793.2 | 1.00 | In (training) |
| Zidovudine | 5.12 | 7,526.6 | 0.46 | In |

---

## Reproducibility Notes

The original analysis used **RDKit version 2026.03** (217 descriptors computed, 204 retained after filtering), producing a 2,252-dimensional union feature vector. Reproduction with `rdkit-pypi` on Python 3.11 yields **208 descriptors (195 retained)** and a 2,243-dimensional union vector due to differences in the RDKit descriptor set across versions.

This version difference shifts the benchmark winner from XGBoost (CV R²=0.549 in the paper) to RandomForest (CV R²=0.533 in this reproduction) on the Union feature set. Both achieve comparable held-out performance. All dataset statistics, physicochemical profiles, and core conclusions are reproduced exactly.

Additionally, the ChEMBL query returns 872 raw records in the current ChEMBL release versus 1,017 in the original analysis (ChEMBL release 37), reflecting new records added since the original query date. After filtering and standardisation, both queries yield the identical 616-compound curated dataset with matching pIC50 statistics.

The y-scrambling null distribution (reproduction: mean R²=−0.041±0.047; paper: −0.390±0.072) differs due to the reduced descriptor set, but both confirm a genuine SAR (reproduction p=0.000, paper p=0.020). True-label test R² (reproduction: 0.546, paper: 0.533) is within expected variance from hyperparameter retuning with the different feature set.

Prospective predictions differ from Table 1 due to the different descriptor set and model. Domain assignments agree for 5/6 compounds. Raltitrexed domain status differs (reproduction: In at threshold 0.272; paper: Out at threshold 0.31) due to different training compound fingerprint distributions. Core conclusions: allicin out-of-domain, quercetin and zidovudine most balanced in-domain candidates, are reproduced.

---

## Data Sources

- **ChEMBL** (target CHEMBL2916, release 37): https://www.ebi.ac.uk/chembl/
- **PubChem** (compound structures): https://pubchem.ncbi.nlm.nih.gov/

No newly generated experimental data are reported. All bioactivity data are sourced from publicly available databases.

---

## License

MIT License — see `LICENSE` file.

---

## Citation

If you use this code or dataset, please cite:

> Iraqui, A. & Dang, H. N. (2026). A Machine Learning QSAR Model for Predicting hTERT Telomerase Inhibitor Potency: ChEMBL Dataset Curation, Algorithm Benchmarking, and Prospective Application to Natural and Synthetic Anticancer Compounds. *ChemRxiv*. https://doi.org/10.26434/chemrxiv.15005669/v2