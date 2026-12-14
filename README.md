# hTERT Telomerase Inhibitor QSAR Model

Code and curated dataset for:

**"A Machine Learning QSAR Model for Predicting hTERT Telomerase Inhibitor Potency: ChEMBL Dataset Curation, Algorithm Benchmarking, and Model-Based Prioritisation of Natural and Synthetic Anticancer Compounds"**

Aleena Iraqui and Hoang Nam Dang (2026)
ChemRxiv preprint: [10.26434/chemrxiv.15005669/v2](https://doi.org/10.26434/chemrxiv.15005669/v2)

> **Status.** This repository holds the revised analysis prepared for peer
> review. The entire pipeline was re-executed in a single version-pinned
> environment, so every number in the manuscript comes from one documented run.
> `environment.yml` and `requirements-lock.txt` record that environment exactly.

---

## Contents

| File | Purpose |
|---|---|
| `scripts/compounds.py` | Single source of truth for the six target compounds |
| `scripts/00_verify_smiles.py` | Confirms each structure against PubChem by InChIKey |
| `scripts/01_data_curation.py` | ChEMBL query, filtering, standardisation, assay metadata |
| `scripts/02_feature_generation.py` | Morgan fingerprints, RDKit descriptors, Murcko scaffolds |
| `scripts/03_benchmark_all_tuned.py` | 5 algorithms x 3 feature sets, identical tuning budget |
| `scripts/04_scaffold_split.py` | Bemis-Murcko split against random split |
| `scripts/05_validation.py` | Nested CV, held-out test, y-scrambling, importance |
| `scripts/06_prospective_predictions.py` | Predictions, applicability domain, reliability curve |
| `scripts/07_error_analysis.py` | Nearest neighbours, chemotype census, shrinkage |
| `scripts/08_physicochemical_profiling.py` | QED, Lipinski, Veber |
| `scripts/09_figures.py` | All figures at 600 dpi |
| `data/htert_curated_dataset.csv` | Final curated dataset |
| `slurm/` | Job scripts for a Slurm cluster |

---

## Installation

```bash
conda create -n htert python=3.11
conda activate htert
conda install -c conda-forge rdkit scikit-learn xgboost lightgbm \
    numpy pandas scipy joblib matplotlib requests
pip install chembl-webresource-client
```

To reproduce the published numbers exactly, use the pinned environment instead:

```bash
conda env create -f environment.yml
conda activate htert
```

On a cluster, `slurm/00_setup_env.sh` does this and writes both lock files.

---

## Reproducing all results

```bash
export PYTHONPATH=$PWD/scripts:$PYTHONPATH
mkdir -p data logs figures

python scripts/00_verify_smiles.py          # needs internet
python scripts/01_data_curation.py          # needs internet
python scripts/02_feature_generation.py
python scripts/03_benchmark_all_tuned.py    # slow, see note
python scripts/04_scaffold_split.py
python scripts/05_validation.py
python scripts/06_prospective_predictions.py
python scripts/07_error_analysis.py
python scripts/08_physicochemical_profiling.py
python scripts/09_figures.py
python scripts/10_fingerprint_collisions.py
```

`09_figures.py` needs the intermediate arrays in `data/*.npy`, which are gitignored.
Run steps 04 and 05 first.

Step 3 fits 15 cells x 60 configurations x 5 folds, which is 4,500 models. On a
cluster, run it as a job array instead:

```bash
sbatch slurm/benchmark_array.sbatch
python scripts/03_benchmark_all_tuned.py --combine
sbatch slurm/analysis.sbatch
```

Outputs land in `data/` and `figures/`.

---

---

## Results

**Model selection.** Each of the fifteen algorithm-by-feature combinations
received an identical budget of 60 randomised-search configurations under
five-fold cross-validation. Best cross-validated R-squared:

| Algorithm | Fingerprint | Descriptor | Union |
|---|---|---|---|
| XGBoost | 0.497 | 0.529 | **0.544** |
| LightGBM | 0.469 | 0.523 | 0.543 |
| Random forest | 0.510 | 0.520 | 0.537 |
| SVR | 0.487 | 0.512 | 0.486 |
| MLP | -0.174 | 0.161 | -0.449 |

XGBoost on the union representation ranks first, but the three tree
ensembles are separated by less than 0.01 against a fold-to-fold standard
deviation near 0.06, so they are not reliably distinguishable.

**Validation of the selected model.**

| Measure | Value |
|---|---|
| Nested cross-validation R-squared | 0.525 +/- 0.054 |
| Held-out R-squared, random split | 0.540 (RMSE 0.503, MAE 0.403) |
| Held-out R-squared, scaffold split | 0.210 (RMSE 0.769, MAE 0.567) |
| y-scrambling, 1,000 permutations | permuted R-squared -0.275 +/- 0.115; p < 0.001 |
| Shrinkage slope, predicted on observed | 0.574 |

The scaffold split assigns whole Bemis-Murcko groups so that no core
appears in both partitions. The gap between the two held-out figures is the
difference between interpolating among analogues and extrapolating to
unseen scaffolds; the scaffold figure is the one to quote for novel
chemistry.

**Feature importance.** Physicochemical descriptors carry 68.0 +/- 2.3% of
positive permutation importance across ten model refits, fingerprint bits
the remainder. Only the two leading features are stable in identity:
SlogP_VSA10 first and FP_1733 second in all ten replicates. Below those
two, rankings do not reproduce. SlogP_VSA10 is also the strongest
data-level correlate of potency (Spearman rho = +0.35, p = 7e-19).

**Predictions for the six target compounds.** EGCG and BIBR1532 are in the
training set, so their values are out-of-fold. Domain status is at the
fifth percentile of the leave-one-out similarity distribution
(threshold 0.272).

| Compound | Pred. pIC50 | Pred. IC50 (nM) | Max Tanimoto | Domain |
|---|---|---|---|---|
| Allicin | 6.07 | 846 | 0.27 | Out |
| Quercetin | 6.01 | 985 | 0.44 | In |
| EGCG | 5.39 | 4,041 | 1.00 | In (training) |
| Raltitrexed | 5.37 | 4,264 | 0.24 | Out |
| Zidovudine | 5.36 | 4,361 | 0.45 | In |
| BIBR1532 | 5.12 | 7,519 | 1.00 | In (training) |

The lower four are within 0.3 log units of each other, below the model's
own mean absolute error, so their ordering is not meaningful. Raising the
domain threshold to the tenth percentile moves quercetin and zidovudine
out of domain, so in-domain status for the non-training compounds is not
robust.

**Known limits of the representation.** Morgan fingerprints are generated
without chirality and the RDKit 2D descriptors are stereochemistry-blind,
so 44 compounds (7.1%) share a fingerprint with another compound, in 20
groups; three groups span more than 1.0 log units. BIBR1532 sits in one of
them: its E isomer (CHEMBL27323, pIC50 6.55) and Z isomer (CHEMBL282105,
5.30) map to identical feature vectors. This imposes an RMSE floor of
0.354 log units within the affected compounds, about 0.095 across the full
dataset.

## Notes on reproducibility

**Software versions.** Descriptor counts from `rdkit.Chem.Descriptors.descList`
change between RDKit releases, which changes the width of the feature vector
and therefore the fitted model. The version used is recorded in
`data/provenance_features.json` and pinned in `environment.yml`. Reproduction
with a different RDKit release will give a different descriptor count and
slightly different results.

**ChEMBL release.** `01_data_curation.py` queries the live ChEMBL API and writes
the release identifier to `data/provenance_curation.json`. Later releases return
more records, so dataset size and model performance will drift from the
published figures. The curated dataset as used in the manuscript is committed to
`data/` so results can be reproduced without re-querying.

**Randomness.** All splits, searches and permutations use a fixed seed
(`RANDOM_STATE = 42` in `scripts/compounds.py`).

**Structures.** The six target compounds are defined once, in
`scripts/compounds.py`, with SMILES and CIDs taken from PubChem and confirmed
by `00_verify_smiles.py`. Every script imports them from there.

---

## Mapping of output files to the manuscript

| Repository file | Manuscript item |
|---|---|
| data/S1_assay_distribution.csv, data/S1_bao_distribution.csv | ESI Table S1 |
| data/S2_benchmark_all_tuned.csv | ESI Table S3 |
| data/ad_thresholds.json | ESI Table S4(a) |
| data/S4_ad_reliability_curve.csv | ESI Table S4(b) and Figure S1 |
| data/prospective_predictions.csv | Main Table 1 and Figure 5 |
| data/physicochemical_profiles.csv | Main Table 2 |
| data/feature_importance.csv, data/feature_direction.csv | Figure 4 |
| data/S3_scaffold_vs_random.csv | Section 3.2 (not in the ESI) |
| data/S5_*.csv | Discussion: BIBR1532 neighbours, chemotype census, shrinkage (not in the ESI) |
| data/fingerprint_collisions.csv, data/fingerprint_collisions_summary.json | Discussion: fingerprint-collision analysis (44 compounds, 20 groups, RMSE floor 0.354) |

The file prefixes S1 to S5 are internal and do not match the ESI numbering.

---

## Data sources

- ChEMBL, target CHEMBL2916: https://www.ebi.ac.uk/chembl/
- PubChem, compound structures: https://pubchem.ncbi.nlm.nih.gov/

No new experimental data are reported. All predictions are computational
hypotheses and require experimental confirmation by TRAP assay or an equivalent
biochemical method.

---

## License

MIT. See `LICENSE`.

---

## Citation

> Iraqui, A. and Dang, H. N. (2026). A Machine Learning QSAR Model for Predicting
> hTERT Telomerase Inhibitor Potency. *ChemRxiv*.
> https://doi.org/10.26434/chemrxiv.15005669/v2
