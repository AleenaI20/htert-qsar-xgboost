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
| `scripts/00_verify_smiles.py` | Verifies each structure against PubChem by InChIKey |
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
```

Step 3 fits 15 cells x 60 configurations x 5 folds, which is 4,500 models. On a
cluster, run it as a job array instead:

```bash
sbatch slurm/benchmark_array.sbatch
python scripts/03_benchmark_all_tuned.py --combine
sbatch slurm/analysis.sbatch
```

Outputs land in `data/` and `figures/`.

---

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
`scripts/compounds.py`, and verified against PubChem by
`00_verify_smiles.py`. Do not hard-code SMILES anywhere else.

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
