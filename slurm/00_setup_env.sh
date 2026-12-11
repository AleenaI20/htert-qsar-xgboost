#!/bin/bash
# 00_setup_env.sh
# Run interactively on an Explorer LOGIN node (needs internet).
#   bash slurm/00_setup_env.sh
#
# This creates the pinned environment that replaces the lost one. Whatever
# versions this installs become the versions reported in the manuscript.

set -euo pipefail

module purge
module load anaconda3/2024.06

ENV_NAME=htert

conda create -y -n "$ENV_NAME" python=3.11
# shellcheck disable=SC1091
source activate "$ENV_NAME"

conda install -y -c conda-forge \
    rdkit \
    scikit-learn \
    xgboost \
    lightgbm \
    numpy \
    pandas \
    scipy \
    joblib \
    matplotlib \
    requests

pip install chembl-webresource-client

echo
echo "=== RECORD THESE VERSIONS: they go into Methods 2.2 and 2.3 ==="
python - <<'PY'
import rdkit, sklearn, xgboost, lightgbm, numpy, pandas, scipy, sys
from rdkit.Chem import Descriptors
print("python      ", sys.version.split()[0])
print("rdkit       ", rdkit.__version__)
print("scikit-learn", sklearn.__version__)
print("xgboost     ", xgboost.__version__)
print("lightgbm    ", lightgbm.__version__)
print("numpy       ", numpy.__version__)
print("pandas      ", pandas.__version__)
print("scipy       ", scipy.__version__)
print("RDKit 2D descriptors available:", len(Descriptors.descList))
PY

conda env export --no-builds > environment.yml
pip freeze > requirements-lock.txt

echo
echo "Wrote environment.yml and requirements-lock.txt."
echo "Commit BOTH. They replace the requirements.txt currently in the repo,"
echo "which belongs to a different project (Flask, biopython, no rdkit)."
