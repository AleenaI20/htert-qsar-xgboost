#!/bin/bash
#SBATCH --job-name=htert-bench
#SBATCH --partition=short
#SBATCH --array=0-14
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/bench_%A_%a.out
#SBATCH --error=logs/bench_%A_%a.err

# One array task per algorithm-by-feature cell. This is the heavy step:
# 15 cells x 60 configurations x 5 inner folds = 4,500 model fits.
# The MLP and SVR cells on the 2,000+ dimensional union features are the
# slowest; raise --time if they hit the wall.
#
# Submit:   mkdir -p logs && sbatch slurm/benchmark_array.sbatch
# Combine:  python scripts/03_benchmark_all_tuned.py --combine

set -euo pipefail

module purge
# Activate the htert environment. Adjust for your installation.
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
eval "$(~/bin/micromamba shell hook -s bash)"
micromamba activate htert

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
export PYTHONPATH="$SLURM_SUBMIT_DIR/scripts:${PYTHONPATH:-}"

echo "Host: $(hostname)   cell: $SLURM_ARRAY_TASK_ID   start: $(date)"
python scripts/03_benchmark_all_tuned.py --cell "$SLURM_ARRAY_TASK_ID"
echo "done: $(date)"
