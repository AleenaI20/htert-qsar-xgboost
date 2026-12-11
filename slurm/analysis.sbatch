#!/bin/bash
#SBATCH --job-name=htert-analysis
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH --output=logs/analysis_%j.out
#SBATCH --error=logs/analysis_%j.err

# Runs scaffold split, validation, predictions, error analysis, profiling and
# figures, in order. Run AFTER the benchmark array has finished and been
# combined.
#
#   sbatch slurm/analysis.sbatch
#
# The 1000-permutation y-scrambling dominates the runtime. If you also want
# the 50-permutation retuned variant, add --retune-perms to the 05 line and
# move this to a longer partition.

set -euo pipefail

module purge
# Activate the htert environment. Adjust for your installation.
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
eval "$(~/bin/micromamba shell hook -s bash)"
micromamba activate htert

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
export PYTHONPATH="$SLURM_SUBMIT_DIR/scripts:${PYTHONPATH:-}"

echo "start: $(date)"
python scripts/04_scaffold_split.py
python scripts/05_validation.py
python scripts/06_prospective_predictions.py
python scripts/07_error_analysis.py
python scripts/08_physicochemical_profiling.py
python scripts/09_figures.py
echo "done: $(date)"
