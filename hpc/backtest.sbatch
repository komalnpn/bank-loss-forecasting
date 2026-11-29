#!/bin/bash
#SBATCH --job-name=bank-loss
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
.venv/bin/python backtest.py "${1:?input snapshot}" "${2:?output directory}"
