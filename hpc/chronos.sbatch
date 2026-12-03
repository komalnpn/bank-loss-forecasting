#!/bin/bash
# Chronos-2 zero-shot comparator. Template only: set account, partition and GPU syntax for your cluster.
# Usage: sbatch hpc/chronos.sbatch data/empirical-through-2026Q3 results/empirical-through-2026Q3 <revision sha>
#SBATCH --job-name=bank-loss-chronos2
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
.venv/bin/python chronos_model.py "${1:?input snapshot}" "${2:?output directory}" --revision "${3:?model revision sha}" --device cuda
.venv/bin/python intervals.py "${2}"
