#!/bin/bash
# NYUAD Jubail: Chronos-2 zero-shot comparator, then interval variants. Run after bank-setup (afterok).
#SBATCH --job-name=bank-chronos
#SBATCH -p nvidia
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o slurm/%x-%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
case "$PWD" in /scratch/*) ;; *) echo "Refusing to run outside /scratch: $PWD" >&2; exit 2;; esac
REV=29ec3766d36d6f73f0696f85560a422f50e8498c
SNAP=data/empirical-through-2026Q3
OUT=results/empirical-through-2026Q3
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
conda activate /scratch/$USER/envs/bank-chronos
export HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c 'import torch; assert torch.cuda.is_available(), "No CUDA GPU"; print(torch.cuda.get_device_name())'
time python chronos_model.py "$SNAP" "$OUT" --revision "$REV" --device cuda
python intervals.py "$OUT"
ls -l "$OUT"
echo CHRONOS_DONE_OK
