#!/bin/bash
# NYUAD Jubail: build the env, pin and cache Chronos-2, run tests, rerun backtest.py, CPU smoke test of Chronos-2.
# CPU job (no env builds or downloads on login nodes). Submit from /scratch/kn2200/bank-loss-forecasting.
#SBATCH --job-name=bank-setup
#SBATCH -p compute
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -o slurm/%x-%j.out
# No `set -u` before activate: CRC Miniconda activate.d hooks reference unset variables.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
case "$PWD" in /scratch/*) ;; *) echo "Refusing to run outside /scratch: $PWD" >&2; exit 2;; esac
ENV=/scratch/$USER/envs/bank-chronos
REV=29ec3766d36d6f73f0696f85560a422f50e8498c
SNAP=data/empirical-through-2026Q3
OUT=results/empirical-through-2026Q3
export CONDA_PKGS_DIRS=/scratch/$USER/.conda_pkgs PIP_CACHE_DIR=/scratch/$USER/.pip_cache
export HF_HOME="$PWD/.hf_cache" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate
if [ -d "$ENV" ]; then conda env remove -y -p "$ENV" || rm -rf "$ENV"; fi
conda create -y -p "$ENV" python=3.11 pip
conda activate "$ENV"
# torch 2.5.1 (cu124) is proven on these GPU nodes. transformers 5.x needs newer torch (job 19664997 failed with
# NameError in transformers/distributed); 4.51.3 + accelerate 1.3.0 tested with chronos-forecasting 2.3.2.
pip install torch==2.5.1 transformers==4.51.3 accelerate==1.3.0 -r requirements-chronos.txt
pip check
mkdir -p manifests
pip freeze > manifests/cluster-environment.txt
python -c 'import sys, torch, chronos, transformers; print(sys.version.split()[0], torch.__version__, transformers.__version__)'
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('amazon/chronos-2', revision='$REV'))"
python -m unittest discover -s tests -v
sha256sum -c manifests/SHA256SUMS
python backtest.py "$SNAP" "$OUT"
HF_HUB_OFFLINE=1 python - <<PY
# Smoke test: real Chronos-2 on CPU for 50 bank-origins of the first holdout origin.
import pandas as pd
from pathlib import Path
from backtest import panel, samples, FEATURES
from chronos_model import quarterly_rates, predict_rows, load_pipeline
src = Path('$SNAP')
banks = pd.read_csv(src / 'banks.csv')
macro = pd.read_csv(src / 'macro.csv', index_col='quarter'); macro.index = pd.PeriodIndex(macro.index, freq='Q')
frame = panel(banks, macro); _, cal, test = samples(frame)
rows = test[test.quarter == test.quarter.min()].head(50)
pred = predict_rows(load_pipeline('$REV', 'cpu'), rows, quarterly_rates(banks), macro, 64)
print(pred[['bank', 'quarter', 'actual', 'prediction']].describe())
assert pred.prediction.notna().all() and len(pred) == 50
PY
conda clean -a -y
pip cache purge
echo SETUP_DONE_OK
