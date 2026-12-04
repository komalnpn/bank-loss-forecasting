"""Chronos-2 zero-shot on the holdout with a 'no macro change' future path (each h = origin values).

Gives Chronos-2's prediction without macro news, for the hybrid model in hybrid.py.
Usage: python chronos_nochange.py <snapshot> <results dir> --revision <sha> [--device cpu]
Writes chronos2_nochange_forecasts.csv (holdout rows only, no intervals).
"""
import argparse
from pathlib import Path

import pandas as pd

from backtest import MACRO, FEATURES, panel, samples
from chronos_model import load_pipeline, predict_rows, quarterly_rates

parser = argparse.ArgumentParser()
parser.add_argument('input', type=Path); parser.add_argument('output', type=Path)
parser.add_argument('--revision', required=True); parser.add_argument('--device', default='cpu')
args = parser.parse_args()
banks = pd.read_csv(args.input / 'banks.csv')
macro = pd.read_csv(args.input / 'macro.csv', index_col='quarter'); macro.index = pd.PeriodIndex(macro.index, freq='Q')
frame = panel(banks, macro)
_, _, test = samples(frame)
keep = ['bank', 'quarter', 'loans', 'actual']
test = test[keep + [c for c in FEATURES if c not in keep]].copy()
for m in MACRO:
    origin_value = pd.PeriodIndex(test.quarter, freq='Q').map(macro[m]).to_numpy()
    for h in range(1, 5):
        test[f'{m}_{h}'] = origin_value
pred = predict_rows(load_pipeline(args.revision, args.device), test, quarterly_rates(banks), macro, 256)
pred[keep].assign(model='chronos2_nochange', prediction=pred.prediction).to_csv(
    args.output / 'chronos2_nochange_forecasts.cs_', index=False)
print('done', len(pred))
