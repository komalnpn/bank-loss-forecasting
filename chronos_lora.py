"""Chronos-2 with LoRA fine-tuning on the fit window, scored exactly like the zero-shot comparator.

Settings come from specs/comparison.json (prespecified.chronos2_lora): training series are each bank's quarterly
NCO rate truncated at the last fit quarter (2015Q4), with unemployment and GDP growth as known covariates; no
calibration or holdout quarters are seen in training and there is no validation or early stopping. The
fine-tuned pipeline then goes through chronos_model.run, so rows, intervals and the Fed scenario match the
zero-shot run. Outputs are chronos2_lora_*.csv and chronos2_lora_run.json in the output directory.

Usage (GPU):
    python chronos_lora.py data/empirical-through-2026Q3 results/empirical-through-2026Q3 \
        --revision <commit sha of amazon/chronos-2> --device cuda
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from backtest import MACRO
from chronos_model import load_pipeline, quarterly_rates, run, timestamp

SPEC = json.loads((Path(__file__).parent / 'specs/comparison.json').read_text())['prespecified']['chronos2_lora']
FIT_END = pd.Period('2015Q4')


def training_frame(banks, macro, end=FIT_END):
    """Long frame of per-bank rate series through `end`, leading missing values dropped, with macro covariates."""
    rates = quarterly_rates(banks)
    rates = rates[rates.quarter <= end]
    first = rates.dropna(subset=['rate_bp']).groupby('bank').quarter.min()
    rates = rates[rates.bank.isin(first.index)]
    rates = rates[rates.quarter >= rates.bank.map(first)]
    rates = rates.join(macro[MACRO], on='quarter')
    rates = rates.assign(item_id=rates.bank.astype(str), timestamp=timestamp(rates.quarter))
    return rates[['item_id', 'timestamp', 'rate_bp', *MACRO]].sort_values(['item_id', 'timestamp'])


def fine_tune(pipeline, frame, out, num_steps=None, max_series=None):
    from chronos.chronos2.preprocess import from_data_frame
    if max_series:  # smoke tests only
        frame = frame[frame.item_id.isin(frame.item_id.drop_duplicates().head(max_series))]
    inputs = from_data_frame(frame, target_columns=['rate_bp'], prediction_length=SPEC['prediction_length'],
                             known_covariates_names=list(MACRO))
    tuned = pipeline.fit(inputs, prediction_length=SPEC['prediction_length'], finetune_mode=SPEC['finetune_mode'],
                         learning_rate=SPEC['learning_rate'], num_steps=num_steps or SPEC['num_steps'],
                         batch_size=SPEC['batch_size'], output_dir=out / 'chronos2_lora_ckpt', report_to='none')
    tuned.model.eval()  # fit() returns the model in training mode; predictions must not use dropout
    return tuned


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--num-steps', type=int, help='override only for smoke tests')
    parser.add_argument('--max-series', type=int, help='override only for smoke tests')
    args = parser.parse_args()
    banks = pd.read_csv(args.input / 'banks.csv')
    macro = pd.read_csv(args.input / 'macro.csv', index_col='quarter')
    macro.index = pd.PeriodIndex(macro.index, freq='Q')
    frame = training_frame(banks, macro)
    print(f'LoRA training: {frame.item_id.nunique()} series, {len(frame)} quarters, through {FIT_END}', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    tuned = fine_tune(load_pipeline(args.revision, args.device), frame, args.output, args.num_steps, args.max_series)
    run(args.input, args.output, tuned, args.revision, name='chronos2_lora',
        extra=dict(lora=SPEC, num_steps_run=args.num_steps or SPEC['num_steps'], max_series=args.max_series,
                   training_series=int(frame.item_id.nunique())))
