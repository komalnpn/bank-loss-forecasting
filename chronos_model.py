"""Chronos-2 comparator for the four-quarter cumulative net charge-off rate.

The model forecasts each bank's quarterly NCO rate four steps ahead with the macro path as known-future
covariates. The four-quarter target is the sum of the four median forecasts, which assumes loans stay at the
origin balance (see specs/comparison.json). Intervals use the same split-conformal step as backtest.py, with
calibration residuals from the same calibration bank-origins. Rows are the bank-origins that backtest.samples
selects, so all models are scored on one sample.

Usage (GPU recommended; Hugging Face access required to load the checkpoint):
    python chronos_model.py data/empirical-through-2026Q3 results/empirical-through-2026Q3 \
        --revision <commit sha of amazon/chronos-2> --device cuda
"""
import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import MACRO, panel, samples, split_radius, FEATURES

MODEL_ID = 'amazon/chronos-2'
SPEC = json.loads((Path(__file__).parent / 'specs/comparison.json').read_text())['prespecified']['chronos2_zero_shot']
QUANTILES = SPEC['quantile_levels']
HORIZON = 4
SCALE = 10000  # model in basis points of the previous quarter's loans


def quarterly_rates(banks):
    """Per bank, a gap-free calendar-quarter series of NCO flow over the previous quarter's loans, in bp.

    Missing quarters stay missing. A flow needs both year-to-date values (except Q1) and the prior loans.
    """
    banks = banks.copy()
    banks['quarter'] = pd.PeriodIndex(banks.quarter, freq='Q')
    rows = []
    for bank, group in banks.groupby('bank', sort=True):
        group = group.set_index('quarter').sort_index()
        full = pd.period_range(group.index.min(), group.index.max(), freq='Q')
        group = group.reindex(full)
        prev_ytd = group.nco_ytd.shift(1)
        flow = group.nco_ytd - np.where(full.quarter == 1, 0, prev_ytd)
        prev_loans = group.loans.shift(1).where(lambda x: x > 0)
        rows.append(pd.DataFrame(dict(bank=bank, quarter=full, rate_bp=SCALE * flow / prev_loans)))
    return pd.concat(rows, ignore_index=True)


def timestamp(quarters):
    return pd.PeriodIndex(quarters, freq='Q').to_timestamp(how='end').normalize()


def build_inputs(rows, rates, macro):
    """Context and future frames for one forecast origin.

    rows: bank-origins sharing one origin quarter, carrying unemployment_h and gdp_growth_h (h = 1..4).
    Context uses only quarters at or before the origin. Future covariates come from the rows, so the
    realized path (backtest) and a Fed scenario path go through the same code.
    """
    origin = rows.quarter.iloc[0]
    assert (rows.quarter == origin).all()
    ids = set(rows.bank)
    context = rates[(rates.quarter <= origin) & rates.bank.isin(ids)].copy()
    # Drop each bank's leading missing values; Chronos-2 masks interior NaNs.
    first = context.dropna(subset=['rate_bp']).groupby('bank').quarter.min()
    context = context[context.quarter >= context.bank.map(first)]
    context = context.join(macro[MACRO], on='quarter')
    context = context.assign(item_id=context.bank.astype(str), timestamp=timestamp(context.quarter))
    future = []
    for h in range(1, HORIZON + 1):
        future.append(pd.DataFrame(dict(item_id=rows.bank.astype(str).to_numpy(),
                                        timestamp=timestamp([origin + h] * len(rows)),
                                        **{m: rows[f'{m}_{h}'].to_numpy() for m in MACRO})))
    future = pd.concat(future).sort_values(['item_id', 'timestamp'])
    context = context[['item_id', 'timestamp', 'rate_bp', *MACRO]].sort_values(['item_id', 'timestamp'])
    missing = {str(b) for b in ids} - set(context.item_id)
    if missing:
        raise ValueError(f'No usable history at {origin} for banks {sorted(missing)[:5]}')
    return context, future


def predict_rows(pipeline, frame, rates, macro, batch_size):
    """Four-quarter cumulative rate (fraction of origin loans) for every row of frame."""
    out = []
    first = rates.dropna(subset=['rate_bp']).groupby('bank').quarter.min()
    start = frame.bank.map(first)
    usable = start.notna() & (start <= pd.PeriodIndex(frame.quarter, freq='Q'))
    predict_rows.skipped = int((~usable).sum())
    if predict_rows.skipped:
        # A bank with no positive prior-quarter loans up to the origin has no rate history for Chronos-2.
        # These rows get no Chronos-2 prediction; intervals.py scores all models on the common sample.
        print(f'Skipping {predict_rows.skipped} rows with no usable history, e.g. banks '
              f'{sorted(frame.bank[~usable].unique())[:5]}', flush=True)
    frame = frame[usable]
    for origin, rows in frame.groupby('quarter', sort=True):
        context, future = build_inputs(rows, rates, macro)
        forecast = pipeline.predict_df(context, future_df=future, id_column='item_id', timestamp_column='timestamp',
                                       target='rate_bp', prediction_length=HORIZON, quantile_levels=QUANTILES,
                                       batch_size=batch_size, cross_learning=SPEC['cross_learning'],
                                       freq='QE-DEC')
        median = forecast.groupby('item_id')['0.5'].agg(['sum', 'size'])
        if (median['size'] != HORIZON).any():
            raise ValueError(f'Incomplete horizon at {origin}')
        rate = median['sum'] / SCALE
        out.append(rows.assign(prediction=rows.bank.astype(str).map(rate).to_numpy()))
    result = pd.concat(out)
    if result.prediction.isna().any():
        raise ValueError('Missing Chronos-2 prediction for a scored row')
    return result


def load_pipeline(revision, device):
    from chronos import BaseChronosPipeline
    return BaseChronosPipeline.from_pretrained(MODEL_ID, revision=revision, device_map=device)


def run(source, out, pipeline, revision, batch_size=256, scenario_path=None, name='chronos2', extra=None):
    banks = pd.read_csv(source / 'banks.csv')
    macro = pd.read_csv(source / 'macro.csv', index_col='quarter')
    macro.index = pd.PeriodIndex(macro.index, freq='Q')
    frame = panel(banks, macro)
    _, calibration, test = samples(frame)
    rates = quarterly_rates(banks)
    keep = ['bank', 'quarter', 'loans', 'actual', 'log_loans', 'rate_volatility']
    cal = predict_rows(pipeline, calibration[keep + [c for c in FEATURES if c not in keep]], rates, macro, batch_size)
    skipped = dict(calibration=predict_rows.skipped)
    radius = split_radius(cal.prediction - cal.actual)
    hold = predict_rows(pipeline, test[keep + [c for c in FEATURES if c not in keep]], rates, macro, batch_size)
    skipped['holdout'] = predict_rows.skipped
    out.mkdir(parents=True, exist_ok=True)
    cal[keep].assign(model=name, prediction=cal.prediction).to_csv(out / f'{name}_calibration.csv', index=False)
    hold[keep].assign(model=name, prediction=hold.prediction, lower=hold.prediction - radius,
                      upper=hold.prediction + radius).to_csv(out / f'{name}_forecasts.csv', index=False)
    scenario_rows = 0
    scenario_path = scenario_path or Path(__file__).parent / 'scenarios/fed_2026.csv'
    scenario = pd.read_csv(scenario_path)
    origin = pd.Period('2025Q4')
    base = frame[frame.quarter == origin].dropna(subset=FEATURES[:2])
    response = []
    for label, path in scenario.groupby('scenario'):
        fixed = base.copy()
        for h, row in enumerate(path.itertuples(), 1):
            assert pd.Period(row.quarter) == origin + h
            for key in MACRO:
                fixed[f'{key}_{h}'] = getattr(row, key)
        if len(fixed):
            pred = predict_rows(pipeline, fixed, rates, macro, batch_size)
            skipped[f'scenario_{label}'] = predict_rows.skipped
            response.append(pred[['bank', 'quarter', 'loans']].assign(scenario=label, model=name,
                                                                      prediction=pred.prediction))
    if response:
        scenario_frame = pd.concat(response)
        scenario_frame.to_csv(out / f'{name}_fed_scenario.csv', index=False)
        scenario_rows = len(scenario_frame)
    record = dict(name=name, model=MODEL_ID, revision=revision, **(extra or {}), run_at=datetime.now(timezone.utc).isoformat(),
                  spec=SPEC, radius=float(radius), calibration_rows=len(cal), holdout_rows=len(hold),
                  scenario_rows=scenario_rows, skipped_no_history=skipped, python=platform.python_version(), versions=_versions())
    (out / f'{name}_run.json').write_text(json.dumps(record, indent=2, default=str))
    print(f'{name}: calibration {len(cal)}, holdout {len(hold)}, radius {10000 * radius:.1f} bp')
    return record


def _versions():
    found = {}
    for name in ['chronos', 'torch', 'pandas', 'numpy', 'transformers']:
        try:
            module = __import__(name)
            found[name] = getattr(module, '__version__', 'unknown')
        except ImportError:
            pass
    return found


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--revision', required=True,
                        help='Hugging Face commit sha of amazon/chronos-2; required so the checkpoint is pinned')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=SPEC['batch_size'])
    args = parser.parse_args()
    run(args.input, args.output, load_pipeline(args.revision, args.device), args.revision, args.batch_size)
