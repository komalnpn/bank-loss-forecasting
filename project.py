"""Run a reproducible demo or a quarterly FDIC backtest from any directory."""
import argparse
from datetime import date
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from backtest import run
from demo import generate
from fetch import download

ROOT = Path(__file__).resolve().parent


def snapshot(end):
    first = pd.Period('2001Q1')
    last = pd.Period(end, freq='Q')
    if last < first:
        raise ValueError('End quarter must be 2001Q1 or later')
    data = ROOT / 'data'
    quarters = pd.period_range(first, last, freq='Q')
    target = data / f'empirical-through-{last}'
    if target.exists():
        return target
    macro = ROOT / 'inputs/fred/macro.csv'
    cache = data / 'fdic-quarters'
    for number, quarter in enumerate(quarters, 1):
        folder = cache / str(quarter)
        if not folder.exists():
            print(f'Downloading FDIC {quarter} ({number}/{len(quarters)})', flush=True)
            download(folder, quarter, quarter, macro)
    with TemporaryDirectory(dir=data) as temp:
        stage = Path(temp) / 'snapshot'
        stage.mkdir()
        tables = [pd.read_csv(cache / str(q) / 'banks.csv') for q in quarters]
        banks = pd.concat(tables, ignore_index=True)
        if banks.duplicated(['bank', 'quarter']).any():
            raise ValueError('Duplicate bank and quarter in snapshot')
        banks.to_csv(stage / 'banks.csv', index=False)
        (stage / 'macro.csv').write_bytes(macro.read_bytes())
        stage.rename(target)
    return target


def report(out, mode):
    metrics = pd.read_csv(out / 'metrics.csv')
    metrics = metrics.loc[metrics.origin == 'all'].set_index('model')
    metrics.index = metrics.index.map({'bank_mean': 'Historical bank mean', 'pooled_ols': 'Pooled OLS',
                                      'boosting': 'Gradient boosting'})
    metrics['coverage_90'] *= 100
    columns = {'mae_bp': 'MAE (bp)', 'rmse_bp': 'RMSE (bp)', 'loan_weighted_mae_bp': 'Loan-weighted MAE (bp)',
               'coverage_90': '90% interval coverage (%)'}
    table = metrics[list(columns)].rename(columns=columns).to_html(float_format=lambda x: f'{x:,.2f}')
    coverage = pd.read_csv(out / 'coverage_by_origin.csv')
    scored = coverage.loc[coverage.scored_banks > 0]
    demo = mode == 'demo'
    label = 'Synthetic demonstration' if demo else 'FDIC conditional backtest'
    note = ('The bank observations and historical macro paths in this run are simulated. '
            'These scores demonstrate the workflow.') if demo else (
            'Forecasts use realized future macro paths. Check the FDIC inputs against filings before interpreting scores.')
    links = ''.join(f'<li><a href="{p.name}">{escape(p.stem.replace("_"," "))}</a></li>' for p in sorted(out.glob('*.csv')))
    (out / 'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{label} | Bank loan losses</title>
<style>body{{font:17px/1.55 system-ui;color:#172d39;background:#f5f7f5;margin:auto;max-width:920px;padding:5vw}}
h1{{font:500 clamp(36px,6vw,64px)/1.08 Georgia}}h2{{margin-top:2em}}strong,a{{color:#006958}}
table{{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}}
td,th{{padding:.7em;text-align:right;border:1px solid #d8e1dd}}th:first-child{{text-align:left}}
section{{overflow-x:auto}}li{{margin:.3em 0}}</style><main><strong>{label}</strong>
<h1>Four-quarter bank loan losses</h1><p>{note}</p>
<p><b>{int(metrics.rows.iloc[0]):,}</b> scored bank-quarters across <b>{int(metrics.banks.iloc[0]):,}</b> banks.
Forecast origins span {scored.quarter.iloc[0]} through {scored.quarter.iloc[-1]}.</p>
<h2>Holdout performance</h2><section>{table}</section><p>One basis point (bp) equals 0.01 percentage points of origin loans.
Coverage is the share of observed outcomes inside each model’s nominal 90% interval.</p>
<h2>Run outputs</h2><ul>{links}</ul><p>The scenario output, when present, applies the Federal Reserve’s 2026
baseline and severely adverse paths to banks observed in 2025Q4.</p></main></html>''')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['demo', 'empirical'])
    parser.add_argument('--end', default=str(pd.Period(date.today(), freq='Q') - 1))
    args = parser.parse_args()
    if args.mode == 'demo':
        source = ROOT / 'data/synthetic'
        generate(source)
    else:
        source = snapshot(args.end)
    out = ROOT / 'results' / source.name
    run(source, out)
    report(out, args.mode)
    print(f'Open {out / "index.html"}')
